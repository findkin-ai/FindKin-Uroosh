"""Verify full development evidence and create target, robustness and efficiency reports."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import random
import statistics as stats
import tarfile
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageOps
import torch

import train_pilot as pilot
from train_full import ARMS,SEEDS,OUT,WORK

REGIMES=pilot.REGIMES
LABELS=pilot.LABELS
NAMES={'R0':'Ordinary residual','R1':'Multi-severity residual','R5':'Multi-scale residual','R6':'192 px residual'}
METRICS=('accuracy','macro_precision','macro_recall','macro_f1','raw_ece','raw_brier','loss_ce','clean_to_corrupted',
         'corrupted_to_clean','blur_to_clean','low_light_to_clean')


def avg(values):
    data=list(values)
    return {'mean':stats.mean(data),'sample_sd':stats.stdev(data) if len(data)>1 else None}


def csv_file(path,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def native_samples(cohort):
    selected=pilot.subset(cohort['selection'],50,42,True)
    lookup={row['archive_member']:row['raw_sha256'] for row in selected}
    payload={}
    with tarfile.open(pilot.ROOT/'data/raw/quality-flowers/flower_photos.tgz','r|gz') as tar:
        for m in tar:
            if m.name not in lookup:continue
            raw=tar.extractfile(m).read()
            assert sha256(raw).hexdigest()==lookup[m.name]
            payload[m.name]=raw
    return [payload[row['archive_member']] for row in selected]


def native_latency(result,samples):
    arm=result['arm']
    pilot.SEED=result['seed']
    model=pilot.network(arm)
    folder=OUT/'fits'/result['id']
    model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
    size=result['config']['size']
    model.eval()
    @torch.inference_mode()
    def classify(raw):
        with Image.open(BytesIO(raw)) as image:
            frame=ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'),(size,size),Image.Resampling.LANCZOS)
        return int(model(pilot.tensor(np.asarray(frame)[None],False)).argmax(1).item())
    for image in samples[:15]:classify(image)
    timings=[]
    for raw in samples+samples[::-1]:
        start=time.perf_counter_ns()
        classify(raw)
        timings.append((time.perf_counter_ns()-start)/1e6)
    return {'id':result['id'],'native_median_ms':float(np.median(timings)),
            'native_p95_ms':float(np.percentile(timings,95)),'trials':len(timings),'warmups':15,
            'scope':'native encoded JPEG bytes in memory including decode, EXIF, RGB conversion, crop/resize, scaling, forward and argmax',
            'checkpoint_sha256':result['checkpoint_sha256']}


def verify_predictions(result,cohort):
    folder=OUT/'fits'/result['id']
    assert result['predictions_sha256']==pilot.digest(folder/'predictions.csv')
    assert result['checkpoint_sha256']==pilot.digest(folder/'best.pt')
    index={role:{r['source_group']:i for i,r in enumerate(rows)} for role,rows in cohort.items()}
    matrices={(role,reg):np.zeros((len(rows),5,5),dtype=np.int16)
              for role,rows in cohort.items() for reg in REGIMES}
    cum=defaultdict(lambda:[0.,0.,0])
    seen=set()
    quality=defaultdict(Counter)
    with (folder/'predictions.csv').open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            role,reg,group=row['role'],row['regime'],row['source_group']
            condition=row['condition']
            id=(role,reg,group,condition)
            assert id not in seen
            seen.add(id)
            i=index[role][group]
            truth,pred=LABELS.index(condition),LABELS.index(row['prediction'])
            p=np.array([float(row['p_'+label.lower().replace(' ','_')]) for label in LABELS])
            assert abs(p.sum()-1)<1e-10 and int(p.argmax())==pred
            assert abs(p[pred]-float(row['score']))<1e-12
            matrices[role,reg][i,truth,pred]+=1
            residual=p.copy()
            residual[truth]-=1
            c=cum[role,reg]
            c[0]+=float(residual@residual)
            c[1]-=np.log(p[truth])
            c[2]+=1
            if role=='selection' and reg=='subtle' and condition=='JPEG':
                rng=random.Random(int(group[:16],16)^int.from_bytes(b'jpeg','little'))
                q=46+int(rng.random()*9)
                bucket=('46-48' if q<=48 else '49-51' if q<=51 else '52-54')
                quality[bucket][row['prediction']]+=1
    assert len(seen)==11250
    for (role,reg),matrix in matrices.items():
        assert (matrix.sum((1,2))==5).all()
        m=result['metrics'][role][reg]
        assert matrix.sum(0).tolist()==m['confusion_matrix']
        brier,nll,n=cum[role,reg]
        assert abs(nll/n-m['loss_ce'])<1e-10
        m['raw_brier']=brier/n
    return matrices,quality


def paired_f1(cm):
    diag=np.diagonal(cm,axis1=-2,axis2=-1)
    div=cm.sum(-1)+cm.sum(-2)
    return np.divide(2*diag,div,out=np.zeros_like(div,dtype=float),where=div!=0).mean(-1)


def matches(mats):
    comparisons=(('R1','R0'),('R5','R1'),('R6','R1'),('R6','R0'))
    n=len(mats['R0-seed42']['selection','subtle'])
    rng=np.random.default_rng(341)
    indices=rng.integers(0,n,(1000,n))
    for a,b in comparisons:
        for reg in REGIMES:
            point=[]
            sampled=[]
            for s in SEEDS:
                x=mats[f'{a}-seed{s}']['selection',reg]
                y=mats[f'{b}-seed{s}']['selection',reg]
                point.append(float(paired_f1(x.sum(0))-paired_f1(y.sum(0))))
                sampled.append(paired_f1(x[indices].sum(1))-paired_f1(y[indices].sum(1)))
            ci=np.percentile(np.mean(sampled,axis=0),[2.5,97.5])
            yield {'arm':a,'parent':b,'regime':reg,**{f'delta_seed{s}':v for s,v in zip(SEEDS,point)},
                   'delta_mean':stats.mean(point),'delta_seed_sd':stats.stdev(point),
                   'source_bootstrap_lo':float(ci[0]),'source_bootstrap_hi':float(ci[1])}


def figures(folder,runs,histories,summary,metrics_by_class):
    for arm in ARMS:
        fig, axes=plt.subplots(2,3,figsize=(13,6.4))
        for j,(role,metric) in enumerate([
            ('train_ordinary','loss_ce'),('train_ordinary','accuracy'),('train_ordinary','macro_f1'),
            ('selection','loss_ce'),('selection','accuracy'),('selection','macro_f1')]):
            ax=axes.ravel()[j]
            for s in SEEDS:
                h=histories[f'{arm}-seed{s}']
                epoch=[x['epoch'] for x in h]
                if role=='selection':
                    for reg,style in zip(REGIMES,('-','--',':')):
                        ax.plot(epoch,[x['selection'][reg][metric] for x in h],linestyle=style,label=f'{s} {reg}')
                else:
                    ax.plot(epoch,[x[role][metric] for x in h],label=str(s))
            ax.set_title(f'{role.replace("_"," ")} {metric.replace("_"," ")}')
            ax.set_xlabel('Epoch');ax.grid(alpha=.25)
        axes[0,0].legend(fontsize=7)
        axes[1,0].legend(fontsize=6,ncol=2)
        fig.tight_layout();fig.savefig(folder/f'training-{arm}.png',dpi=145);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(12,4))
        for ax,reg in zip(axes,REGIMES):
            cm=np.mean([runs[f'{arm}-seed{s}']['metrics']['selection'][reg]['confusion_matrix'] for s in SEEDS],axis=0)
            ax.imshow(cm,cmap='Blues',vmin=0,vmax=150)
            for i in range(5):
                for j in range(5):ax.text(j,i,f'{cm[i,j]:.0f}',ha='center',va='center',color='white' if cm[i,j]>92 else 'black',fontsize=8)
            ax.set(xticks=range(5),yticks=range(5),xticklabels=LABELS,yticklabels=LABELS,title=reg,xlabel='Predicted')
            ax.tick_params(axis='x',rotation=35,labelsize=7)
        axes[0].set_ylabel('Actual')
        fig.suptitle(NAMES[arm]+' mean confusion counts across seeds')
        fig.tight_layout();fig.savefig(folder/f'confusions-{arm}.png',dpi=145);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(11,3.7))
        for ax,reg in zip(axes,REGIMES):
            ax.plot([0,1],[0,1],':',color='gray')
            for s in SEEDS:
                bins=runs[f'{arm}-seed{s}']['metrics']['selection'][reg]['raw_ece_bins']
                ax.scatter([v['confidence'] for v in bins],[v['accuracy'] for v in bins],
                           s=[9+v['count']/5 for v in bins],label=str(s),alpha=.65)
            ax.set(xlabel='Mean confidence',ylabel='Observed accuracy',xlim=(0,1),ylim=(0,1),title=reg)
        axes[0].legend(fontsize=7)
        fig.suptitle(NAMES[arm]+' uncalibrated reliability')
        fig.tight_layout();fig.savefig(folder/f'reliability-{arm}.png',dpi=145);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for arm in ARMS:
        selected=summary[arm]['selection']
        axes[0].errorbar(REGIMES,[selected[q]['macro_f1']['mean'] for q in REGIMES],
                        yerr=[selected[q]['macro_f1']['sample_sd'] for q in REGIMES],marker='o',label=arm,capsize=3)
        x=summary[arm]['resources']['native_p95_ms']['mean']
        axes[1].scatter(x,min(selected[q]['macro_f1']['mean'] for q in ('subtle','strong')),label=arm)
    axes[0].set(ylabel='Selection macro F1',ylim=(0,1))
    axes[1].set(xlabel='Native decode-to-decision CPU P95 (ms)',ylabel='Lower shifted mean F1')
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(folder/'robustness-efficiency.png',dpi=145);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.2))
    ax.axis('off')
    architecture=[('R0 and R1','128 RGB','Stride-two stem','Residual 16 / 24 / 40','3 x 3 pool > 360 > 5'),
                  ('R5','128 RGB','Stride-two stem','Residual 16 / 24 / 40','Pool 24 + 40 channels > 576 > 5'),
                  ('R6','192 RGB','Stride-two stem','Residual 16 / 24 / 40','3 x 3 pool > 360 > 5')]
    for i,row in enumerate(architecture):
        y=.85-i*.32
        for j,word in enumerate(row):
            x=.08+j*.21
            ax.text(x,y,word,ha='center',transform=ax.transAxes,fontsize=9,
                    bbox={'boxstyle':'round,pad=.35','fc':'#eef5fa','ec':'#48789a'})
            if j and j<4:ax.annotate('',(x+.13,y+.01),(x+.075,y+.01),xycoords=ax.transAxes,arrowprops={'arrowstyle':'->'})
    fig.tight_layout();fig.savefig(folder/'architectures.png',dpi=145);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.2))
    offsets=np.linspace(-.3,.3,len(ARMS))
    for i,arm in enumerate(ARMS):
        filtered=[x for x in metrics_by_class if x['arm']==arm and x['role']=='selection' and x['regime']=='subtle']
        ax.bar(np.arange(5)+offsets[i],[x['recall_mean'] for x in filtered],width=.18,
               yerr=[x['recall_sample_sd'] for x in filtered],capsize=2,label=arm)
    ax.set(xticks=range(5),xticklabels=LABELS,ylabel='Subtle selection recall',ylim=(0,1.08))
    ax.legend();fig.tight_layout();fig.savefig(folder/'subtle-per-class-recall.png',dpi=145);plt.close(fig)


def print_value(d):
    return f'{d["mean"]:.3f} +/- {d["sample_sd"]:.3f}'


def main():
    pilot.seed_device()
    folder=OUT/'analysis'
    folder.mkdir(exist_ok=True)
    cohort=pilot.read(OUT/'cohort.json')
    assert {k:len(v) for k,v in cohort.items()}=={'train':600,'selection':150}
    runs={}; histories={}; mats={}; prediction_quality={}; latencies={}
    samples=None
    for arm in ARMS:
        for seed in SEEDS:
            name=f'{arm}-seed{seed}'
            fit=OUT/'fits'/name
            r=pilot.read(fit/'result.json')
            history=pilot.read(fit/'history.json')
            assert len(history)==r['epochs_trained'] and r['config']['protocol_sha256']==pilot.digest(OUT/'full-protocol.json')
            key=lambda h:(min(h['selection'][s]['macro_f1'] for s in ('subtle','strong')),h['selection']['ordinary']['macro_f1'],-h['epoch'])
            assert max(history,key=key)['epoch']==r['selected_epoch']
            if r['epochs_trained']<16:assert r['epochs_trained']-r['selected_epoch']==4
            matrices,quality=verify_predictions(r,cohort)
            mats[name]=matrices;prediction_quality[name]=quality;runs[name]=r;histories[name]=history
            latency_path=fit/'native-latency.json'
            if latency_path.exists():
                t=pilot.read(latency_path)
                assert t['checkpoint_sha256']==r['checkpoint_sha256']
            else:
                if samples is None:samples=native_samples(cohort)
                t=native_latency(r,samples)
                pilot.save(latency_path,t)
            latencies[name]=t
            print(f'Verified {name}; native CPU P95 {t["native_p95_ms"]:.2f} ms',flush=True)
    for seed in SEEDS:
        assert len({runs[f'{a}-seed{seed}']['initialization_sha256'] for a in ('R0','R1','R6')})==1
    summary={};class_rows=[];per_run=[];epochs=[];rank=[];resources=[]
    for arm in ARMS:
        reg_summary={}
        arm_runs=[runs[f'{arm}-seed{s}'] for s in SEEDS]
        for role in ('train','selection'):
            reg_summary[role]={}
            for reg in REGIMES:
                scores=[r['metrics'][role][reg] for r in arm_runs]
                reg_summary[role][reg]={m:avg(s[m] for s in scores) for m in METRICS}
                for label in LABELS:
                    c={f'{m}_{k}':v for m in ('precision','recall','f1')
                       for k,v in avg(x['per_class'][label][m] for x in scores).items()}
                    class_rows.append({'arm':arm,'role':role,'regime':reg,'condition':label,**c})
                for r,s in zip(arm_runs,scores):
                    per_run.append({'arm':arm,'seed':r['seed'],'role':role,'regime':reg,**{m:s[m] for m in METRICS}})
        for r in arm_runs:
            name=r['id']
            resources.append({'arm':arm,'seed':r['seed'],'selected_epoch':r['selected_epoch'],'epochs_trained':r['epochs_trained'],
                              **{k:r[k] for k in ('parameters','trainable_parameters','checkpoint_bytes','optimization_seconds',
                                                  'optimization_cpu_seconds','epoch_metrics_seconds','peak_working_set_mib',
                                                  'completion_phase_wall_s')},
                              'canonical_p50_ms':r['canonical_latency']['median_ms'],
                              'canonical_p95_ms':r['canonical_latency']['p95_ms'],
                              **{k:latencies[name][k] for k in ('native_median_ms','native_p95_ms')}})
            for h in histories[name]:
                for regime,s in {'training_ordinary':h['train_ordinary'],**h['selection']}.items():
                    epochs.append({'arm':arm,'seed':r['seed'],'epoch':h['epoch'],'panel':regime,
                                   'learning_rate':h['learning_rate'],'training_objective_ce':h['training_objective_ce'],
                                   **{k:s[k] for k in ('loss_ce','accuracy','macro_precision','macro_recall','macro_f1','raw_ece')},
                                   **{f'{label}_{metric}':m[metric] for label,m in s['per_class'].items()
                                      for metric in ('precision','recall','f1')}})
        reg_summary['resources']={key:avg(r[key] for r in resources if r['arm']==arm) for key in (
            'parameters','trainable_parameters','checkpoint_bytes','optimization_seconds','epoch_metrics_seconds','peak_working_set_mib',
            'native_median_ms','native_p95_ms')}
        reg_summary['epochs']=[{'seed':r['seed'],'selected':r['selected_epoch'],'completed':r['epochs_trained']} for r in arm_runs]
        summary[arm]=reg_summary
    ordinary_ref=summary['R0']['selection']['ordinary']['macro_f1']['mean']
    guard=max(.96,ordinary_ref-.02)
    for arm in ARMS:
        vals=summary[arm]['selection']
        ordinary=vals['ordinary']['macro_f1']['mean']
        worst=min(vals['subtle']['macro_f1']['mean'],vals['strong']['macro_f1']['mean'])
        rank.append({'arm':arm,'ordinary_f1':ordinary,'subtle_f1':vals['subtle']['macro_f1']['mean'],
                     'strong_f1':vals['strong']['macro_f1']['mean'],'worst_shift_f1':worst,
                     'ordinary_guardrail':ordinary>=guard,'ordinary_guardrail_floor':guard,
                     'both_shift_f1_targets':worst>=.75,
                     'all_macro_recall_targets':all(v['macro_recall']['mean']>=.9 for v in vals.values()),
                     'all_raw_ece_targets':all(v['raw_ece']['mean']<=.10 for v in vals.values()),
                     'all_seeds_latency_pass':all(latencies[f'{arm}-seed{s}']['native_p95_ms']<=100 for s in SEEDS),
                     'parameter_cap_met':runs[f'{arm}-seed42']['parameters']<=25_000_000})
    rank.sort(key=lambda r:(r['ordinary_guardrail'],r['worst_shift_f1'],r['ordinary_f1']),reverse=True)
    matched=list(matches(mats))
    csv_file(folder/'ranking.csv',rank)
    csv_file(folder/'per-run-metrics.csv',per_run)
    csv_file(folder/'per-class-three-seed.csv',class_rows)
    csv_file(folder/'matched-effects.csv',matched)
    csv_file(folder/'training-validation-history.csv',epochs)
    csv_file(folder/'efficiency-per-run.csv',resources)
    jpeg=[]
    for name,q in prediction_quality.items():
        for bucket,c in sorted(q.items()):
            jpeg.append({'run':name,'jpeg_quality':bucket,**{k:c[k] for k in LABELS}})
    csv_file(folder/'subtle-jpeg-by-quality.csv',jpeg)
    pilot.save(folder/'all-confusions.json',{n:{role:{reg:r['metrics'][role][reg]['confusion_matrix'] for reg in REGIMES}
                                                for role in cohort} for n,r in runs.items()})
    plot_dir=folder/'figures'
    plot_dir.mkdir(exist_ok=True)
    figures(plot_dir,runs,histories,summary,class_rows)
    pilot.save(folder/'three-seed-results.json',{'configurations':summary,'ranking':rank,'matched_effects':matched,
                                                 'source_groups':{'train':600,'selection':150},
                                                 'predictions_reconstructed':135000,'confusion_matrices_reconstructed':72})
    print('Verified 12 fits and 135,000 development prediction rows; full analysis complete.',flush=True)


if __name__=='__main__':
    main()
