"""Analyze completed pilot evidence and time native development inputs end to end."""
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import csv
import json
from pathlib import Path
from statistics import median
import tarfile
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch

from train_pilot import (ARMS, LABELS, OUT, REGIMES, ROOT, WORK, digest, network,
                         read, save, seed_device, tensor)


def native_samples():
    chosen=read(OUT/'cohort.json')['selection']
    lookup={row['archive_member']:row for row in chosen}
    payload={}
    archive=ROOT/'data/raw/quality-flowers/flower_photos.tgz'
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            if member.name not in lookup:continue
            raw=tar.extractfile(member).read()
            assert sha256(raw).hexdigest()==lookup[member.name]['raw_sha256']
            payload[member.name]=raw
    assert len(payload)==50
    return [payload[row['archive_member']] for row in chosen]


def native_latency(result, samples):
    arm=result['id']
    model=network(arm)
    model.load_state_dict(torch.load(OUT/'fits'/arm/'best.pt',weights_only=True,map_location='cpu'))
    model.eval()
    side=result['configuration']['side']
    @torch.inference_mode()
    def one(raw):
        with Image.open(BytesIO(raw)) as img:
            crop=ImageOps.fit(ImageOps.exif_transpose(img).convert('RGB'),(side,side),Image.Resampling.LANCZOS)
        x=tensor(np.asarray(crop)[None],arm.startswith('P'))
        return int(model(x).argmax(1).item())
    for raw in samples[:15]:one(raw)
    timings=[]
    for raw in samples+samples[::-1]:
        t=time.perf_counter_ns()
        one(raw)
        timings.append((time.perf_counter_ns()-t)/1e6)
    return {'median_ms':float(np.median(timings)),'p95_ms':float(np.percentile(timings,95)),
            'n_trials':len(timings),'warmups':15,'checkpoint_sha256':result['checkpoint_sha256'],
            'scope':'Native JPEG bytes in memory, decode, EXIF orientation, center crop, resize, normalize, forward and argmax. No file I/O.',
            'role':'model-selection only; untouched native images'}


def table(path, rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prediction_confusions(arm, cohort):
    path=OUT/'fits'/arm/'predictions.csv'
    maps={role:{r['source_group']:i for i,r in enumerate(groups)} for role,groups in cohort.items()}
    matrices={(role,reg):np.zeros((len(groups),5,5),dtype=np.int16)
              for role,groups in cohort.items() for reg in REGIMES}
    seen=set()
    with path.open(newline='',encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            role,reg=row['role'],row['regime']
            key=(role,reg,row['source_group'],row['condition'])
            assert key not in seen
            seen.add(key)
            i=maps[role][row['source_group']]
            truth,pred=LABELS.index(row['condition']),LABELS.index(row['prediction'])
            matrices[role,reg][i,truth,pred]+=1
    assert len(seen)==3750
    return matrices


def macro(cm):
    diagonal=np.diagonal(cm,axis1=-2,axis2=-1)
    total=cm.sum(axis=-2)+cm.sum(axis=-1)
    return np.divide(2*diagonal,total,out=np.zeros_like(total,dtype=float),where=total!=0).mean(-1)


def bootstrap(mats, parent_mats, reg):
    left=mats['selection',reg]
    right=parent_mats['selection',reg]
    n=len(left)
    gen=np.random.default_rng(341)
    indices=gen.integers(0,n,(1000,n))
    delta=macro(left[indices].sum(1))-macro(right[indices].sum(1))
    return np.percentile(delta,[2.5,97.5]).tolist()


def plots(results,folder):
    blocks=(('R0','R1','R2','R3','R4'),('R5','R6','R7','P0','P1'))
    for i,arms in enumerate(blocks,1):
        fig,axes=plt.subplots(2,3,figsize=(13,6.7),sharex=True)
        for arm in arms:
            h=read(OUT/'fits'/arm/'history.json')
            x=[r['epoch'] for r in h]
            axes[0,0].plot(x,[r['training_ordinary']['loss_ce'] for r in h],label=arm)
            axes[0,1].plot(x,[r['training_ordinary']['accuracy'] for r in h])
            axes[0,2].plot(x,[r['training_ordinary']['macro_f1'] for r in h])
            for axis,reg in zip(axes[1],REGIMES):
                axis.plot(x,[r['selection'][reg]['loss_ce'] for r in h],label=arm)
        for axis,title in zip(axes.ravel(),['Training CE','Training accuracy','Training macro F1',
                                          'Ordinary validation CE','Subtle validation CE','Strong validation CE']):
            axis.set_title(title);axis.set_xticks([1,2,3,4]);axis.grid(alpha=.25)
        axes[0,0].legend()
        fig.tight_layout();fig.savefig(folder/f'curves-panel-{i}.png',dpi=145);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for r in results:
        key=r['id']; sel=r['metrics']['selection']
        axes[0].plot(REGIMES,[sel[v]['macro_f1'] for v in REGIMES],marker='o',label=key)
        axes[1].scatter(sel['subtle']['blur_to_clean'],sel['subtle']['low_light_to_clean'],label=key)
        axes[1].annotate(key,(sel['subtle']['blur_to_clean'],sel['subtle']['low_light_to_clean']),xytext=(3,3),textcoords='offset points')
    axes[0].set_ylabel('Selection macro F1')
    axes[0].legend(ncol=2,fontsize=8)
    axes[1].set(xlabel='Subtle blur predicted clean',ylabel='Subtle low-light predicted clean')
    fig.tight_layout();fig.savefig(folder/'pilot-regime-comparison.png',dpi=145);plt.close(fig)


def main():
    seed_device()
    folder=OUT/'analysis'
    folder.mkdir(exist_ok=True)
    cohort=read(OUT/'cohort.json')
    results=[read(OUT/'fits'/arm/'result.json') for arm in ARMS]
    all_rows=[]; per_class_rows=[]; matched=[]; ranking=[]; matrices={}
    reference=results[0]['metrics']['selection']['ordinary']['macro_f1']
    samples=None
    for r in results:
        arm=r['id']; here=OUT/'fits'/arm
        assert digest(here/'best.pt')==r['checkpoint_sha256']
        assert digest(here/'predictions.csv')==r['predictions_sha256']
        matrices[arm]=prediction_confusions(arm,cohort)
        for phase in ('train','selection'):
            for reg in REGIMES:
                metrics=r['metrics'][phase][reg]
                assert matrices[arm][phase,reg].sum(0).tolist()==metrics['confusion_matrix']
                all_rows.append({'arm':arm,'phase':phase,'regime':reg,**{k:v for k,v in metrics.items()
                                 if isinstance(v,(int,float))}})
                for cls,values in metrics['per_class'].items():
                    per_class_rows.append({'arm':arm,'phase':phase,'regime':reg,'class':cls,**values})
        native_file=here/'native-latency.json'
        if native_file.exists():
            latency=read(native_file)
            assert latency['checkpoint_sha256']==r['checkpoint_sha256']
        else:
            if samples is None:samples=native_samples()
            latency=native_latency(r,samples)
            save(native_file,latency)
        m=r['metrics']['selection']
        hard=min(m['subtle']['macro_f1'],m['strong']['macro_f1'])
        guard=m['ordinary']['macro_f1']>=max(.96,reference-.02)
        ranking.append({'arm':arm,'parent':r['configuration']['matched_parent'],'selected_epoch':r['selected_epoch'],
                        **{f'{reg}_{k}':m[reg][k] for reg in REGIMES for k in ('accuracy','macro_precision','macro_recall','macro_f1','raw_ece')},
                        'subtle_blur_to_clean':m['subtle']['blur_to_clean'],
                        'subtle_low_light_to_clean':m['subtle']['low_light_to_clean'],
                        'subtle_clean_to_corrupted':m['subtle']['clean_to_corrupted'],
                        'subtle_corrupted_to_clean':m['subtle']['corrupted_to_clean'],
                        'worst_shift_f1':hard,'ordinary_guardrail':guard,'parameters':r['parameters'],
                        'trainable_parameters':r['trainable_parameters'],'checkpoint_bytes':r['checkpoint_bytes'],
                        'canonical_p50_ms':r['latency']['median_ms'],'canonical_p95_ms':r['latency']['p95_ms'],
                        'native_p50_ms':latency['median_ms'],'native_p95_ms':latency['p95_ms'],
                        'native_latency_met':latency['p95_ms']<=100,'peak_working_set_mib':r['peak_working_set_mib'],
                        'fit_seconds':r['training_optimization_s'],'metric_seconds':r['epoch_metrics_s'],
                        'feature_cache_seconds':r['frozen_feature_cache_s'],'total_wall_seconds':r['total_wall_s'],
                        'all_recall_targets_met':all(v['macro_recall']>=.90 for v in m.values()),
                        'both_shift_targets_met':hard>=.75,'all_raw_ece_targets_met':all(v['raw_ece']<=.10 for v in m.values())})
        print(f'Verified {arm}; native P95 {latency["p95_ms"]:.2f} ms',flush=True)
    for r in results:
        arm=r['id']; parent=r['configuration']['matched_parent']
        if parent=='none':continue
        comparison=next(x for x in results if x['id']==parent)
        for reg in REGIMES:
            a,b=(model['metrics']['selection'][reg] for model in (r,comparison))
            lo,hi=bootstrap(matrices[arm],matrices[parent],reg)
            matched.append({'arm':arm,'parent':parent,'regime':reg,'delta_macro_f1':a['macro_f1']-b['macro_f1'],
                            'paired_group_bootstrap_lo':lo,'paired_group_bootstrap_hi':hi,
                            'delta_recall':a['macro_recall']-b['macro_recall'],
                            'delta_blur_to_clean':a['blur_to_clean']-b['blur_to_clean'],
                            'delta_low_light_to_clean':a['low_light_to_clean']-b['low_light_to_clean']})
    ranking.sort(key=lambda r:(r['ordinary_guardrail'],r['worst_shift_f1'],r['ordinary_macro_f1']),reverse=True)
    table(folder/'ranked-pilot.csv',ranking)
    table(folder/'all-regime-metrics.csv',all_rows)
    table(folder/'per-class-metrics.csv',per_class_rows)
    table(folder/'matched-controls.csv',matched)
    table(folder/'curve-data.csv',[
        {'arm':arm,'epoch':row['epoch'],'train_ordinary_CE':row['training_ordinary']['loss_ce'],
         'train_objective':row['train_objective'],'train_ordinary_accuracy':row['training_ordinary']['accuracy'],
         'train_ordinary_macro_f1':row['training_ordinary']['macro_f1'],
         **{f'{reg}_selection_{k}':row['selection'][reg][k] for reg in REGIMES for k in ('loss_ce','accuracy','macro_f1')},
         'optimization_s':row['optimization_s'],'metric_pass_s':row['evaluation_s'],'cpu_s':row['process_cpu_s'],
         'peak_working_set_mib':row['peak_working_set_mib']}
        for arm in ARMS for row in read(OUT/'fits'/arm/'history.json')])
    plots(results,folder)
    save(folder/'verification.json',{'arms':len(results),'archived_best_checkpoints_verified':len(results),
                                     'unique_prediction_rows':sum(len(cohort[role])*5*3 for role in cohort)*len(results),
                                     'confusion_matrices_reconstructed':len(results)*6,
                                     'input_roles':['train','selection'],'calibration_scored':False,'final_scored':False})
    print('Analyzed ten fits and verified 37,500 saved development prediction rows.',flush=True)


if __name__=='__main__':
    main()
