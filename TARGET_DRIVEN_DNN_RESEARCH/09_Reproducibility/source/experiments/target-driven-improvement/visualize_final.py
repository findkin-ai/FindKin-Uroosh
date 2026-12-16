"""Build the target-driven research package from the frozen evaluation and development evidence."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
from shutil import copy2
import statistics as st
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from final_evaluation import FINAL,FREEZE,RECEIPT,DEVELOPMENT,WORK,ARCHIVE,REGS,LABELS,model,manifest_roles
import train_pilot as pilot
from train_full import ARMS,SEEDS

ROOT=pilot.ROOT
PACK=ROOT/'TARGET_DRIVEN_DNN_RESEARCH'
FILES=('01_Reports','02_Notebooks','03_Metrics','04_Checkpoints','05_Training_and_Configurations',
       '06_Figures','07_Examples','08_Datasets','09_Reproducibility')
NAMES={'R0':'Ordinary-only residual','R1':'Multi-severity residual','R5':'Multi-scale residual','R6':'192 px residual'}
C={'R0':'#355F8D','R1':'#D88225','R5':'#A45580','R6':'#178771'}
COPIES={}
CLASS_METRICS=('precision','recall','f1','specificity')
METRICS=('accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','weighted_precision',
         'weighted_recall','weighted_f1','macro_specificity','raw_ece','calibrated_ece','raw_brier',
         'calibrated_brier','raw_nll','calibrated_nll')

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','pdf.fonttype':42,'svg.fonttype':'none'})


def cp(path,rel):
    target=PACK/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    copy2(path,target)
    assert pilot.digest(path)==pilot.digest(target),rel
    COPIES[rel]=path.relative_to(ROOT).as_posix()


def csvout(rel,rows):
    p=PACK/rel
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def figout(fig,rel,vector=True):
    path=PACK/rel
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path.with_suffix('.png'),dpi=240,bbox_inches='tight',facecolor='white')
    if vector:fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight',facecolor='white')
    plt.close(fig)


def aggregate(xs):
    values=list(xs)
    return (st.mean(values),st.stdev(values))


def unpack(row):
    return {**{m:row[m] for m in METRICS[:9]},
            **{mode+'_'+m:row[mode][m] for mode in ('raw','calibrated') for m in ('ece','brier','nll')}}


def evidence():
    spec=pilot.read(FREEZE)
    saved=pilot.read(FINAL/'metrics.json')
    receipt=pilot.read(RECEIPT)
    assert saved['freeze_sha256']==receipt['freeze_sha256']==pilot.digest(FREEZE)
    assert saved['predictions_sha256']==pilot.digest(FINAL/'predictions.csv')
    assert len(spec['fits'])==len(saved['results'])==12
    records=pilot.read(WORK/'locked-final-manifest.json')
    assert pilot.digest(WORK/'locked-final-manifest.json')==receipt['manifest_sha256']
    assert len(records)==len({r['source_group'] for r in records})==200
    idx={r['source_group']:i for i,r in enumerate(records)}
    cases={}; counts=defaultdict(Counter); clean={}
    with (FINAL/'predictions.csv').open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            group=row['source_group']; ident=row['run']; reg=row['regime']
            truth=LABELS.index(row['condition']); pred=LABELS.index(row['predicted'])
            key=(ident,reg,group,truth)
            assert key not in cases
            p=[float(row[f'cal_p_{i}']) for i in range(5)]
            assert abs(sum(p)-1)<1e-10 and p.index(max(p))==pred
            if truth==0:
                sign=tuple(row[f'logit_{i}'] for i in range(5))
                assert clean.setdefault((ident,group),sign)==sign
            counts[ident,reg][truth,pred]+=1
            cases[key]={'index':5*idx[group]+truth,'predicted':pred,'confidence':max(p),'record':records[idx[group]]}
    assert len(cases)==saved['logical_predictions']==36000 and len(counts)==36
    for (ident,reg),cm in counts.items():
        assert [[cm[i,j] for j in range(5)] for i in range(5)]==saved['results'][ident][reg]['confusion_matrix']
        assert sum(cm.values())==1000
    return spec,saved['results'],records,cases


def summaries(spec,results):
    metrics=[]; classes=[]; overall=[]; detailed=[]
    for arm in ARMS:
        for reg in REGS:
            identifiers=[f'{arm}-seed{s}' for s in SEEDS]
            regrows=[unpack(results[i][reg]) for i in identifiers]
            overall.append({'arm':arm,'regime':reg,**{m+'_'+k:v for m in METRICS for k,v in zip(('mean','sd'),aggregate(x[m] for x in regrows))}})
            for s,i,obj in zip(SEEDS,identifiers,regrows):
                metrics.append({'arm':arm,'seed':s,'regime':reg,'n':1000,**obj})
                for label in LABELS:
                    classes.append({'arm':arm,'seed':s,'regime':reg,'class':label,**results[i][reg]['per_class'][label]})
            for label in LABELS:
                detailed.append({'arm':arm,'regime':reg,'class':label,'support_per_run':200,
                                 **{m+'_'+k:v for m in CLASS_METRICS for k,v in zip(('mean','sd'),aggregate(results[i][reg]['per_class'][label][m] for i in identifiers))}})
    efficiency=[]
    for e in spec['fits']:
        d=e['native_latency']
        efficiency.append({'arm':e['arm'],'seed':e['seed'],'selected_epoch':e['selected_epoch'],'temperature':e['temperature'],
                           'parameters':e['parameters'],'trainable_parameters':e['trainable_parameters'],'checkpoint_bytes':e['checkpoint_bytes'],
                           'cpu_p50_ms':d['native_median_ms'],'cpu_p95_ms':d['native_p95_ms'],
                           'timing_partition':'development selection, native JPEG'})
    costs=[{'arm':arm,**{key+'_'+k:v for key in ('parameters','checkpoint_bytes','cpu_p50_ms','cpu_p95_ms')
                          for k,v in zip(('mean','sd'),aggregate(x[key] for x in efficiency if x['arm']==arm))}} for arm in ARMS]
    checks=[]
    def check(name,value,limit,direction,scope):
        passed=value>=limit if direction=='>=' else value<=limit
        checks.append({'target':name,'scope':scope,'measured':value,'criterion':direction,'limit':limit,
                       'status':'Achieved' if passed else 'Missed'})
    r6={r['regime']:r for r in overall if r['arm']=='R6'}
    for reg in REGS:
        check('Macro recall',r6[reg]['macro_recall_mean'],spec['targets']['macro_recall']['minimum'],'>=',reg)
        check('Calibrated ECE',r6[reg]['calibrated_ece_mean'],spec['targets']['calibrated_ece']['maximum'],'<=',reg)
        key=f'{reg}_macro_f1'
        check('Macro F1',r6[reg]['macro_f1_mean'],spec['targets'][key]['minimum'],'>=',reg)
    check('Parameters',max(x['parameters'] for x in efficiency if x['arm']=='R6'),spec['targets']['parameters']['maximum'],'<=','maximum across R6 seeds')
    check('Native CPU P95, ms',max(x['cpu_p95_ms'] for x in efficiency if x['arm']=='R6'),spec['targets']['native_cpu_p95_ms']['maximum'],'<=','maximum across R6 seeds, development timing')
    for name,rows in [('per-run-metrics',metrics),('per-class-per-run',classes),('three-seed-comparison',overall),
                      ('per-class-three-seed',detailed),('efficiency-per-run',efficiency),('efficiency-three-seed',costs),
                      ('R6-target-achievement',checks)]:
        csvout('03_Metrics/'+name+'.csv',rows)
    return overall,detailed,costs,checks


def curves():
    titles=[('accuracy','Accuracy'),('loss_ce','Cross-entropy'),('macro_precision','Macro precision'),
            ('macro_recall','Macro recall'),('macro_f1','Macro F1'),('learning_rate','Learning rate')]
    for arm in ARMS:
        fig,axs=plt.subplots(2,3,figsize=(14,7.0))
        for s in SEEDS:
            h=pilot.read(DEVELOPMENT/'fits'/f'{arm}-seed{s}'/'history.json')
            e=[x['epoch'] for x in h]
            color={42:'#355F8D',123:'#D88225',2026:'#178771'}[s]
            for (metric,title),ax in zip(titles,axs.ravel()):
                ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
                if metric=='learning_rate':
                    ax.plot(e,[v['learning_rate'] for v in h],label=str(s),color=color)
                else:
                    ax.plot(e,[v['train_ordinary'][metric] for v in h],color=color,alpha=.45,linestyle=':',label=f'Train {s}')
                    ax.plot(e,[v['selection']['ordinary'][metric] for v in h],color=color,label=f'Val {s}')
        axs[0,0].legend(fontsize=7,ncol=2)
        axs[1,2].legend(fontsize=7)
        fig.suptitle(f'{arm} | {NAMES[arm]} | Ordinary training and selection')
        fig.tight_layout()
        figout(fig,f'06_Figures/02_Training_Curves/{arm}-epochs')
        fig,ax=plt.subplots(figsize=(8.5,4.2))
        for s in SEEDS:
            h=pilot.read(DEVELOPMENT/'fits'/f'{arm}-seed{s}'/'history.json')
            for reg,line in zip(REGS,('-','--',':')):
                ax.plot([r['epoch'] for r in h],[r['selection'][reg]['macro_f1'] for r in h],
                        linestyle=line,color={42:'#355F8D',123:'#D88225',2026:'#178771'}[s],label=f'{s} {reg}')
        ax.set(xlabel='Epoch',ylabel='Validation macro F1',title=f'{arm} | Validation robustness through training')
        ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
        figout(fig,f'06_Figures/02_Training_Curves/{arm}-validation-regimes')


def architecture():
    fig,axes=plt.subplots(4,1,figsize=(13.0,7.0))
    for ax,arm in zip(axes,ARMS):
        ax.axis('off');ax.set_title(f'{arm} | {NAMES[arm]}',loc='left')
        target='Early and late pool\n576 features' if arm=='R5' else '3 x 3 adaptive pool\n360 features'
        boxes=['192 px RGB' if arm=='R6' else '128 px RGB','Stride-two stem\n16 channels',
               'Three residual blocks\n16, 24, 40 channels',target,'Linear head\nFive scores']
        for j,label in enumerate(boxes):
            x=.085+j*.207
            ax.text(x,.45,label,ha='center',va='center',transform=ax.transAxes,
                    bbox={'boxstyle':'round,pad=.5','fc':'#f4f8fc','ec':C[arm]})
            if j<4:
                ax.annotate('',(x+.134,.45),(x+.080,.45),xycoords=ax.transAxes,arrowprops={'arrowstyle':'->','color':C[arm]})
    fig.tight_layout()
    figout(fig,'06_Figures/01_Architecture/evaluated-models')


def matrix_and_reliability(spec,results):
    for e in spec['fits']:
        ident=e['id']
        for regime in REGS:
            r=results[ident][regime]
            c=np.array(r['confusion_matrix'])
            fig,ax=plt.subplots(figsize=(5.8,5.4))
            im=ax.imshow(c,cmap='Blues',vmin=0,vmax=200)
            for i in range(5):
                for j in range(5):
                    ax.text(j,i,str(c[i,j]),ha='center',va='center',color='white' if c[i,j]>110 else '#152c42')
            ax.set(xticks=range(5),yticks=range(5),xticklabels=LABELS,yticklabels=LABELS,
                   title=f'{ident} | {regime.title()} | Final confusion',xlabel='Predicted',ylabel='True condition')
            ax.tick_params(axis='x',rotation=30)
            fig.colorbar(im,ax=ax,shrink=.75,label='Images');fig.tight_layout()
            figout(fig,f'06_Figures/03_Confusion/{ident}-{regime}')
        fig,axes=plt.subplots(1,3,figsize=(12,4.2))
        for reg,ax in zip(REGS,axes):
            ax.plot([0,1],[0,1],':',color='#77838b')
            for mode,color in [('raw','#CD6A32'),('calibrated','#22698B')]:
                branch=results[ident][reg][mode];bins=[b for b in branch['bins'] if b['count']]
                ax.scatter([b['confidence'] for b in bins],[b['accuracy'] for b in bins],
                           s=[14+b['count']/9 for b in bins],alpha=.64,color=color,label=f'{mode}: {branch["ece"]:.3f}')
            ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean max probability',ylabel='Observed accuracy',title=reg.title())
            ax.legend(fontsize=8)
        fig.suptitle(f'{ident} | Raw and temperature-scaled reliability | T={e["temperature"]:.3f}')
        fig.tight_layout();figout(fig,f'06_Figures/04_Reliability/{ident}')


def aggregate_charts(overall,detailed,efficiency,checks,records,results):
    models={a:{r:next(v for v in overall if v['arm']==a and v['regime']==r) for r in REGS} for a in ARMS}
    fig,axes=plt.subplots(1,2,figsize=(12,4.4))
    for arm,stages in models.items():
        vals=[stages[r]['macro_f1_mean'] for r in REGS]
        axes[0].errorbar(REGS,vals,yerr=[stages[r]['macro_f1_sd'] for r in REGS],
                         color=C[arm],marker='o',capsize=4,label=arm)
        baseline=models['R1']
        if arm!='R1':
            for idx,reg in enumerate(REGS):
                deltas=[results[f'{arm}-seed{s}'][reg]['macro_f1']-results[f'R1-seed{s}'][reg]['macro_f1'] for s in SEEDS]
                mu,sd=aggregate(deltas)
                axes[1].errorbar(idx+{'R0':-.22,'R5':0,'R6':.22}[arm],mu,yerr=sd,marker='o',color=C[arm],
                                 capsize=4,label=arm+' minus R1' if idx==0 else None)
    axes[0].set(ylabel='Macro F1, mean +/- sample SD',title='Final robustness',ylim=(0,1.04))
    axes[1].set(xticks=range(3),xticklabels=REGS,ylabel='Paired macro F1 difference',title='Matched comparisons')
    axes[1].axhline(0,color='#777777',linewidth=.8)
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();figout(fig,'06_Figures/05_Robustness_and_Ablation/three-seed-and-paired')
    fig,axes=plt.subplots(1,3,figsize=(14,4.4),sharey=True)
    for reg,ax in zip(REGS,axes):
        for j,arm in enumerate(ARMS):
            rows=[v for v in detailed if v['arm']==arm and v['regime']==reg]
            ax.bar(np.arange(5)+(.18*j-.27),[r['recall_mean'] for r in rows],width=.18,yerr=[r['recall_sd'] for r in rows],
                   color=C[arm],capsize=2,label=arm)
        ax.set(xticks=range(5),xticklabels=LABELS,ylim=(0,1.1),title=reg.title())
        ax.tick_params(axis='x',rotation=30)
    axes[0].set_ylabel('Per-class recall');axes[0].legend()
    fig.tight_layout();figout(fig,'06_Figures/06_Per_Class/recall-by-condition')
    for metric in ('precision','f1','specificity'):
        fig,axes=plt.subplots(1,3,figsize=(13,3.9),sharey=True)
        for reg,ax in zip(REGS,axes):
            for arm in ARMS:
                r=[v for v in detailed if v['arm']==arm and v['regime']==reg]
                ax.errorbar(range(5),[v[metric+'_mean'] for v in r],yerr=[v[metric+'_sd'] for v in r],
                            marker='o',capsize=2,color=C[arm],label=arm)
            ax.set(xticks=range(5),xticklabels=LABELS,title=reg.title(),ylim=(0,1.08))
            ax.tick_params(axis='x',rotation=32)
        axes[0].set_ylabel(metric.title());axes[0].legend()
        fig.tight_layout();figout(fig,'06_Figures/06_Per_Class/'+metric+'-by-condition')
    fig,axes=plt.subplots(1,3,figsize=(11.8,4.1))
    for ax,(key,label,div) in zip(axes,[('parameters','Parameters (thousands)',1000),('checkpoint_bytes','Checkpoint (KiB)',1024),('cpu_p95_ms','Native CPU P95 (ms)',1)]):
        ax.bar(ARMS,[v[key+'_mean']/div for v in efficiency],yerr=[v[key+'_sd']/div for v in efficiency],color=list(C.values()),capsize=3)
        ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
    fig.tight_layout();figout(fig,'06_Figures/07_Efficiency/size-parameters-latency')
    pareto=[]
    for row in efficiency:
        arm=row['arm']; f1=min(models[arm][r]['macro_f1_mean'] for r in ('subtle','strong'))
        pareto.append({'arm':arm,'worst_shift_macro_f1':f1,'native_p95_ms':row['cpu_p95_ms_mean'],'checkpoint_bytes':row['checkpoint_bytes_mean']})
    for x in pareto:
        x['dominated_by']=', '.join(y['arm'] for y in pareto if y['arm']!=x['arm']
                                   and y['worst_shift_macro_f1']>=x['worst_shift_macro_f1']
                                   and y['native_p95_ms']<=x['native_p95_ms'] and y['checkpoint_bytes']<=x['checkpoint_bytes']
                                   and (y['worst_shift_macro_f1'],y['native_p95_ms'],y['checkpoint_bytes'])!=
                                       (x['worst_shift_macro_f1'],x['native_p95_ms'],x['checkpoint_bytes']))
    csvout('03_Metrics/pareto.csv',pareto)
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for x in pareto:
        arm=x['arm']; label=f'{arm} ({x["checkpoint_bytes"]/1024:.1f} KiB)'
        ax.scatter(x['native_p95_ms'],x['worst_shift_macro_f1'],s=90,color=C[arm],
                   marker='x' if x['dominated_by'] else 'o',label=label)
    ax.set(xlabel='Mean native CPU P95 (ms)',ylabel='Lower of subtle and strong macro F1',title='Accuracy-efficiency Pareto comparison')
    ax.legend();ax.grid(alpha=.22);fig.tight_layout();figout(fig,'06_Figures/07_Efficiency/pareto')
    dev=manifest_roles()
    counts={**{r:Counter(x['species'] for x in groups) for r,groups in dev.items()},
            'final':Counter(x['species'] for x in records)}
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4))
    species=sorted(counts['final'])
    bottom=np.zeros(4)
    for j,sp in enumerate(species):
        values=[counts[role][sp] for role in ('train','selection','calibration','final')]
        axes[0].bar(('train','selection','calibration','final'),values,bottom=bottom,label=sp)
        bottom+=values
    axes[0].legend(fontsize=8);axes[0].set_ylabel('Original source groups')
    axes[1].bar(LABELS,[200]*5,color='#355F8D');axes[1].set_ylabel('Final examples per regime')
    axes[1].tick_params(axis='x',rotation=28);fig.tight_layout()
    figout(fig,'06_Figures/08_Dataset/source-and-label-distribution')
    historical=pilot.read(WORK/'historical-diagnostics.json')['reference']
    fig,ax=plt.subplots(figsize=(8.3,4.2))
    x=np.arange(3)
    ax.bar(x-.19,[historical[r]['macro_f1'] for r in ('ordinary','mild','strong')],.38,label='Earlier Flowers final cohort',color='#778c9f')
    ax.bar(x+.19,[models['R6'][r]['macro_f1_mean'] for r in REGS],.38,label='New R6 final cohort',color=C['R6'])
    ax.set(xticks=x,xticklabels=('Ordinary','Earlier mild / new subtle','Strong'),ylabel='Macro F1',
           ylim=(0,1.08),title='Historical context across different cohorts and recipes')
    ax.legend();fig.tight_layout();figout(fig,'06_Figures/09_Historical/historical-vs-improved')
    fig,ax=plt.subplots(figsize=(11,6.5))
    ax.axis('off')
    ax.set_title('R6 | Frozen final evaluation target dashboard',loc='left',fontsize=18,pad=15)
    body=[[x['target'],x['scope'],f"{x['measured']:.4f}",f"{x['criterion']} {x['limit']}",x['status']] for x in checks]
    table=ax.table(cellText=body,colLabels=['Metric','Scope','Measured','Target','Status'],loc='center',cellLoc='left',
                   colWidths=[.24,.37,.13,.13,.12])
    table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.55)
    for (row,col),cell in table.get_celld().items():
        cell.set_edgecolor('#dfe7eb')
        if row==0:cell.set_facecolor('#19384b');cell.set_text_props(color='white',weight='bold')
        elif col==4:cell.set_facecolor('#d8efdf' if body[row-1][4]=='Achieved' else '#f7dddd')
        elif row%2==0:cell.set_facecolor('#f4f7fa')
    ax.text(0,.04,'Discrimination and calibration use final means. Latency uses the largest native-development P95 among the three seeds.',
            transform=ax.transAxes,fontsize=9)
    fig.tight_layout();figout(fig,'06_Figures/10_Target_Dashboard/R6-targets')


def gallery(spec,records,cases):
    all_examples=[]
    cache={r:np.load(FINAL/'final-inputs'/f'{r}.npy',mmap_mode='r') for r in REGS}
    example_dir=PACK/'07_Examples'
    for arm in ARMS:
        ident=f'{arm}-seed42'
        fig,axes=plt.subplots(3,4,figsize=(10,7.7))
        for i,reg in enumerate(REGS):
            candidates=[(key,c) for key,c in cases.items() if key[0]==ident and key[1]==reg and key[3]!=0]
            success=next(((key,c) for key,c in candidates if key[3]==3 and c['predicted']==3),
                         next(((key,c) for key,c in candidates if key[3]==c['predicted']),None))
            errors=[(key,c) for key,c in candidates if key[3]!=c['predicted']]
            fail=max(errors,key=lambda kv:(kv[1]['confidence'],kv[0][2])) if errors else None
            for col,item in ((0,success),(2,fail)):
                for ax in axes[i,col:col+2]:ax.axis('off')
                if item is None:
                    axes[i,col].set_title('No matching saved case');continue
                key,c=item
                actual=LABELS[key[3]];pred=LABELS[c['predicted']]
                status='correct' if actual==pred else 'incorrect'
                k=c['index'];original=k//5*5
                axes[i,col].imshow(cache['ordinary'][original]);axes[i,col].set_title(f'{reg.title()} | original crop',fontsize=9)
                axes[i,col+1].imshow(cache[reg][k]);axes[i,col+1].set_title(f'{actual} > {pred}\n{status}, {c["confidence"]:.3f}',fontsize=9)
                example=example_dir/'representative-crops'/f'{arm}-{reg}-{status}'
                example.mkdir(parents=True,exist_ok=True)
                Image.fromarray(cache['ordinary'][original]).save(example/'original-crop.png')
                Image.fromarray(cache[reg][k]).save(example/'corrupted.png')
                all_examples.append({'arm':arm,'seed':42,'regime':reg,'status':status,'actual':actual,'prediction':pred,
                                     'calibrated_score':c['confidence'],'archive_member':c['record']['archive_member'],
                                     'source_group':key[2],'crop_directory':example.relative_to(PACK).as_posix(),
                                     'observation':('The recorded predicted condition matches the imposed transformation.' if status=='correct' else
                                                    f'The model predicted {pred} for an imposed {actual} transformation. An apparent visual resemblance is a hypothesis. This example does not identify the cause of the error.')})
        fig.suptitle(f'{ident} | Pairwise original and corrupted images from saved predictions')
        fig.tight_layout();figout(fig,f'07_Examples/{arm}-correct-and-incorrect',False)
    csvout('07_Examples/example-index.csv',all_examples)
    lines=['# Representative failures','',
           'The original column shows the canonical crop before the controlled transformation. '
           'The notebook and figures use the saved one-time final predictions. Correct JPEG cases are shown where available. '
           'The incorrect column shows the highest-confidence saved error among the altered cases within each regime for seed 42. '
           'The captions identify the known transformation and inferred class. A visual explanation of an error is a hypothesis.',
           '', '| Model | Regime | Imposed condition | Prediction | Scaled confidence | Image pair |','|---|---|---|---|---:|---|']
    for r in all_examples:
        if r['status']=='incorrect':
            rel=r['crop_directory'].removeprefix('07_Examples/')
            lines.append(f'| {r["arm"]} | {r["regime"]} | {r["actual"]} | {r["prediction"]} | {r["calibrated_score"]:.3f} | [Original]({rel}/original-crop.png) / [Corrupted]({rel}/corrupted.png) |')
    (example_dir/'FAILURE_CASES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def gradcams(spec):
    # Selection groups only. Use the final residual block's main convolution.
    rows=pilot.read(DEVELOPMENT/'cohort.json')['selection']
    ids={r['source_group']:i for i,r in enumerate(rows)}
    for arm in ARMS:
        ident=f'{arm}-seed42'
        entry=next(e for e in spec['fits'] if e['id']==ident)
        model_for_cam=model(entry)
        layer=(model_for_cam.late[0] if arm=='R5' else model_for_cam[5]).block[3]
        choices={}
        with (DEVELOPMENT/'fits'/ident/'predictions.csv').open(encoding='utf-8',newline='') as f:
            for row in csv.DictReader(f):
                if row['role']!='selection' or row['regime']!='subtle':continue
                condition=row['condition']
                if condition not in ('Blur','Low light','JPEG','Occlusion'):continue
                ok=row['prediction']==condition
                choices.setdefault((condition,ok),row)
        features=[]
        hook=layer.register_forward_hook(lambda m,i,o:features.append(o))
        images=np.load(DEVELOPMENT/'data/selection-subtle.npy',mmap_mode='r')
        fig,axes=plt.subplots(2,4,figsize=(10.7,5.7))
        index=[]
        try:
            for j,condition in enumerate(('Blur','Low light','JPEG','Occlusion')):
                for i,ok in enumerate((True,False)):
                    ax=axes[i,j];ax.axis('off');row=choices.get((condition,ok))
                    if row is None:ax.set_title('No matching case');continue
                    at=ids[row['source_group']]*5+LABELS.index(condition)
                    x=pilot.tensor(pilot.to_array(images[at:at+1],entry['side_px']),False).requires_grad_(True)
                    features.clear()
                    z=model_for_cam(x)
                    prediction=int(z.argmax(1))
                    assert LABELS[prediction]==row['prediction']
                    captured=features[0]
                    g=torch.autograd.grad(z[0,prediction],captured)[0]
                    layer_cam=(g.mean((2,3),keepdim=True)*captured).sum(1).relu().detach()
                    shading=torch.nn.functional.interpolate(layer_cam[:,None],size=(192,192),mode='bilinear',align_corners=False)[0,0].numpy()
                    if shading.max()>0:shading/=shading.max()
                    ax.imshow(images[at]);ax.imshow(shading,cmap='magma',alpha=.55*shading,vmin=0,vmax=1)
                    ax.set_title(f'{condition} > {LABELS[prediction]}\n'+('Correct' if ok else 'Incorrect'),fontsize=9)
                    index.append({'condition':condition,'prediction':LABELS[prediction],'source_group':row['source_group'],
                                  'archive_member':rows[ids[row['source_group']]]['archive_member'],'positive_map':bool(shading.max()>0)})
        finally:
            hook.remove()
        fig.suptitle(f'{ident} | Predicted-logit Grad-CAM | Development selection sources')
        fig.tight_layout()
        figout(fig,f'06_Figures/11_GradCAM/{ident}',False)
        pilot.save(PACK/f'06_Figures/11_GradCAM/{ident}.json',index)


def copy_artifacts(spec):
    for f in ('study-plan.json','data-audit.json','historical-diagnostics.json','FULL_RUNBOOK.md'):
        cp(WORK/f,'09_Reproducibility/'+f)
    for f in ('full-protocol.json','cohort.json'):
        cp(DEVELOPMENT/f,'09_Reproducibility/'+f)
    for f in ('freeze.json','opening-receipt.json','metrics.json','predictions.csv'):
        cp(FINAL/f,'09_Reproducibility/final/'+f)
    for f in ('development-manifest.json','locked-final-manifest.json'):
        cp(WORK/f,'08_Datasets/'+f)
    cp(ARCHIVE,'08_Datasets/flower_photos.tgz')
    with tarfile.open(ARCHIVE,'r:gz') as archive:
        (PACK/'08_Datasets/LICENSE.txt').write_bytes(archive.extractfile('flower_photos/LICENSE.txt').read())
    hist=DEVELOPMENT/'analysis'
    cp(hist/'FULL_DEVELOPMENT_REPORT.md','01_Reports/development/FULL_DEVELOPMENT_REPORT.md')
    for f in hist.glob('*.csv'):
        cp(f,'03_Metrics/development/'+f.name)
    cp(hist/'all-confusions.json','03_Metrics/development/all-confusions.json')
    cp(hist/'three-seed-results.json','03_Metrics/development/three-seed-results.json')
    # Retain the original report's relative metrics and figure links.
    for f in hist.glob('*.csv'):cp(f,'01_Reports/development/'+f.name)
    for f in (hist/'figures').glob('*.png'):cp(f,'01_Reports/development/figures/'+f.name)
    cp(hist/'all-confusions.json','01_Reports/development/all-confusions.json')
    cp(WORK/'runs/development-pilot/analysis/PILOT_REPORT.md','01_Reports/pilot/PILOT_REPORT.md')
    for p in (WORK/'runs/development-pilot/analysis').iterdir():
        if p.name!='PILOT_REPORT.md' and p.is_file():cp(p,'01_Reports/pilot/'+p.name)
    for entry in spec['fits']:
        ident=entry['id']
        folder=DEVELOPMENT/'fits'/ident
        for n in ('best.pt','resume.pt'):cp(folder/n,f'04_Checkpoints/{ident}/{n}')
        for n in ('config.json','history.json','result.json','native-latency.json'):
            cp(folder/n,f'05_Training_and_Configurations/{ident}/{n}')
    for f in WORK.glob('*.py'):
        cp(f,'09_Reproducibility/source/experiments/target-driven-improvement/'+f.name)
    for f in ('train_grid.py','cpu_pilot.py','environment-cpu.txt'):
        cp(ROOT/'experiments/advanced-image-quality'/f,'09_Reproducibility/source/experiments/advanced-image-quality/'+f)
    for f in ('quality_study_data.py','quality_followup_models.py','quality_followup_data.py','run_quality_study.py'):
        cp(ROOT/'scripts'/f,'09_Reproducibility/source/scripts/'+f)


def main():
    PACK.mkdir(exist_ok=True)
    for folder in FILES:(PACK/folder).mkdir(exist_ok=True)
    spec,results,records,cases=evidence()
    overall,detailed,eff,checks=summaries(spec,results)
    copy_artifacts(spec)
    architecture();curves();matrix_and_reliability(spec,results)
    aggregate_charts(overall,detailed,eff,checks,records,results)
    gallery(spec,records,cases)
    pilot.seed_device()
    gradcams(spec)
    pilot.save(PACK/'09_Reproducibility/verified-copy-map.json',COPIES)
    print('Visual package built from 36,000 verified prediction rows and all 36 final confusion matrices.',flush=True)


if __name__=='__main__':
    main()
