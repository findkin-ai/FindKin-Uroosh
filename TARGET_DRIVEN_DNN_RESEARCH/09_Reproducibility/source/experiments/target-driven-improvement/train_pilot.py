"""Run the approved target-driven development pilot without loading locked sources."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import sys
import tarfile
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.nn import functional as F

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
sys.path.insert(0, str(ROOT/'experiments/advanced-image-quality'))
from train_grid import ResidualBlock, make_model, seed_device, digest
from cpu_pilot import memory_mib

OUT = WORK/'runs/development-pilot'
LABELS = ('Clean','Blur','Low light','JPEG','Occlusion')
REGIMES = ('ordinary','subtle','strong')
SEED = 42
BATCH = 32
EPOCHS = 4
AUGMENTED = ('ordinary','train_subtle')
ARMS = ('R0','R1','R2','R3','R4','R5','R6','R7','P0','P1')


def read(path):
    return json.loads(path.read_bytes())


def save(path, contents):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(contents, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(temp, path)


def subset(records, n, seed, balanced=False):
    rng = random.Random(seed)
    groups = {}
    for row in records:
        groups.setdefault(row['species'],[]).append(row)
    for g in groups.values():
        g.sort(key=lambda r:r['source_group'])
        rng.shuffle(g)
    if balanced:
        counts = {s:n//len(groups) for s in groups}
    else:
        quotas = {s:n*len(g)/len(records) for s,g in groups.items()}
        counts = {s:math.floor(q) for s,q in quotas.items()}
        for s in sorted(quotas,key=lambda k:(counts[k]-quotas[k],k))[:n-sum(counts.values())]:
            counts[s] += 1
    result = [r for s in sorted(groups) for r in groups[s][:counts[s]]]
    assert len(result)==n
    rng.shuffle(result)
    return result


def source_cohort():
    manifest=WORK/'development-manifest.json'
    audit=read(WORK/'data-audit.json')
    assert digest(manifest)==audit['development_manifest_sha256']
    data=read(manifest)
    # Only search the development train and selection roles. Calibration records
    # never become archive extraction targets and the final manifest is unopened.
    train=subset(data['train'],200,SEED)
    selection=subset(data['selection'],50,SEED,True)
    ta={x['source_group'] for x in train}
    va={x['source_group'] for x in selection}
    assert len(ta)==200 and len(va)==50 and not ta.intersection(va)
    choices={'train':train,'selection':selection}
    p=OUT/'cohort.json'
    if p.exists():
        assert read(p)==choices
    else:
        save(p,choices)
    return choices


def verify_canvas(raw,record):
    if sha256(raw).hexdigest()!=record['raw_sha256']:
        raise RuntimeError('Source digest mismatch')
    with Image.open(BytesIO(raw)) as opened:
        rgb=ImageOps.exif_transpose(opened).convert('RGB')
        base=ImageOps.fit(rgb,(192,192),Image.Resampling.LANCZOS)
    return base


def make_variants(base,row,ranges):
    key=int(row['source_group'][:16],16)
    def draw(label):
        return random.Random(key ^ int.from_bytes(label.encode(),'little'))
    blur=base.filter(ImageFilter.GaussianBlur(draw('blur').uniform(*ranges['blur'])*1.5))
    dark=ImageEnhance.Brightness(base).enhance(draw('light').uniform(*ranges['light']))
    qlo,qhi=ranges['jpeg']
    q=qlo+int(draw('jpeg').random()*(qhi-qlo+1))
    with BytesIO() as buffer:
        base.save(buffer,format='JPEG',quality=q,subsampling=2)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            jpeg=compressed.convert('RGB')
    rng=draw('occlusion')
    area=192**2*rng.uniform(*ranges['occlusion'])
    aspect=rng.uniform(.7,1.4)
    cx,cy=rng.uniform(.37,.63),rng.uniform(.37,.63)
    color=tuple(rng.randint(0,255) for _ in range(3))
    width,height=round(math.sqrt(area*aspect)),round(math.sqrt(area/aspect))
    x=min(192-width,max(0,round(cx*192-width/2)))
    y=min(192-height,max(0,round(cy*192-height/2)))
    occluded=base.copy()
    occluded.paste(color,(x,y,x+width,y+height))
    return [base,blur,dark,jpeg,occluded]


def prepare(cohort):
    cache=OUT/'data'
    cache.mkdir(exist_ok=True)
    archive=ROOT/'data/raw/quality-flowers/flower_photos.tgz'
    audit=read(WORK/'data-audit.json')
    assert digest(archive)==audit['archive_sha256']
    plan=read(WORK/'study-plan.json')
    params=plan['severity_protocol']
    ranges={'ordinary':params['ordinary'],'train_subtle':params['development_subtle_training_support'],
            'subtle':params['subtle_heldout_interpolation'],'strong':params['strong_shift']}
    expected={('train',r) for r in (*REGIMES,'train_subtle')}|{('selection',r) for r in REGIMES}
    signatures={'protocol_sha256':digest(WORK/'study-plan.json'),'runner_sha256':digest(Path(__file__)),
                'cohort_sha256':digest(OUT/'cohort.json')}
    if (cache/'complete.json').is_file():
        assert read(cache/'complete.json')==signatures
        return
    start=time.perf_counter()
    lookups={r['archive_member']:(role,i,r) for role,seq in cohort.items() for i,r in enumerate(seq)}
    arrays={}
    for role,reg in expected:
        arrays[role,reg]=np.lib.format.open_memmap(cache/f'{role}-{reg}.npy',mode='w+',dtype=np.uint8,
                                                  shape=(len(cohort[role])*5,192,192,3))
    seen=set()
    latency_cache=cache/'encoded-selection'
    latency_cache.mkdir(exist_ok=True)
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            if member.name not in lookups:
                continue
            role,i,row=lookups[member.name]
            base=verify_canvas(tar.extractfile(member).read(),row)
            for q,reg in sorted(expected):
                if q!=role:
                    continue
                for col,image in enumerate(make_variants(base,row,ranges[reg])):
                    arrays[role,reg][5*i+col]=np.asarray(image)
                    if role=='selection' and i<12 and (reg=='ordinary' or col!=0):
                        with (latency_cache/f'{reg}-{i:02}-{col}.png').open('wb') as f:
                            image.save(f,format='PNG')
            seen.add(member.name)
    assert seen==lookups.keys()
    for a in arrays.values():a.flush()
    save(cache/'complete.json',signatures)
    save(cache/'preparation-timing.json',{'wall_s':time.perf_counter()-start,'unique_originals':len(seen),
                                          'encoded_transport':'lossless PNG bytes of already degraded canvas'})


class MultiScale(nn.Module):
    def __init__(self):
        super().__init__()
        reference=make_model('residual',SEED)
        self.early=nn.Sequential(*list(reference.children())[:5])
        self.late=nn.Sequential(*list(reference.children())[5:7])
        self.head=nn.Linear(576,5)

    def forward(self,x):
        early=self.early(x)
        late=self.late(early)
        joined=torch.cat((F.adaptive_avg_pool2d(early,3).flatten(1),late.flatten(1)),1)
        return self.head(joined)


def network(arm):
    torch.manual_seed(SEED)
    if arm=='R5':
        return MultiScale()
    if arm in ('P0','P1'):
        model=make_model('mobile',SEED)
        if arm=='P1':
            model[1].requires_grad_(True)
            for m in model[1].modules():
                if isinstance(m,nn.BatchNorm2d):
                    m.requires_grad_(False)
        return model
    return make_model('residual',SEED)


def to_array(arr,side):
    if side==192:return arr
    return np.stack([np.asarray(Image.fromarray(x).resize((side,side),Image.Resampling.BILINEAR)) for x in arr])


def tensor(batch,imagenet):
    x=torch.from_numpy(np.array(batch,copy=True)).permute(0,3,1,2).float().div_(255)
    if imagenet:
        x.sub_(torch.tensor([.485,.456,.406]).view(1,3,1,1))
        x.div_(torch.tensor([.229,.224,.225]).view(1,3,1,1))
    return x


def load_arrays(role,keys,size):
    return {r:to_array(np.load(OUT/'data'/f'{role}-{r}.npy',mmap_mode='r'),size) for r in keys}


@torch.inference_mode()
def features(model,arr):
    chunks=[model[1](model[0](tensor(arr[i:i+BATCH],True))).clone() for i in range(0,len(arr),BATCH)]
    return torch.cat(chunks)


@torch.inference_mode()
def infer(model,arr,imagenet,cached=False):
    model.eval()
    return torch.cat([model(x if cached else tensor(x,imagenet))
                      for x in (arr[i:i+BATCH] for i in range(0,len(arr),BATCH))])


def metrics(logits):
    y=np.arange(len(logits))%5
    x=logits.double()
    prob=x.softmax(1).numpy()
    pred=prob.argmax(1)
    confidence=prob.max(1)
    correct=pred==y
    cm=confusion_matrix(y,pred,labels=list(range(5)))
    precisions,recalls,f1s,support=precision_recall_fscore_support(y,pred,labels=list(range(5)),zero_division=0)
    idx=np.minimum((confidence*10).astype(int),9)
    bins=[]
    for j in range(10):
        mask=idx==j
        if mask.any():
            bins.append({'bin':j,'count':int(mask.sum()),'confidence':float(confidence[mask].mean()),
                         'accuracy':float(correct[mask].mean())})
    ece=sum(b['count']*abs(b['confidence']-b['accuracy']) for b in bins)/len(y)
    out={'loss_ce':float(F.cross_entropy(x,torch.from_numpy(y))),
         'accuracy':float(correct.mean()),'macro_precision':float(precisions.mean()),
         'macro_recall':float(recalls.mean()),'macro_f1':float(f1s.mean()),'raw_ece':ece,'raw_ece_bins':bins,
         'clean_to_corrupted':float(cm[0,1:].sum()/cm[0].sum()),
         'corrupted_to_clean':float(cm[1:,0].sum()/cm[1:,:].sum()),
         'blur_to_clean':float(cm[1,0]/cm[1].sum()),'low_light_to_clean':float(cm[2,0]/cm[2].sum()),
         'confusion_matrix':cm.tolist(),
         'per_class':{k:{'precision':float(precisions[i]),'recall':float(recalls[i]),
                         'f1':float(f1s[i]),'n':int(support[i])} for i,k in enumerate(LABELS)}}
    return out,prob


def training_plan(arm,epoch,n,hard):
    # R1 and R2 both see exactly two ordinary and two subtle slots per original.
    # R1 phase offsets are permuted across sources. R2 orders the same exposures.
    offsets=np.arange(n)%4
    np.random.default_rng(SEED).shuffle(offsets)
    phase=np.full(n,epoch) if arm=='R2' else (offsets+epoch)%4
    selector=np.repeat((phase>=2).astype(int) if arm!='R0' else np.zeros(n,dtype=int),5)
    selector[::5]=0
    indices=np.arange(n*5)
    rng=np.random.default_rng(SEED+epoch)
    if arm=='R4' and epoch>0:
        for band in range(2):
            for cls in range(5):
                stratum=np.flatnonzero((selector==band)&(indices%5==cls))
                if not len(stratum):
                    continue
                hardness=hard[band,stratum]
                weights=.5/len(stratum)+.5*hardness/hardness.sum()
                indices[stratum]=rng.choice(stratum,len(stratum),replace=True,p=weights)
    order=rng.permutation(len(indices))
    return selector[order],indices[order]


def assemble(bank,bands,idx,imagenet,cached):
    if cached:
        # The cached head can consume ordinary tensors, not inference tensors.
        result=torch.empty((len(idx),bank['ordinary'].shape[1]))
    else:
        result=np.empty((len(idx),*bank['ordinary'].shape[1:]),dtype=np.uint8)
    for i,r in enumerate(AUGMENTED):
        mask=bands==i
        if mask.any():result[mask]=bank[r][idx[mask]]
    return result if cached else tensor(result,imagenet)


def repeated_cpu_timing(net,side,imagenet):
    arrays=[p.read_bytes() for p in sorted((OUT/'data/encoded-selection').glob('*.png'))]
    rng=random.Random(SEED)
    rng.shuffle(arrays)
    @torch.inference_mode()
    def one(raw):
        with Image.open(BytesIO(raw)) as image:
            x=ImageOps.exif_transpose(image).convert('RGB')
            if x.size!=(side,side):x=x.resize((side,side),Image.Resampling.BILINEAR)
            batch=np.asarray(x)[None]
        return int(net(tensor(batch,imagenet)).argmax(1).item())
    net.eval()
    for value in arrays[:15]:one(value)
    values=[]
    for value in arrays[:100]:
        start=time.perf_counter_ns()
        one(value)
        values.append((time.perf_counter_ns()-start)/1e6)
    return {'median_ms':float(np.median(values)),'p95_ms':float(np.percentile(values,95)),
            'warmups':15,'measured':len(values),'transport':'lossless PNG of degraded 192px canvas',
            'scope':'in-memory bytes through decode, EXIF orientation, model input resize, normalization, forward and argmax',
            'resize_occurred':side!=192,'disk_io_included':False}


def export_predictions(path,train_rows,val_rows,all_probs):
    with path.open('w',encoding='utf-8',newline='') as f:
        columns=['role','regime','source_group','condition','prediction','score',*['p_'+x.lower().replace(' ','_') for x in LABELS]]
        writer=csv.writer(f)
        writer.writerow(columns)
        for role,rows in [('train',train_rows),('selection',val_rows)]:
            for reg in REGIMES:
                for i,prob in enumerate(all_probs[role,reg]):
                    pred=int(prob.argmax())
                    writer.writerow([role,reg,rows[i//5]['source_group'],LABELS[i%5],LABELS[pred],prob[pred],*prob])


def run_arm(arm):
    seed_device()
    stage=time.perf_counter()
    here=OUT/'fits'/arm
    here.mkdir(parents=True,exist_ok=True)
    done=here/'result.json'
    if done.exists():
        result=read(done)
        assert result['checkpoint_sha256']==digest(here/'best.pt')
        assert result['predictions_sha256']==digest(here/'predictions.csv')
        assert read(here/'config.json')['runner_sha256']==digest(Path(__file__))
        return
    cohort=source_cohort()
    plan=read(WORK/'study-plan.json')
    size=192 if arm=='R6' else 128
    imagenet=arm.startswith('P')
    cached=arm=='P0'
    model=network(arm)
    fit=model[-1] if cached else model
    if arm=='P1':
        params=[{'params':list(model[-1].parameters()),'lr':.003},
                {'params':[p for p in model[1].parameters() if p.requires_grad],'lr':.0002}]
        opt=torch.optim.AdamW(params,weight_decay=.0001)
    else:
        opt=torch.optim.AdamW([p for p in fit.parameters() if p.requires_grad],
                              lr=.003 if imagenet else .001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=.00005) if arm=='R7' else None
    cfg={**next(row for row in plan['controls'] if row['id']==arm),'seed':SEED,'epochs':EPOCHS,'batch':BATCH,
         'side':size,'optimizer':'AdamW','initial_lr':[g['lr'] for g in opt.param_groups],'weight_decay':.0001,
         'loss':'focal gamma=2' if arm=='R3' else 'cross_entropy',
         'selection_rule':'maximize min(subtle, strong) macro F1, then ordinary macro F1, earliest tie',
         'runner_sha256':digest(Path(__file__)),'plan_sha256':digest(WORK/'study-plan.json'),
         'cohort_sha256':digest(OUT/'cohort.json')}
    save(here/'config.json',cfg)
    train=load_arrays('train',(*REGIMES,'train_subtle'),size)
    val=load_arrays('selection',REGIMES,size)
    cache_time=0.
    if cached:
        start=time.perf_counter()
        model.eval()
        train={r:features(model,a).clone() for r,a in train.items()}
        val={r:features(model,a).clone() for r,a in val.items()}
        cache_time=time.perf_counter()-start
    history=[]
    hard=np.ones((2,len(train['ordinary'])))
    best=None
    for epoch in range(EPOCHS):
        start,cpu=time.perf_counter(),time.process_time()
        fit.train()
        if arm=='P1':
            model[0].eval()
            for part in model[1].modules():
                if isinstance(part,nn.BatchNorm2d):part.eval()
        bands,order=training_plan(arm,epoch,len(cohort['train']),hard)
        objective=0.
        for start_idx in range(0,len(order),BATCH):
            b=bands[start_idx:start_idx+BATCH]
            ids=order[start_idx:start_idx+BATCH]
            x=assemble(train,b,ids,imagenet,cached)
            y=torch.from_numpy(ids%5)
            opt.zero_grad(set_to_none=True)
            if arm=='P1':
                with torch.no_grad(): front=model[0](x)
                z=model[-1](model[1](front))
            else:
                z=fit(x)
            ce=F.cross_entropy(z,y,reduction='none')
            losses=(1-torch.exp(-ce)).square()*ce if arm=='R3' else ce
            loss=losses.mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective')
            loss.backward()
            opt.step()
            objective+=float(loss.detach())*len(ids)
            if arm=='R4':
                hard[b,ids]=.7*hard[b,ids]+.3*np.maximum(.01,ce.detach().numpy())
        fit_s=time.perf_counter()-start
        endcpu=time.process_time()-cpu
        metric_start=time.perf_counter()
        train_metric,_=metrics(infer(fit,train['ordinary'],imagenet,cached))
        val_stats={}
        for reg in REGIMES:val_stats[reg],_=metrics(infer(fit,val[reg],imagenet,cached))
        row={'epoch':epoch+1,'train_objective':objective/len(order),
             'learning_rates':[g['lr'] for g in opt.param_groups],'optimization_s':fit_s,
             'process_cpu_s':endcpu,'evaluation_s':time.perf_counter()-metric_start,
             'peak_working_set_mib':memory_mib(),
             'training_ordinary':train_metric,'selection':val_stats}
        history.append(row)
        score=(min(val_stats[r]['macro_f1'] for r in ('subtle','strong')),val_stats['ordinary']['macro_f1'])
        if best is None or score>best:
            best=score
            best_epoch=epoch+1
            temp=here/'best.tmp'
            torch.save(model.state_dict(),temp)
            os.replace(temp,here/'best.pt')
        if scheduler:scheduler.step()
        save(here/'history.json',history)
        print(f"{arm} epoch {epoch+1}: ordinary {val_stats['ordinary']['macro_f1']:.3f}, subtle {val_stats['subtle']['macro_f1']:.3f}, strong {val_stats['strong']['macro_f1']:.3f}",flush=True)
    model.load_state_dict(torch.load(here/'best.pt',map_location='cpu',weights_only=True))
    model.eval()
    outcomes={}
    all_prob={}
    for role,bank in [('train',train),('selection',val)]:
        outcomes[role]={}
        for r in REGIMES:
            # P0 caches the fixed representation so exploratory metric passes only score the head.
            outcomes[role][r],all_prob[role,r]=metrics(infer(fit,bank[r],imagenet,cached))
    export_predictions(here/'predictions.csv',cohort['train'],cohort['selection'],all_prob)
    timing=repeated_cpu_timing(model,size,imagenet)
    result={'id':arm,'configuration':cfg,'selected_epoch':best_epoch,'metrics':outcomes,'latency':timing,
            'parameters':sum(p.numel() for p in model.parameters()),
            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'checkpoint_bytes':(here/'best.pt').stat().st_size,'checkpoint_sha256':digest(here/'best.pt'),
            'predictions_sha256':digest(here/'predictions.csv'),'training_optimization_s':sum(x['optimization_s'] for x in history),
            'epoch_metrics_s':sum(x['evaluation_s'] for x in history),'frozen_feature_cache_s':cache_time,
            'peak_working_set_mib':memory_mib(),'total_wall_s':time.perf_counter()-stage}
    save(done,result)
    print(f'{arm} complete: selected epoch {best_epoch}; P95 {timing["p95_ms"]:.2f} ms',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=ARMS)
    ap.add_argument('--prepare',action='store_true')
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.prepare:prepare(source_cohort())
    elif args.arm:run_arm(args.arm)
    else:raise SystemExit('Use --prepare or --arm')


if __name__=='__main__':
    main()
