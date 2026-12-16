"""Freeze and open the target-driven Flowers evaluation exactly once."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import torch

import train_pilot as pilot
from train_full import ARMS, SEEDS, OUT as DEVELOPMENT, WORK

FINAL=WORK/'runs/locked-evaluation'
FREEZE=FINAL/'freeze.json'
RECEIPT=FINAL/'opening-receipt.json'
REGS=pilot.REGIMES
LABELS=pilot.LABELS
ARCHIVE=pilot.ROOT/'data/raw/quality-flowers/flower_photos.tgz'
BINS=10


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def manifest_roles():
    p=WORK/'development-manifest.json'
    audit=pilot.read(WORK/'data-audit.json')
    assert pilot.digest(p)==audit['development_manifest_sha256']
    return pilot.read(p)


def extract_panels(records, recipes, destination):
    audit=pilot.read(WORK/'data-audit.json')
    assert pilot.digest(ARCHIVE)==audit['archive_sha256']
    destination.mkdir(exist_ok=True)
    lookup={r['archive_member']:(i,r) for i,r in enumerate(records)}
    assert len(lookup)==len(records)
    arrays={r:np.lib.format.open_memmap(destination/f'{r}.npy',mode='w+',dtype=np.uint8,
                                       shape=(len(records)*5,192,192,3)) for r in recipes}
    visited=set()
    with tarfile.open(ARCHIVE,'r|gz') as archive:
        for m in archive:
            if m.name not in lookup:continue
            i, row=lookup[m.name]
            raw=archive.extractfile(m).read()
            base=pilot.verify_canvas(raw,row)
            for regime,ranges in recipes.items():
                arrays[regime][i*5:i*5+5]=np.stack([np.asarray(x) for x in pilot.make_variants(base,row,ranges)])
            visited.add(m.name)
    assert visited==lookup.keys()
    for a in arrays.values():a.flush()
    return arrays


def model(entry):
    pilot.SEED=entry['seed']
    net=pilot.network(entry['arm'])
    weights=DEVELOPMENT/'fits'/entry['id']/'best.pt'
    assert pilot.digest(weights)==entry['checkpoint_sha256']
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    return net.eval()


@torch.inference_mode()
def logits(net,array,side,indices=None):
    pieces=[]
    count=len(array) if indices is None else len(indices)
    for start in range(0,count,32):
        keys=slice(start,start+32) if indices is None else indices[start:start+32]
        batch=pilot.to_array(array[keys],side)
        pieces.append(net(pilot.tensor(batch,False)).double().numpy())
    return np.concatenate(pieces)


def probability_metrics(z,y,t):
    s=z/t
    prob=softmax(s,axis=1)
    pred=prob.argmax(1)
    confidence=prob.max(1)
    correct=pred==y
    ids=np.minimum((confidence*BINS).astype(int),BINS-1)
    bins=[]
    for k in range(BINS):
        keep=ids==k
        bins.append({'bin':k,'count':int(keep.sum()),'confidence':float(confidence[keep].mean()) if keep.any() else None,
                     'accuracy':float(correct[keep].mean()) if keep.any() else None})
    expected=np.eye(len(LABELS))[y]
    result={'ece':sum(b['count']*abs(b['confidence']-b['accuracy']) for b in bins if b['count'])/len(y),
            'brier':float(np.mean(np.square(prob-expected).sum(1))),
            'nll':float(np.mean(logsumexp(s,axis=1)-s[np.arange(len(y)),y])),
            'bins':bins}
    return result,prob


def metrics(z,y,temp):
    raw,p=probability_metrics(z,y,1.)
    cal,q=probability_metrics(z,y,temp)
    pred=p.argmax(1)
    assert np.array_equal(pred,q.argmax(1))
    cm=confusion_matrix(y,pred,labels=list(range(5)))
    tp=np.diag(cm)
    tn=int(cm.sum())-cm.sum(0)-cm.sum(1)+tp
    specificity=tn/(int(cm.sum())-cm.sum(1))
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=list(range(5)),zero_division=0)
    result={'accuracy':float((pred==y).mean()),'balanced_accuracy':float(recall.mean()),
            'macro_precision':float(precision.mean()),'macro_recall':float(recall.mean()),
            'macro_f1':float(f1.mean()),'weighted_precision':float(np.average(precision,weights=support)),
            'weighted_recall':float(np.average(recall,weights=support)),'weighted_f1':float(np.average(f1,weights=support)),
            'macro_specificity':float(specificity.mean()),'confusion_matrix':cm.tolist(),
            'per_class':{label:{'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),
                                'specificity':float(specificity[i]),'support':int(support[i])} for i,label in enumerate(LABELS)},
            'raw':raw,'calibrated':cal}
    return result,p,q


def skeleton():
    plan=pilot.read(WORK/'study-plan.json')
    severity=plan['severity_protocol']
    guards=plan['goals']
    audit=pilot.read(WORK/'data-audit.json')
    return {
        'version':'target-driven-final-1','selected_arm':'R6','selection_basis':'Frozen full-development ranking, model-selection groups only',
        'comparator_policy':'R0 ordinary-only, R1 multi-severity, R5 multi-scale. All three existing checkpoints per arm. Comparison only with no reselection.',
        'seeds':list(SEEDS),'regimes':{'ordinary':severity['ordinary'],'subtle':severity['subtle_heldout_interpolation'],'strong':severity['strong_shift']},
        'labels':list(LABELS),'canvas_px':192,'resize':'train_pilot.to_array; PIL bilinear after common canvas; no resize at 192',
        'perturbation':'train_pilot.make_variants, source-keyed draws with shared clean controls and constant algorithm across severities',
        'shared_clean_predictions':True,'classifier':'five-way argmax, no reject or abstention threshold',
        'calibration':{'sources':150,'variant_count':750,'regime':'ordinary','method':'per-checkpoint positive scalar temperature minimizing multiclass NLL on calibration only',
                       'search':'bounded log T, T in [0.05,20]', 'ece':'10 equal-width bins on max class probability'},
        'targets':{'macro_recall':{'minimum':guards['macro_recall_min'],'scope':'each regime, seed mean'},
                   'subtle_macro_f1':{'minimum':guards['shifted_macro_f1_min'],'scope':'subtle, seed mean'},
                   'strong_macro_f1':{'minimum':guards['shifted_macro_f1_min'],'scope':'strong, seed mean'},
                   'calibrated_ece':{'maximum':guards['ece_max'],'scope':'each regime, seed mean; raw also reported'},
                   'parameters':{'maximum':guards['parameter_cap'],'scope':'each selected checkpoint'},
                   'native_cpu_p95_ms':{'maximum':guards['batch1_end_to_end_cpu_p95_ms_max'],'scope':'every seed; verified separately on native development selection JPEG bytes'},
                   'ordinary_macro_f1':{'minimum':guards['ordinary_f1_proposed_min'],'scope':'ordinary, seed mean'}},
        'source_archive_sha256':audit['archive_sha256'],'final_manifest_sha256':audit['locked_manifest_sha256'],
        'development_manifest_sha256':audit['development_manifest_sha256'],
        'full_protocol_sha256':pilot.digest(DEVELOPMENT/'full-protocol.json'),
        'development_ranking_sha256':pilot.digest(DEVELOPMENT/'analysis/ranking.csv'),
        'study_plan_sha256':pilot.digest(WORK/'study-plan.json'),
        'evaluator_sha256':pilot.digest(Path(__file__)),'generator_model_sha256':pilot.digest(Path(pilot.__file__)),
        'comparator_order':[f'{a}-seed{s}' for a in ARMS for s in SEEDS],
        'final_n_originals':200,'final_n_per_regime':1000,
        'visual_policy':'Grad-CAM uses development selection only. Final galleries use saved predictions and pixels from the single evaluation without new inference.'
    }


def calibration_freeze():
    FINAL.mkdir(parents=True,exist_ok=True)
    if FREEZE.exists() or RECEIPT.exists():
        raise RuntimeError('A freeze or opening receipt already exists')
    with (DEVELOPMENT/'analysis/ranking.csv').open(newline='',encoding='utf-8') as f:
        assert next(csv.DictReader(f))['arm']=='R6'
    spec=skeleton()
    manifest=manifest_roles()
    records=manifest['calibration']
    assert len(records)==150 and len({r['source_group'] for r in records})==150
    assert not {r['source_group'] for r in records}.intersection(r['source_group'] for role in ('train','selection') for r in manifest[role])
    a=extract_panels(records,{'ordinary':spec['regimes']['ordinary']},FINAL/'calibration-inputs')['ordinary']
    y=np.arange(len(a))%5
    entries=[]
    for ident in spec['comparator_order']:
        folder=DEVELOPMENT/'fits'/ident
        result=pilot.read(folder/'result.json')
        latency=pilot.read(folder/'native-latency.json')
        entry={'id':ident,'arm':result['arm'],'seed':result['seed'],'selected_epoch':result['selected_epoch'],
               'side_px':result['config']['size'],'checkpoint_sha256':result['checkpoint_sha256'],
               'parameters':result['parameters'],'trainable_parameters':result['trainable_parameters'],
               'checkpoint_bytes':result['checkpoint_bytes'],'native_latency':latency,
               'canonical_latency':result['canonical_latency']}
        assert latency['checkpoint_sha256']==entry['checkpoint_sha256']
        net=model(entry)
        z=logits(net,a,entry['side_px'])
        def objective(log_t):
            s=z/np.exp(log_t)
            return float(np.mean(logsumexp(s,axis=1)-s[np.arange(len(y)),y]))
        fit=minimize_scalar(objective,bounds=(np.log(.05),np.log(20.)),method='bounded')
        assert fit.success
        temperature=float(np.exp(fit.x))
        entry['temperature']=temperature
        entry['calibration_ordinary'],_,_=metrics(z,y,temperature)
        entries.append(entry)
        print(f'Calibration frozen for {ident}: T={temperature:.5f}',flush=True)
    spec['fits']=entries
    spec['frozen_utc']=timestamp()
    pilot.save(FREEZE,spec)
    print('Frozen three R6 checkpoints, nine comparator checkpoints, calibration and all target definitions.',flush=True)


def evaluate_once():
    if RECEIPT.exists() or not FREEZE.exists():
        raise RuntimeError('Final opening receipt already present or freeze missing')
    spec=pilot.read(FREEZE)
    expected=skeleton()
    assert all(spec[k]==v for k,v in expected.items())
    assert spec['comparator_order']==[r['id'] for r in spec['fits']]
    path=WORK/'locked-final-manifest.json'
    assert pilot.digest(path)==spec['final_manifest_sha256']
    for entry in spec['fits']:
        p=DEVELOPMENT/'fits'/entry['id']/'best.pt'
        assert pilot.digest(p)==entry['checkpoint_sha256'] and p.stat().st_size==entry['checkpoint_bytes']
    with RECEIPT.open('x',encoding='utf-8') as f:
        json.dump({'opened_utc':timestamp(),'freeze_sha256':pilot.digest(FREEZE),
                   'manifest_sha256':spec['final_manifest_sha256'],'scope':'Target-driven Flowers final partition only'},f,indent=2)
        f.write('\n')
    records=pilot.read(path)
    assert len(records)==200 and len({r['source_group'] for r in records})==200
    dev=manifest_roles()
    assert not {r['source_group'] for r in records}.intersection(r['source_group'] for seq in dev.values() for r in seq)
    arrays=extract_panels(records,spec['regimes'],FINAL/'final-inputs')
    labels=np.arange(1000)%5
    altered=np.flatnonzero(labels!=0)
    data={}
    file=FINAL/'predictions.csv'
    fields=['run','regime','source_group','condition','predicted']+[f'{mode}_{i}' for mode in ('logit','raw_p','cal_p') for i in range(5)]
    with file.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(fields)
        for entry in spec['fits']:
            net=model(entry)
            base=logits(net,arrays['ordinary'],entry['side_px'])
            results={}
            for regime in REGS:
                z=base.copy()
                if regime!='ordinary':
                    z[altered]=logits(net,arrays[regime],entry['side_px'],altered)
                m,p,q=metrics(z,labels,entry['temperature'])
                results[regime]=m
                writer.writerows((entry['id'],regime,records[i//5]['source_group'],LABELS[labels[i]],
                                  LABELS[int(p[i].argmax())],*z[i],*p[i],*q[i]) for i in range(len(labels)))
            stream.flush()
            data[entry['id']]=results
            pilot.save(FINAL/f"{entry['id']}.json",results)
            print(f"Final scored {entry['id']} once, three regimes",flush=True)
    pilot.save(FINAL/'metrics.json',{'results':data,'freeze_sha256':pilot.digest(FREEZE),
                                    'predictions_sha256':pilot.digest(file),'logical_predictions':36000,
                                    'unique_scored_cases_across_models':31200,
                                    'completed_utc':timestamp()})
    print('One-time final evaluation complete.',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['freeze','evaluate'])
    a=p.parse_args()
    pilot.seed_device()
    if a.stage=='freeze':calibration_freeze()
    else:evaluate_once()


if __name__=='__main__':
    main()
