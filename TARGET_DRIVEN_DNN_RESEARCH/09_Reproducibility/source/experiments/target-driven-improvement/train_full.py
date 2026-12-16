"""Three-seed target-driven development grid. The final manifest is not opened."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

import train_pilot as pilot

WORK=Path(__file__).resolve().parent
OUT=WORK/'runs/full-development'
ARMS=('R0','R1','R5','R6')
SEEDS=(42,123,2026)
EPOCHS=16
PATIENCE=4
BATCH=32


def snapshot(path,value):
    temp=path.with_suffix('.tmp')
    torch.save(value,temp)
    os.replace(temp,path)


def protocol():
    design=pilot.read(WORK/'study-plan.json')
    audit=pilot.read(WORK/'data-audit.json')
    manifest=WORK/'development-manifest.json'
    assert pilot.digest(manifest)==audit['development_manifest_sha256']
    assert design['full']['max_epochs']==EPOCHS and design['full']['patience']==PATIENCE
    return {
        'arms':list(ARMS),'seeds':list(SEEDS),'budget_epochs':EPOCHS,'patience':PATIENCE,
        'batch_size':BATCH,'torch_threads':4,'input_roles':{'train':600,'selection':150},
        'excluded_roles':{'calibration':150,'final':200},
        'checkpoint_selection':['maximize min(subtle, strong) selection macro F1',
                                'maximize ordinary selection macro F1 on exact tie','earliest epoch on exact tie'],
        'optimizer':{'type':'AdamW','lr':.001,'weight_decay':.0001},
        'loss':'cross_entropy',
        'source_manifest_sha256':pilot.digest(manifest),
        'locked_manifest_expected_sha256':audit['locked_manifest_sha256'],
        'study_plan_sha256':pilot.digest(WORK/'study-plan.json'),
        'runner_sha256':pilot.digest(Path(__file__)),
        'pilot_module_sha256':pilot.digest(Path(pilot.__file__)),
        'allocation':'R0 ordinary only; R1/R5/R6 use two ordinary and two subtle exposures per source each four-epoch cycle',
        'training_history':'Fixed ordinary train panel after each epoch; optimization CE on the actual epoch mixture. Complete three-regime train metrics at selected epoch.',
        'selection_history':'Fixed ordinary, subtle interpolation and strong selection panels after each epoch',
        'architecture_guardrail':'ordinary F1 >= max(0.96, paired R0 ordinary F1 - 0.02)',
        'deployment_target_status':'development only, raw ECE before any calibration',
    }


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    expected=protocol()
    p=OUT/'full-protocol.json'
    if p.exists():
        assert pilot.read(p)==expected
    else:
        pilot.save(p,expected)
    manifest=pilot.read(WORK/'development-manifest.json')
    cohort={role:manifest[role] for role in ('train','selection')}
    assert {key:len(value) for key,value in cohort.items()}==expected['input_roles']
    seen=[]
    for role,items in cohort.items():
        ids={row['source_group'] for row in items}
        assert len(ids)==len(items) and not any(ids.intersection(previous) for previous in seen)
        seen.append(ids)
    assert not any(seen[0].union(seen[1]).intersection({r['source_group'] for r in manifest['calibration']}) for _ in (0,))
    pilot.OUT=OUT
    path=OUT/'cohort.json'
    if path.exists():
        assert pilot.read(path)==cohort
    else:
        pilot.save(path,cohort)
    pilot.prepare(cohort)
    print('Frozen 12-fit development protocol and prepared only 600 train and 150 selection sources.',flush=True)


def state_digest(state):
    h=hashlib.sha256()
    for tensor in state.values():
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def fit(arm,seed):
    pilot.OUT=OUT
    pilot.SEED=seed
    pilot.seed_device()
    frozen=OUT/'full-protocol.json'
    assert pilot.read(frozen)==protocol()
    cohort=pilot.read(OUT/'cohort.json')
    here=OUT/'fits'/f'{arm}-seed{seed}'
    here.mkdir(parents=True,exist_ok=True)
    size=192 if arm=='R6' else 128
    config={'arm':arm,'seed':seed,'size':size,'parent':{'R0':None,'R1':'R0','R5':'R1','R6':'R1'}[arm],
            'epoch_budget':EPOCHS,'patience':PATIENCE,'protocol_sha256':pilot.digest(frozen),
            'cohort_sha256':pilot.digest(OUT/'cohort.json')}
    cfg=here/'config.json'
    if cfg.exists():assert pilot.read(cfg)==config
    else:pilot.save(cfg,config)
    done=here/'result.json'
    if done.exists():
        result=pilot.read(done)
        assert result['checkpoint_sha256']==pilot.digest(here/'best.pt')
        assert result['predictions_sha256']==pilot.digest(here/'predictions.csv')
        print(f'{here.name}: verified completed hashes, skipped',flush=True)
        return
    start_total=time.perf_counter()
    model=pilot.network(arm)
    init=state_digest(model.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    train=pilot.load_arrays('train',pilot.AUGMENTED,size)
    val=pilot.load_arrays('selection',pilot.REGIMES,size)
    history=[]
    best=None
    best_epoch=0
    best_state=None
    resume=here/'resume.pt'
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        assert state['config']==config and state['initialization_sha256']==init
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.random.set_rng_state(state['rng'])
        history=state['history'];best=tuple(state['score']);best_epoch=state['best_epoch'];best_state=state['best_weights']
        print(f'{here.name}: resumed after epoch {len(history)}',flush=True)
    else:
        print(f'{here.name}: training started',flush=True)
    for epoch in range(len(history),EPOCHS):
        if history and len(history)-best_epoch>=PATIENCE:
            break
        model.train()
        t,cpu=time.perf_counter(),time.process_time()
        bands,ids=pilot.training_plan(arm,epoch,len(cohort['train']),None)
        objective=0.
        for offset in range(0,len(ids),BATCH):
            chosen=ids[offset:offset+BATCH]
            x=pilot.assemble(train,bands[offset:offset+BATCH],chosen,False,False)
            y=torch.from_numpy(chosen%5)
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x),y)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite optimization loss')
            loss.backward()
            optimizer.step()
            objective+=float(loss.detach())*len(chosen)
        fit_wall=time.perf_counter()-t
        fit_cpu=time.process_time()-cpu
        ev=time.perf_counter()
        train_metrics,_=pilot.metrics(pilot.infer(model,train['ordinary'],False))
        selection={reg:pilot.metrics(pilot.infer(model,data,False))[0] for reg,data in val.items()}
        score=(min(selection[reg]['macro_f1'] for reg in ('subtle','strong')),selection['ordinary']['macro_f1'])
        if best is None or score>best:
            best=score
            best_epoch=epoch+1
            best_state={key:v.detach().clone() for key,v in model.state_dict().items()}
        entry={'epoch':epoch+1,'training_objective_ce':objective/len(ids),'learning_rate':optimizer.param_groups[0]['lr'],
               'optimization_s':fit_wall,'optimization_cpu_s':fit_cpu,'metric_s':time.perf_counter()-ev,
               'peak_working_set_mib':pilot.memory_mib(),'train_ordinary':train_metrics,'selection':selection}
        history.append(entry)
        snapshot(resume,{'config':config,'initialization_sha256':init,'model':model.state_dict(),
                         'optimizer':optimizer.state_dict(),'rng':torch.random.get_rng_state(),'history':history,
                         'score':best,'best_epoch':best_epoch,'best_weights':best_state})
        pilot.save(here/'history.json',history)
        print(f"{here.name} {epoch+1:02d}: "+', '.join(f"{reg}={selection[reg]['macro_f1']:.4f}" for reg in pilot.REGIMES),flush=True)
    if not history or best_state is None:raise RuntimeError('No valid trained state')
    pilot.save(here/'history.json',history)
    model.load_state_dict(best_state)
    snapshot(here/'best.pt',best_state)
    del train
    outcomes={}
    all_probs={}
    for role,source in [('train',pilot.load_arrays('train',pilot.REGIMES,size)),('selection',val)]:
        outcomes[role]={}
        for reg,data in source.items():
            outcomes[role][reg],all_probs[role,reg]=pilot.metrics(pilot.infer(model,data,False))
        del source
    pred=here/'predictions.csv'
    pilot.export_predictions(pred,cohort['train'],cohort['selection'],all_probs)
    canonical=pilot.repeated_cpu_timing(model,size,False)
    result={'id':here.name,'arm':arm,'seed':seed,'config':config,'selected_epoch':best_epoch,
            'epochs_trained':len(history),'stopped_early':len(history)<EPOCHS,'metrics':outcomes,
            'canonical_latency':canonical,'checkpoint_sha256':pilot.digest(here/'best.pt'),
            'predictions_sha256':pilot.digest(pred),'initialization_sha256':init,
            'parameters':sum(x.numel() for x in model.parameters()),
            'trainable_parameters':sum(x.numel() for x in model.parameters() if x.requires_grad),
            'checkpoint_bytes':(here/'best.pt').stat().st_size,
            'optimization_seconds':sum(x['optimization_s'] for x in history),
            'optimization_cpu_seconds':sum(x['optimization_cpu_s'] for x in history),
            'epoch_metrics_seconds':sum(x['metric_s'] for x in history),
            'peak_working_set_mib':max([pilot.memory_mib()]+[x['peak_working_set_mib'] for x in history]),
            'completion_phase_wall_s':time.perf_counter()-start_total}
    pilot.save(done,result)
    print(f'{here.name}: selected epoch {best_epoch} after {len(history)} epochs',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--arm',choices=ARMS)
    p.add_argument('--seed',type=int,choices=SEEDS)
    args=p.parse_args()
    if args.prepare:prepare()
    elif args.arm and args.seed:fit(args.arm,args.seed)
    else:p.error('Select --prepare or an arm and seed')


if __name__=='__main__':
    main()
