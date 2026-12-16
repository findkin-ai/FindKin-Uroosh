"""Produce the prose development report from the completed, verified CPU results."""
import csv
import json
from pathlib import Path
from statistics import mean

from train_full import ARMS, SEEDS, OUT, WORK
from train_pilot import LABELS, REGIMES, digest

D=OUT/'analysis'
NAMES={'R0':'Ordinary-only residual','R1':'Multi-severity residual','R5':'Multi-scale residual','R6':'192 px residual'}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))


def pretty(aggregate):
    return f'{aggregate["mean"]:.3f} +/- {aggregate["sample_sd"]:.3f}'


def main():
    evidence=read(D/'three-seed-results.json')
    s=evidence['configurations']
    ranks=evidence['ranking']
    pairs=evidence['matched_effects']
    classes=rows(D/'per-class-three-seed.csv')
    quality=rows(D/'subtle-jpeg-by-quality.csv')
    all_conf=read(D/'all-confusions.json')
    proto=read(OUT/'full-protocol.json')
    audit=read(WORK/'data-audit.json')
    assert evidence['predictions_reconstructed']==135000
    assert proto['locked_manifest_expected_sha256']==audit['locked_manifest_sha256']
    assert digest(WORK/'locked-final-manifest.json')==audit['locked_manifest_sha256']
    assert not list(WORK.rglob('*opened*'))
    assert digest(Path('FindKin_AI341_Final_Submission.zip'))=='d618bb0af84e3b8a23a954f7c7fed8a871b06cb63723d4110cb7b3c60a92a6ab'
    assert digest(Path('report/findkin-submission-audit.pdf'))=='66a08134d568a9217c60e4928ce6d5013a4f4f219586b21f8be75bb53e59b08e'
    assert digest(Path('outputs/lfw-tuning-v2/demo/findkin_embedding.pt'))=='9e76c89342ee49553e4c52212892c9527692c46e2fb08317fbede3bc25abc036'
    best=ranks[0]
    winner=best['arm']
    results={arm:[read(OUT/'fits'/f'{arm}-seed{seed}'/'result.json') for seed in SEEDS] for arm in ARMS}
    curves={arm:[read(OUT/'fits'/f'{arm}-seed{seed}'/'history.json') for seed in SEEDS] for arm in ARMS}
    text=[
        '# Full CPU development results',
        'The grid contains 12 complete fits for seeds 42, 123, and 2026. All fits used the same 600 training originals and 150 selection originals. '
        'The frozen full protocol used 16 epochs at most and stopped after four non-improving selection epochs. The best checkpoint maximizes the lower '
        'of subtle and strong macro F1, then ordinary F1, then earliest epoch. Every regime contributes 750 selection predictions per fit. '
        'The calibration and final roles were excluded. Values with a dispersion are mean +/- sample SD across three training seeds on one split.',
        '## Selection metrics by corruption regime',
    ]
    for regime in REGIMES:
        text+=[f'### {regime.title()}',
               '| Configuration | Accuracy | Macro precision | Macro recall | Macro F1 | Raw ECE | Brier | NLL |',
               '|---|---:|---:|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            row=s[arm]['selection'][regime]
            text.append(f'| {arm} {NAMES[arm]} | '+' | '.join(pretty(row[k]) for k in
                        ('accuracy','macro_precision','macro_recall','macro_f1','raw_ece','raw_brier','loss_ce'))+' |')
        text.append('')
    text+=['## Training behavior',
           '| Arm | Selected / completed epoch by seed (42, 123, 2026) | First-epoch ordinary selection F1 | Selected ordinary train F1 | Selected ordinary selection F1 | Mean F1 gap |',
           '|---|---|---:|---:|---:|---:|']
    for arm in ARMS:
        rr=results[arm];hh=curves[arm]
        epochs=', '.join(f'{r["selected_epoch"]}/{r["epochs_trained"]}' for r in rr)
        first=mean(h[0]['selection']['ordinary']['macro_f1'] for h in hh)
        train=mean(r['metrics']['train']['ordinary']['macro_f1'] for r in rr)
        val=s[arm]['selection']['ordinary']['macro_f1']['mean']
        text.append(f'| {arm} | {epochs} | {first:.3f} | {train:.3f} | {val:.3f} | {train-val:+.3f} |')
    text+=['','Training curves report a fixed ordinary training panel per epoch alongside the optimization loss on the actual training mix. '
           'Selection metrics are tracked for all three conditions every epoch. A high ordinary training score and persistent ordinary selection gap '
           'are consistent with overfitting to the training distribution. Poor subtle scores and a change in corruption severity indicate a generalization '
           'gap across conditions. A plateau or early stop does not by itself identify underfitting. Checkpoint selection may favor a later or earlier epoch '
           'than the one with maximum ordinary F1. The saved curves retain both traces.',
           '## Matched comparisons and seed consistency',
           '| Arm vs parent | Regime | Delta F1 at seeds 42 / 123 / 2026 | Mean +/- SD | Paired source bootstrap 95% interval |',
           '|---|---|---|---:|---:|']
    for row in pairs:
        point=' / '.join(f'{row[f"delta_seed{i}"]:+.3f}' for i in SEEDS)
        text.append(f'| {row["arm"]} vs {row["parent"]} | {row["regime"]} | {point} | '
                    f'{row["delta_mean"]:+.3f} +/- {row["delta_seed_sd"]:.3f} | '
                    f'{row["source_bootstrap_lo"]:+.3f} to {row["source_bootstrap_hi"]:+.3f} |')
    r1=next(x for x in pairs if x['arm']=='R1' and x['regime']=='subtle')
    r6=next(x for x in pairs if x['arm']=='R6' and x['parent']=='R1' and x['regime']=='subtle')
    count_pos=sum(r6[f'delta_seed{i}']>0 for i in SEEDS)
    text+=['',
        f'Multi-severity training changed subtle macro F1 by {r1["delta_mean"]:+.3f} versus the ordinary-only full reference. '
        'The pilot used a smaller cohort and a shorter budget. A comparison between pilot and full results cannot isolate training duration.',
        f'Higher resolution improved subtle F1 in {count_pos}/3 matched seeds relative to R1. Both arms use the same source canvases and severity distribution. '
        'The paired source bootstrap holds weights fixed and is descriptive after model selection on these groups.',
        '## Subtle JPEG and clean-image errors']
    for arm in ('R0','R1','R5','R6'):
        cm=[all_conf[f'{arm}-seed{i}']['selection']['subtle'] for i in SEEDS]
        jpeg=mean(z[3][3]/150 for z in cm)
        dest=Counter({k:sum(z[3][j] for z in cm) for j,k in enumerate(LABELS) if j!=3})
        mainerror,n=dest.most_common(1)[0]
        clean=1-mean(z[0][0]/150 for z in cm)
        false=Counter({k:sum(z[0][j] for z in cm) for j,k in enumerate(LABELS) if j!=0})
        top,count=false.most_common(1)[0]
        text.append(f'- **{arm}.** Subtle JPEG recall was {jpeg:.1%}. Its most frequent JPEG error was {mainerror} '
                    f'({n}/450 across the three fits). {clean:.1%} of subtle-panel clean controls were classified as corrupted, '
                    f'most often as {top} ({count}/450).')
    text+=['','The three runs reuse the same 150 selection source groups, so the 450 predictions per class are not independent. '
           'The JPEG-quality table stratifies recorded predictions by generator quality. A quality-dependent pattern can motivate a development experiment. '
           'The table does not establish the causal contribution of image content, block artifacts or resize.',
           '## Efficiency and target status',
           '| Arm | Parameters | Checkpoint bytes | Native P50 ms | Native P95 ms | Optimization seconds | Epoch metric seconds | Peak working set MiB |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        q=s[arm]['resources']
        text.append(f'| {arm} | {int(q["parameters"]["mean"]):,} | {int(q["checkpoint_bytes"]["mean"]):,} | '
                    +' | '.join(pretty(q[k]) for k in ('native_median_ms','native_p95_ms','optimization_seconds',
                                                        'epoch_metrics_seconds','peak_working_set_mib'))+' |')
    text+=['','Native timing starts from encoded development JPEG bytes in memory and includes decode, orientation, RGB conversion, '
           'crop and resize, scaling, forward and classification. Disk I/O is excluded. The per-run table also includes a common encoded corruption-canvas timing.',
           '| Arm | Ordinary guardrail | Both shifted F1 targets | Recall in all regimes | Raw ECE in all regimes | All CPU P95 | Parameter cap |',
           '|---|---|---|---|---|---|---|']
    for r in ranks:
        text.append(f'| {r["arm"]} | '+' | '.join('Met' if r[k] else 'Missed' for k in (
            'ordinary_guardrail','both_shift_f1_targets','all_macro_recall_targets','all_raw_ece_targets',
            'all_seeds_latency_pass','parameter_cap_met'))+' |')
    text+=['',f'The ordinary guardrail floor was {best["ordinary_guardrail_floor"]:.3f}, the larger of 0.96 and the new ordinary-only reference minus 0.02. '
           'Discrimination and ECE columns describe three-seed regime means. The latency column checks every seed. No calibrated estimates are reported.',
           '## Recommended configuration',
           f'**{winner} ({NAMES[winner]})** ranked first using the predeclared ordinary guardrail and worst-shift criterion. '
           f'Its ordinary, subtle and strong macro F1 means were {best["ordinary_f1"]:.3f}, {best["subtle_f1"]:.3f} and {best["strong_f1"]:.3f}. '
           +('It met the ordinary guardrail on selection data.' if best['ordinary_guardrail'] else
              'It is an exploratory candidate because no configuration met the ordinary guardrail.')+
           ' Any calibration fit or final evaluation requires a separate approval. The 150 calibration groups and the 200 locked final groups remain excluded.',
           '## Evidence index',
           '- [Mean and sample SD for all regimes](three-seed-results.json)',
           '- [Per-run metrics](per-run-metrics.csv), [per-class results](per-class-three-seed.csv), [confusion matrices](all-confusions.json) and [JPEG quality buckets](subtle-jpeg-by-quality.csv)',
           '- [Epoch histories](training-validation-history.csv), [efficiency](efficiency-per-run.csv) and [matched effects](matched-effects.csv)',
           '- [Architecture diagrams](figures/architectures.png), [robustness and efficiency](figures/robustness-efficiency.png), and [subtle per-class recall](figures/subtle-per-class-recall.png)']
    for arm in ARMS:
        text.append(f'- {arm} [training](figures/training-{arm}.png) / [confusion](figures/confusions-{arm}.png) / [raw reliability](figures/reliability-{arm}.png)')
    (D/'FULL_DEVELOPMENT_REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(f'Completed development report, provisional winner {winner}. Verified protected archive, PDF and model hashes.',flush=True)


from collections import Counter
if __name__=='__main__':
    main()
