"""Finalize documentation and the evidence-only notebook for the locked research package."""
from collections import Counter
import csv
from pathlib import Path
import re
from shutil import copy2
import statistics as st
import zipfile

import nbformat
from nbclient import NotebookClient

import train_pilot as pilot

WORK=Path(__file__).resolve().parent
ROOT=pilot.ROOT
PACK=ROOT/'TARGET_DRIVEN_DNN_RESEARCH'
MET=PACK/'03_Metrics'
REPORT=PACK/'01_Reports'
EVIDENCE=PACK/'09_Reproducibility'
FINAL=EVIDENCE/'final'
LABELS=('Clean','Blur','Low light','JPEG','Occlusion')
REGS=('ordinary','subtle','strong')
ARMS=('R0','R1','R5','R6')
NAME={'R0':'Ordinary residual','R1':'Multi-severity residual','R5':'Multi-scale residual','R6':'192 px residual'}


def readcsv(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def writecsv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def cell(r,k):
    return f'{float(r[k+"_mean"]):.4f} +/- {float(r[k+"_sd"]):.4f}'


def attribution():
    notice=(PACK/'08_Datasets/LICENSE.txt').read_text(encoding='utf-8')
    parts={}
    for line in notice.splitlines():
        if ' CC-BY by ' in line:
            name,credit=line.split(' CC-BY by ',1)
            if ' - ' in credit:
                photographer,url=credit.rsplit(' - ',1)
                parts['flower_photos/'+name]={'creator':photographer,'source_url':url.strip()}
    examples=readcsv(PACK/'07_Examples/example-index.csv')
    cams=[]
    for file in sorted((PACK/'06_Figures/11_GradCAM').glob('*.json')):
        cams+=[{'asset':file.stem,'archive_member':r['archive_member']} for r in pilot.read(file)]
    used={r['archive_member'] for r in examples+cams}
    assert used <= parts.keys()
    records=[{'archive_member':key,**parts[key],'license':'CC BY 2.0',
              'license_url':'https://creativecommons.org/licenses/by/2.0/',
              'modifications':'crop and controlled corruption or Grad-CAM overlay'} for key in sorted(used)]
    writecsv(PACK/'08_Datasets/visual-attribution.csv',records)
    for row in examples:row.update(parts[row['archive_member']])
    writecsv(PACK/'07_Examples/example-index.csv',examples)
    writecsv(PACK/'08_Datasets/gradcam-attribution.csv',[
        {**r,**parts[r['archive_member']],'license':'CC BY 2.0'} for r in cams])
    return records


def verify():
    seed_plan=pilot.read(FINAL/'freeze.json')
    opening=pilot.read(FINAL/'opening-receipt.json')
    final=pilot.read(FINAL/'metrics.json')
    assert opening['freeze_sha256']==final['freeze_sha256']==pilot.digest(FINAL/'freeze.json')
    assert final['predictions_sha256']==pilot.digest(FINAL/'predictions.csv')
    assert final['logical_predictions']==36000 and final['unique_scored_cases_across_models']==31200
    assert pilot.digest(PACK/'08_Datasets/locked-final-manifest.json')==opening['manifest_sha256']
    assert pilot.digest(PACK/'08_Datasets/flower_photos.tgz')==seed_plan['source_archive_sha256']
    assert pilot.digest(PACK/'08_Datasets/development-manifest.json')==seed_plan['development_manifest_sha256']
    assert len(list(PACK.glob('06_Figures/03_Confusion/*.png')))==36
    assert len(list(PACK.glob('06_Figures/03_Confusion/*.pdf')))==36
    assert len(list(PACK.glob('06_Figures/11_GradCAM/*.png')))==4
    assert pilot.digest(ROOT/'FindKin_AI341_Final_Submission.zip')=='d618bb0af84e3b8a23a954f7c7fed8a871b06cb63723d4110cb7b3c60a92a6ab'
    assert pilot.digest(ROOT/'report/findkin-submission-audit.pdf')=='66a08134d568a9217c60e4928ce6d5013a4f4f219586b21f8be75bb53e59b08e'
    assert pilot.digest(ROOT/'outputs/lfw-tuning-v2/demo/findkin_embedding.pt')=='9e76c89342ee49553e4c52212892c9527692c46e2fb08317fbede3bc25abc036'
    with zipfile.ZipFile(ROOT/'FindKin_AI341_Final_Submission.zip') as archive:
        from hashlib import sha256
        for n in ('results/lfw/tuning-v2/fresh-final.json','results/lfw/tuning-v2/fresh-final-opened.json',
                  'results/lfw/compliance/locked-shift.json','results/lfw/compliance/locked-shift-opened.json'):
            assert pilot.digest(ROOT/n)==sha256(archive.read('FINAL_SUBMISSION/'+n)).hexdigest()
    for entry in seed_plan['fits']:
        assert pilot.digest(PACK/'04_Checkpoints'/entry['id']/'best.pt')==entry['checkpoint_sha256']
    return seed_plan,opening,final


def report(spec,opening,final):
    comparison=readcsv(MET/'three-seed-comparison.csv')
    classes=readcsv(MET/'per-class-three-seed.csv')
    checks=readcsv(MET/'R6-target-achievement.csv')
    resources=readcsv(MET/'efficiency-three-seed.csv')
    r6={r['regime']:r for r in comparison if r['arm']=='R6'}
    temps=[e['temperature'] for e in spec['fits'] if e['arm']=='R6']
    lines=['# Target-driven image-quality classification', '',
           '## Study design', '',
           'This supplementary study evaluates five controlled conditions on flower photographs. The input is a crop and the output is one of clean, blur, low light, JPEG compression or occlusion. R6 was selected on the 150 development selection groups. The freeze records three R6 checkpoints and three checkpoints for each of R0, R1 and R5. The comparator plan was carried forward without model reselection. Source assignment used 600 train, 150 selection, 150 calibration and 200 final originals. The same 200 final originals contribute 1,000 examples per regime.',
           '', 'Each checkpoint received a scalar temperature fitted on 750 ordinary variants from the 150 calibration groups. A single frozen temperature was applied to all regimes. Duplicate clean predictions across regimes are represented by one scored clean variant per model. The evaluation saved 36,000 logical rows and made 31,200 unique scored case decisions across 12 checkpoints.',
           '', '## Frozen final results', '',
           'Values are mean +/- sample SD across three fit seeds. The seeds share one final source cohort. P, R and F1 are macro averages. Class support is equal, so accuracy, balanced accuracy and macro/weighted recall coincide. The macro and weighted measures coincide for precision and F1 as well.',
           '', '| Regime | Model | Accuracy | Macro P | Macro R | Macro F1 | Macro specificity |',
           '|---|---|---:|---:|---:|---:|---:|']
    for r in comparison:
        lines.append('| '+r['regime']+' | '+r['arm']+' | '+' | '.join(cell(r,k) for k in ('accuracy','macro_precision','macro_recall','macro_f1','macro_specificity'))+' |')
    lines+=['','### Calibration','',
            '| Regime | Model | ECE raw / calibrated | Brier raw / calibrated | NLL raw / calibrated |',
            '|---|---|---|---|---|']
    for r in comparison:
        lines.append('| '+r['regime']+' | '+r['arm']+' | '+' | '.join(cell(r,'raw_'+k)+' / '+cell(r,'calibrated_'+k) for k in ('ece','brier','nll'))+' |')
    subtle={r['class']:r for r in classes if r['arm']=='R6' and r['regime']=='subtle'}
    lines+=['',f'R6 temperatures in seed order 42, 123, and 2026 were {", ".join(f"{t:.5f}" for t in temps)}. '
            'Scaling preserves the winning class. ECE uses ten equal-width top-label confidence bins. Brier is the mean sum of squared error over five classes. '
            'R6 calibrated NLL decreased in all three regimes, while strong Brier increased slightly.',
            '', '## Targets', '',
            '| Target | Scope | Measured | Criterion | Result |','|---|---|---:|---:|---|']
    for r in checks:
        lines.append(f'| {r["target"]} | {r["scope"]} | {float(r["measured"]):.5g} | {r["criterion"]} {r["limit"]} | {r["status"]} |')
    lines+=['', 'The R6 latency criterion uses each seed and is scoped to the frozen native development benchmark. This begins with encoded JPEG bytes in memory and includes decode, orientation, cropping, resize, normalization and class decision. Disk I/O is excluded. The largest P95 among the three R6 seeds is 6.60 ms. Checkpoints have 40,349 parameters and weigh 177,729 bytes each.',
            '', '## Error patterns and interpretation', '',
            f'Subtle R6 class recall was {float(subtle["JPEG"]["recall_mean"]):.1%} for JPEG, {float(subtle["Blur"]["recall_mean"]):.1%} for blur, '
            f'and {float(subtle["Low light"]["recall_mean"]):.1%} for low light. Clean controls had {float(subtle["Clean"]["recall_mean"]):.1%} recall. '
            'Retaining a 192-pixel input preserves more local structure than resampling the same corruption canvas to 128 pixels. '
            'The matched R6?R1 comparison evaluates the full resolution effect. It does not isolate the role of the JPEG grid or identify a biological or operational mechanism.',
            '', 'The failure galleries show the imposed transformation, model prediction, and recorded calibrated confidence. High-confidence errors remain important even when the average ECE is small. Grad-CAM overlays use development selection images. Those overlays show spatial support for a predicted logit and do not establish a causal explanation. Earlier and new Flowers cohorts used different source groups and severity settings. The historical figure is context rather than a paired test.',
            '', '## Evidence', '',
            '- [Complete per-run metrics](../03_Metrics/per-run-metrics.csv), [three-seed summaries](../03_Metrics/three-seed-comparison.csv), and [per-class metrics](../03_Metrics/per-class-three-seed.csv)',
            '- [Target dashboard](../06_Figures/10_Target_Dashboard/R6-targets.pdf), [accuracy-efficiency comparison](../06_Figures/07_Efficiency/pareto.pdf), and [held-out robustness](../06_Figures/05_Robustness_and_Ablation/three-seed-and-paired.pdf)',
            '- [Example and failure galleries](../07_Examples/FAILURE_CASES.md) and [creator attributions](../08_Datasets/visual-attribution.csv)',
            '- [Freeze](../09_Reproducibility/final/freeze.json) and [opening receipt](../09_Reproducibility/final/opening-receipt.json)',
            '- [Executed notebook](../02_Notebooks/Target_Driven_Final_Analysis.ipynb)', '',
            'The locked outcomes apply to isolated synthetic corruptions in this Flowers cohort and one group split. Natural and combined degradations, person photographs, and downstream face retrieval were outside this evaluation.']
    (REPORT/'FINAL_RESEARCH_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def notebook():
    nb=nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell('# Target-driven DNN research\n\nAnalysis of the one-time Flowers evaluation. This notebook reads the copied evidence only.'),
        nbformat.v4.new_code_cell("""from pathlib import Path
import json
import hashlib
import pandas as pd
from IPython.display import display, Image
p = Path.cwd()
root = p if (p/'03_Metrics').is_dir() else p.parent
freeze = root/'09_Reproducibility/final/freeze.json'
receipt = json.loads((freeze.parent/'opening-receipt.json').read_text())
assert hashlib.sha256(freeze.read_bytes()).hexdigest() == receipt['freeze_sha256']
metrics = root/'03_Metrics'
print(receipt)
comparisons = pd.read_csv(metrics/'three-seed-comparison.csv')
for regime in ('ordinary', 'subtle', 'strong'):
    print(regime.title())
    display(comparisons[comparisons.regime == regime])"""),
        nbformat.v4.new_code_cell("""display(pd.read_csv(metrics/'R6-target-achievement.csv'))
display(Image(filename=str(root/'06_Figures/10_Target_Dashboard/R6-targets.png')))"""),
        nbformat.v4.new_code_cell("""r6 = pd.read_csv(metrics/'per-class-three-seed.csv')
display(r6[r6.arm == 'R6'])
display(Image(filename=str(root/'06_Figures/03_Confusion/R6-seed42-subtle.png')))
display(Image(filename=str(root/'06_Figures/04_Reliability/R6-seed42.png')))"""),
        nbformat.v4.new_code_cell("""display(pd.read_csv(metrics/'efficiency-three-seed.csv'))
display(Image(filename=str(root/'06_Figures/05_Robustness_and_Ablation/three-seed-and-paired.png')))
display(Image(filename=str(root/'06_Figures/07_Efficiency/pareto.png')))"""),
        nbformat.v4.new_code_cell("""columns = ['arm','regime','status','actual','prediction','calibrated_score','creator']
display(pd.read_csv(root/'07_Examples/example-index.csv')[columns])
display(Image(filename=str(root/'07_Examples/R6-correct-and-incorrect.png')))
display(Image(filename=str(root/'06_Figures/11_GradCAM/R6-seed42.png')))"""),
    ])
    NotebookClient(nb,kernel_name='python3',timeout=120,resources={'metadata':{'path':str(PACK/'02_Notebooks')}}).execute()
    nbformat.write(nb,PACK/'02_Notebooks/Target_Driven_Final_Analysis.ipynb')


def readme():
    (PACK/'README.md').write_text('''# Target-driven DNN research

Open the [final report](01_Reports/FINAL_RESEARCH_REPORT.pdf), [full results](01_Reports/FINAL_RESEARCH_REPORT.md) or [executed notebook](02_Notebooks/Target_Driven_Final_Analysis.ipynb). This study covers controlled image-quality classification on Flowers. The 200-original final partition was scored once after checkpoint and temperature freeze.

| Folder | Contents |
|---|---|
| 01 Reports | IEEE-style PDF and source, Markdown final report, development report, and pilot evidence. |
| 02 Notebooks | Executed, relocatable analysis notebook. Run from this folder or the package root. |
| 03 Metrics | Per-run and three-seed aggregate metrics, per-class precision/recall/F1/specificity, raw and calibrated metrics, latency, targets, Pareto table and development evidence. |
| 04 Checkpoints | Selected weights and resumable state for each of the 12 scored configurations and seeds. The freeze binds the selected weights. |
| 05 Training and Configurations | Run configs, complete histories with per-class metrics, selected epoch records and native latency. |
| 06 Figures | Architecture diagrams, six training and selection curves per arm, all 36 final confusion panels, per-seed reliability, per-class charts, matched comparisons, robustness, size/latency, Pareto, dataset distribution, historical context, target dashboard and development Grad-CAM. Vector PDFs accompany statistical plots and diagrams. Pixel-based image figures have high-resolution PNGs. |
| 07 Examples | Paired clean crops and altered examples, correct/error galleries, scored failure index, confidences and source metadata. |
| 08 Datasets | Byte-identical authorized Flowers archive with original images, complete original CC BY 2.0 photographer credits, image-specific credits, development and locked-final split manifests. |
| 09 Reproducibility | Checkpoint/calibration freeze, single opening receipt, full saved logits and probabilities, metrics, source snapshots, development protocol, group audit and file inventory. |

## Image generation and attribution

The original Flower photographs are preserved inside the compressed archive. Each image shown in the research figures maps back to an archive path and the creator credits in [visual-attribution.csv](08_Datasets/visual-attribution.csv) and [gradcam-attribution.csv](08_Datasets/gradcam-attribution.csv). The displayed originals are canonical crops. The other panels apply the identified corruption or attribution overlay. Individual authorized representative PNG crops are packaged. Full generated calibration and final tensors remain in the original run cache. The package documents the exact deterministic recipes and stores the predictions, so regenerating the analysis does not require generating all images or running inference. The bundled archive and manifest retain the necessary source data for a separately authorized source reconstruction.

The original scripts under 09_Reproducibility/source retain their repository-relative layout. They document the actual generator, training and evaluation path. The packaged notebook and CSVs are independent of that original training checkout. The evaluation receipt records the single completed opening. Keep it with the saved evidence.

The efficiency criterion uses timed native development inputs and excludes file I/O. Final classification and calibration metrics use the locked cohort. The outputs should be interpreted within the Flower domain and controlled degradation protocols.
''',encoding='utf-8')


def main():
    spec,opening,final=verify()
    attribution()
    report(spec,opening,final)
    notebook()
    readme()
    destination=EVIDENCE/'source/experiments/target-driven-improvement'
    copy2(Path(__file__),destination/Path(__file__).name)
    copy_map=pilot.read(EVIDENCE/'verified-copy-map.json')
    copy_map[(destination/Path(__file__).name).relative_to(PACK).as_posix()]=Path(__file__).relative_to(ROOT).as_posix()
    pilot.save(EVIDENCE/'verified-copy-map.json',copy_map)
    print('Final report, image credits, package guide and executed notebook saved.',flush=True)


if __name__=='__main__':
    main()
