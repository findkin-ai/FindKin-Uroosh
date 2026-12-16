import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { ArrowRight, ChartNoAxesCombined, ImagePlus, Printer, X } from 'lucide-react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts'
import { api, message, percent } from './api'
import { ErrorBox, Heading, Note, Panel, Pending, useResource } from './components'

type Assessment = { condition: string; confidence: number; advice: string; probabilities: { condition: string; value: number }[]; latency_ms: number; seed: number }
type ConditionModel = { seed: number; checkpoint: string; size: number; temperature: number; parameters: number }
const formatNotice = 'Evaluated on Flowers images. Its performance on human photographs has not been independently validated.'

export function QualityAssessment() {
  const model = useResource<ConditionModel>('/quality/model')
  const input = useRef<HTMLInputElement>(null)
  const active = useRef<AbortController | null>(null)
  const [file, setFile] = useState<File>()
  const [url, setUrl] = useState('')
  const [result, setResult] = useState<Assessment>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [dragging, setDragging] = useState(false)
  useEffect(() => {
    if (!file) { setUrl(''); return }
    const next = URL.createObjectURL(file)
    setUrl(next)
    return () => URL.revokeObjectURL(next)
  }, [file])
  useEffect(() => () => active.current?.abort(), [])
  function choose(next?: File) {
    active.current?.abort()
    setBusy(false); setFile(undefined); setResult(undefined); setError('')
    if (input.current) input.current.value = ''
    if (!next) return
    if (!/\.(jpe?g|png)$/i.test(next.name) || (next.type && !['image/jpeg','image/png'].includes(next.type))) {
      setError('Choose a JPEG or PNG image.'); return
    }
    if (!next.size || next.size > 8 * 1024 * 1024) {
      setError('Choose a nonempty image no larger than 8 MiB.'); return
    }
    setFile(next)
  }
  async function assess(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file) return
    active.current?.abort()
    const request = new AbortController()
    active.current = request
    setError(''); setResult(undefined); setBusy(true)
    try {
      const assessment = await api<Assessment>('/quality/assessment', {
        method: 'POST', body: file, signal: request.signal,
      })
      if (!request.signal.aborted) setResult(assessment)
    } catch (failure) {
      if (!request.signal.aborted) setError(message(failure))
    } finally {
      if (active.current === request && !request.signal.aborted) setBusy(false)
    }
  }
  return <>
    <Heading title="Image quality assessment" description="Check a photo for blur, low light, JPEG compression or occlusion." />
    <Note title="Experimental image-quality model">{formatNotice} Photos are processed in memory. Case submissions and case-linking decisions are unaffected.</Note>
    <div className="split quality-assessment">
      <Panel title="Image to assess" note="Choose a JPEG or PNG up to 8 MiB. The model evaluates a centered crop.">
        <form className="assessment-form query-form" onSubmit={assess} aria-busy={busy}>
          <div className={'drop-zone ' + (dragging ? 'dragging' : '')}
            onDragOver={e => { e.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={e => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files[0]) }}>
            <input ref={input} type="file" accept="image/jpeg,image/png" className="sr-only" tabIndex={-1}
              aria-label="Image for quality assessment" onChange={e => choose(e.currentTarget.files?.[0])} />
            {url ? <img className="assessment-preview" src={url} alt="Selected image preview" onError={() => setError('This image could not be previewed. Choose another file.')} /> :
              <button type="button" className="button secondary" onClick={() => input.current?.click()}><ImagePlus size={17} /> Choose image</button>}
            <p className="micro">{file?.name ?? 'You can also drag an image here.'}</p>
          </div>
          <div className="actions">
            <button type="submit" className="button primary" disabled={!file || !!error || busy || !!model.error}>
              <ChartNoAxesCombined size={17} />{busy ? 'Assessing…' : 'Assess image'}</button>
            {file && <button type="button" className="button secondary" onClick={() => choose()}><X size={16} /> Remove image</button>}
          </div>
          {model.error && <ErrorBox text={model.error} retry={model.retry} />}
          {error && <ErrorBox text={error} retry={file && !error.includes('previewed') ? () => setError('') : undefined} />}
        </form>
      </Panel>
      <Panel title="Assessment">
        {busy ? <Pending>Assessing image quality…</Pending> : result ? <div className="assessment-result" role="status">
          <div className="assessment-verdict"><strong>{result.condition}</strong><span>{percent(result.confidence)} calibrated confidence</span></div>
          <p>{result.advice}</p>
          <ul className="condition-scores">{result.probabilities.map(x => <li key={x.condition}>
            <span>{x.condition}</span><meter aria-label={x.condition + ' probability'} min={0} max={1} value={x.value} /><strong>{percent(x.value)}</strong>
          </li>)}</ul>
          <p className="micro">Decode to prediction {result.latency_ms.toFixed(1)} ms · R6 seed {result.seed}</p>
        </div> : <div className="empty"><ImagePlus size={24} aria-hidden="true" /><strong>Ready to assess an image</strong><p>Choose a photo and select Assess image to see the five condition scores.</p></div>}
      </Panel>
    </div>
    <details className="panel result-details">
      <summary>Model and calibration</summary>
      <p>R6 residual CNN · 192 × 192 centered RGB crop · local CPU. Temperature scaling was fitted on the dedicated Flowers calibration split.</p>
      {model.value && <><p>{model.value.parameters.toLocaleString()} parameters · Seed {model.value.seed} · Temperature {model.value.temperature.toFixed(5)}</p><code className="digest">{model.value.checkpoint}</code></>}
      <a className="text-link" href="#quality-research">View the study <ArrowRight size={15} /></a>
    </details>
  </>
}

type ScoreKey = 'accuracy' | 'macro_precision' | 'macro_recall' | 'macro_f1'
type CurveKey = ScoreKey | 'loss_ce'
type Bucket = { count: number; confidence: number | null; accuracy: number | null }
type Calibration = { ece: number; brier: number; nll: number; bins: Bucket[] }
type ClassScores = { precision: number; recall: number; f1: number; specificity: number; support: number }
type Results = Record<ScoreKey, number> & {
  confusion_matrix: number[][]; per_class: Record<string, ClassScores>; raw: Calibration; calibrated: Calibration
}
type History = { epoch: number; lr: number; train: Record<CurveKey, number>; selection: Record<string, Record<CurveKey, number>> }
type Summary = { arm: string; regime: string } & Record<`${ScoreKey}_${'mean' | 'sd'}`, number>
type Efficiency = { arm: string; seed: number; parameters: number; checkpoint_bytes: number; cpu_p50_ms: number; cpu_p95_ms: number }
type Pareto = { arm: string; worst_shift_macro_f1: number; native_p95_ms: number; checkpoint_bytes: number; dominated_by: string }
type Effect = { arm: string; parent: string; regime: string; delta_mean: number; delta_seed_sd: number }
type Target = { target: string; scope: string; criterion: string; limit: number; measured: number; status: string }
type Study = {
  models: Record<string, string>; seeds: number[]; regimes: string[]; labels: string[]; originals: number; fit_calibration_originals: number;
  runs: Record<string, { metrics: Record<string, Results>; history: History[] }>
  summary: Summary[]; efficiency: Efficiency[]; pareto: Pareto[]; ablations: Effect[]; targets: Target[]
}
const metricNames = { accuracy: 'Accuracy', macro_precision: 'Macro precision', macro_recall: 'Macro recall', macro_f1: 'Macro F1', loss_ce: 'Cross-entropy loss' }
const tabs = ['Comparison', 'Training', 'Errors', 'Calibration', 'Efficiency'] as const
const fixed = (value: number) => value.toFixed(3)
const title = (value: string) => value.charAt(0).toUpperCase() + value.slice(1)
const tableMetricKeys: ScoreKey[] = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']
const axis = 'var(--chart-axis)'
const grid = 'var(--chart-grid)'
const accent = 'var(--accent)'
const alternate = 'var(--chart-secondary)'

function SelectField({ label, value, options, change }: {
  label: string; value: string; options: [string,string][]; change: (value: string) => void
}) {
  return <label className="field">{label}<select value={value} onChange={e => change(e.target.value)}>
    {options.map(([id,text]) => <option key={id} value={id}>{text}</option>)}
  </select></label>
}

function Table({ headings, children, caption }: { headings: string[]; children: ReactNode; caption?: string }) {
  return <div className="table-wrap" tabIndex={0} role="region" aria-label={caption ?? headings[0]}>
    <table className="research-table">{caption && <caption className="sr-only">{caption}</caption>}
      <thead><tr>{headings.map(h => <th scope="col" key={h}>{h}</th>)}</tr></thead><tbody>{children}</tbody></table>
  </div>
}

function Series({ data, x, names, bounded = true }: {
  data: Record<string, string | number | null>[]; x: string; names: [string,string][]; bounded?: boolean
}) {
  return <div className="study-chart" role="img" aria-label={names.map(([,name]) => name).join(' and ') + ' by ' + x}>
    <ResponsiveContainer width="100%" height="100%"><LineChart data={data} margin={{ top: 10, right: 12, left: 0, bottom: 8 }}>
      <CartesianGrid stroke={grid} vertical={false} /><XAxis dataKey={x} tick={{ fill: axis, fontSize: 11 }} />
      <YAxis width={40} tick={{ fill: axis, fontSize: 11 }} domain={bounded ? [0,1] : ['auto','auto']} />
      <Tooltip formatter={(v: number) => fixed(v)} /><Legend />
      {names.map(([key,name],i) => <Line key={key} name={name} dataKey={key} stroke={i ? alternate : accent}
        strokeDasharray={i ? '5 3' : undefined} strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} />)}
    </LineChart></ResponsiveContainer>
  </div>
}

export function QualityResearch() {
  const data = useResource<Study>('/quality/study')
  const [arm,setArm] = useState('R6')
  const [seed,setSeed] = useState('42')
  const [severity,setSeverity] = useState('ordinary')
  const [metric,setMetric] = useState<CurveKey>('macro_f1')
  const [tab,setTab] = useState<typeof tabs[number]>('Comparison')
  if (data.error) return <><Heading title="Image-quality research" description="Classification results from the supplementary Flowers study." /><ErrorBox text={data.error} retry={data.retry} /></>
  if (!data.value) return <><Heading title="Image-quality research" description="Classification results from the supplementary Flowers study." /><Pending>Loading saved study results…</Pending></>
  const study = data.value
  const run = study.runs[arm + '-seed' + seed]
  const results = run.metrics[severity]
  const comparison = study.summary.filter(row => row.regime === severity)
  const modelSeverity = study.summary.filter(row => row.arm === arm)
  const history = run.history.map(row => ({ epoch: row.epoch, train: row.train[metric], selection: row.selection[severity][metric] }))
  const reliability = (mode: 'raw' | 'calibrated') => ({
    name: mode === 'raw' ? 'Raw' : 'Calibrated',
    data: results[mode].bins.flatMap(row => row.confidence === null || row.accuracy === null ? [] :
      [{ confidence: row.confidence, accuracy: row.accuracy, count: row.count }])
  })
  return <>
    <Heading title="Image-quality research" description="Saved results from the locked Flowers evaluation." />
    <div className="research-toolbar">
      <div className="tabs" aria-label="Image-quality research views">{tabs.map(t =>
        <button type="button" key={t} aria-pressed={tab === t} onClick={() => setTab(t)}>{t}</button>)}</div>
      <button type="button" className="button secondary print-action" onClick={() => window.print()}><Printer size={16} /> Print view</button>
    </div>
    <div className="research-controls" aria-label="Research filters">
      <SelectField label="Model" value={arm} change={setArm} options={Object.entries(study.models).map(([id,name]) => [id,id + ' · ' + name])} />
      <SelectField label="Seed" value={seed} change={setSeed} options={study.seeds.map(s => [String(s),String(s)])} />
      <SelectField label="Corruption" value={severity} change={setSeverity} options={study.regimes.map(r => [r,title(r)])} />
      <SelectField label="Metric" value={metric} change={v => setMetric(v as CurveKey)} options={Object.entries(metricNames).map(([id,name]) => [id,name])} />
    </div>
    <p className="micro research-scope">{study.originals} Flowers originals per panel · Mean and sample SD across three training seeds · Facial retrieval has a <a href="#analytics">separate study</a>.</p>
    {tab === 'Comparison' && <>
      <Panel title={title(severity) + ' corruption'} note="Mean ± sample standard deviation across three seeds. The final cohort was evaluated once after model selection.">
        <Table headings={['Model', 'Accuracy', 'Macro precision', 'Macro recall', 'Macro F1']} caption="Architecture comparison">
          {comparison.map(row => <tr key={row.arm}><th scope="row">{row.arm} · {study.models[row.arm]}</th>
            {tableMetricKeys.map(k => <td key={k}>{percent(row[`${k}_mean`])} ± {percent(row[`${k}_sd`])}</td>)}</tr>)}
        </Table>
      </Panel>
      <Panel title="Performance by severity" note={study.models[arm] + ' · three-seed means'}>
        <Series x="regime" data={modelSeverity.map(r => ({ regime: title(r.regime), f1: r.macro_f1_mean, recall: r.macro_recall_mean }))}
          names={[['f1','Macro F1'],['recall','Macro recall']]} />
      </Panel>
      <Panel title="Matched development ablations" note="Mean macro F1 difference and sample SD against each matched parent.">
        <Table headings={['Model', 'Parent', 'Corruption', 'Mean change', 'Seed SD']} caption="Development ablations">
          {study.ablations.filter(r => r.regime === severity).map(r => <tr key={r.arm + r.parent}>
            <th scope="row">{r.arm}</th><td>{r.parent}</td><td>{title(r.regime)}</td>
            <td>{r.delta_mean >= 0 ? '+' : ''}{percent(r.delta_mean)}</td><td>{percent(r.delta_seed_sd)}</td></tr>)}
        </Table>
      </Panel>
    </>}
    {tab === 'Training' && <Panel title={metricNames[metric]} note="Training used the ordinary panel. Validation uses the selected corruption condition.">
      <Series x="epoch" data={history} names={[['train','Training · ordinary'],['selection','Validation · ' + severity]]} bounded={metric !== 'loss_ce'} />
      <details className="result-details"><summary>Show epoch values and learning rate</summary>
        <Table headings={['Epoch','Training','Validation','Learning rate']} caption="Epoch values">
          {history.map((r,i) => <tr key={r.epoch}><th scope="row">{r.epoch}</th><td>{fixed(r.train)}</td>
            <td>{fixed(r.selection)}</td><td>{run.history[i].lr.toPrecision(3)}</td></tr>)}
        </Table><p className="micro">Rates are constant for these full-training runs.</p>
      </details>
    </Panel>}
    {tab === 'Errors' && <>
      <Panel title="Confusion matrix" note={'Actual condition by row; predicted condition by column · seed ' + seed}>
        <Table headings={['Actual / predicted', ...study.labels]} caption="Confusion matrix counts">
          {results.confusion_matrix.map((row,i) => <tr key={study.labels[i]}><th scope="row">{study.labels[i]}</th>
            {row.map((value,j) => <td key={study.labels[j]} className={i === j ? 'matrix-diagonal' : undefined}>{value}</td>)}</tr>)}
        </Table>
      </Panel>
      <Panel title="Per-class performance">
        <Table headings={['Condition','Precision','Recall','F1','Specificity','Support']} caption="Per-class scores">
          {Object.values(results.per_class).map((r,i) => <tr key={study.labels[i]}><th scope="row">{study.labels[i]}</th>
            <td>{percent(r.precision)}</td><td>{percent(r.recall)}</td><td>{percent(r.f1)}</td><td>{percent(r.specificity)}</td><td>{r.support}</td></tr>)}
        </Table>
      </Panel>
      <Panel title="Grad-CAM examples" note="Seed 42 development images. The overlays show where the score draws support.">
        <img className="quality-figure" loading="lazy" src={'/api/quality/gradcam/' + arm} alt={'Grad-CAM examples for ' + study.models[arm] + ' on Flowers development images'} />
      </Panel>
    </>}
    {tab === 'Calibration' && <>
      <Panel title="Reliability" note={'Temperature scaling used ' + study.fit_calibration_originals + ' separate calibration originals. Marker position shows mean confidence versus observed accuracy.'}>
        <div className="study-chart" role="img" aria-label="Raw and calibrated reliability diagram">
          <ResponsiveContainer width="100%" height="100%"><ScatterChart margin={{ top: 10, right: 12, left: 0, bottom: 12 }}>
            <CartesianGrid stroke={grid} /><XAxis type="number" dataKey="confidence" name="Mean confidence" domain={[0,1]} tick={{ fill: axis, fontSize: 11 }} />
            <YAxis type="number" dataKey="accuracy" name="Observed accuracy" domain={[0,1]} width={40} tick={{ fill: axis, fontSize: 11 }} />
            <Tooltip /><Legend /><Scatter name="Ideal" data={[{confidence:0,accuracy:0},{confidence:1,accuracy:1}]} fill={axis} line shape={() => <g />} />
            {(['raw','calibrated'] as const).map((mode,i) => <Scatter key={mode} {...reliability(mode)} fill={i ? accent : alternate} isAnimationActive={false} />)}
          </ScatterChart></ResponsiveContainer>
        </div>
        <Table headings={['Scores','ECE','Brier','NLL']} caption="Calibration scores">
          {(['raw','calibrated'] as const).map(mode => <tr key={mode}><th scope="row">{title(mode)}</th>
            <td>{fixed(results[mode].ece)}</td><td>{fixed(results[mode].brier)}</td><td>{fixed(results[mode].nll)}</td></tr>)}
        </Table>
      </Panel>
    </>}
    {tab === 'Efficiency' && <>
      <Panel title="Model cost" note="Native development JPEGs, decoded in memory through preprocessing and classification. Disk I/O is outside the benchmark.">
        <Table headings={['Seed','Parameters','Checkpoint','CPU median','CPU P95']} caption="Model cost by seed">
          {study.efficiency.filter(r => r.arm === arm).map(r => <tr key={r.seed}><th scope="row">{r.seed}</th><td>{r.parameters.toLocaleString()}</td>
            <td>{(r.checkpoint_bytes / 1024).toFixed(1)} KiB</td><td>{r.cpu_p50_ms.toFixed(2)} ms</td><td>{r.cpu_p95_ms.toFixed(2)} ms</td></tr>)}
        </Table>
      </Panel>
      <Panel title="Accuracy and efficiency" note="The frontier compares lower shifted F1, CPU P95 and checkpoint size.">
        <div className="study-chart" role="img" aria-label="Shifted F1 versus CPU latency">
          <ResponsiveContainer width="100%" height="100%"><ScatterChart margin={{ top: 10, right: 12, left: 0, bottom: 8 }}>
            <CartesianGrid stroke={grid} /><XAxis type="number" dataKey="native_p95_ms" name="CPU P95 (ms)" tick={{ fill: axis, fontSize: 11 }} />
            <YAxis type="number" dataKey="worst_shift_macro_f1" name="Lower shifted F1" domain={[0,1]} width={40} tick={{ fill: axis, fontSize: 11 }} />
            <Tooltip /><Legend />{study.pareto.map(row => <Scatter key={row.arm} name={row.arm} data={[row]} fill={row.arm === arm ? accent : alternate} isAnimationActive={false} />)}
          </ScatterChart></ResponsiveContainer>
        </div>
        <Table headings={['Model','Lower shifted F1','CPU P95','Dominated by']} caption="Pareto results">
          {study.pareto.map(row => <tr key={row.arm}><th scope="row">{row.arm}</th><td>{percent(row.worst_shift_macro_f1)}</td>
            <td>{row.native_p95_ms.toFixed(2)} ms</td><td>{row.dominated_by || '—'}</td></tr>)}
        </Table>
      </Panel>
      <Panel title="Frozen R6 target checks" note="Targets apply to this Flowers evaluation. CPU latency uses the maximum development P95 across seeds.">
        <Table headings={['Target','Scope','Measured','Limit','Status']} caption="Target achievement for R6">
          {study.targets.map(row => <tr key={row.target + row.scope}><th scope="row">{row.target}</th><td>{row.scope}</td>
            <td>{row.target === 'Parameters' ? row.measured.toLocaleString() : fixed(row.measured)}</td><td>{row.criterion} {row.limit}</td><td data-achieved={row.status === 'Achieved'}>{row.status}</td></tr>)}
        </Table>
      </Panel>
    </>}
  </>
}
