import { useState, type ReactNode } from 'react'
import { QualityStudy } from './quality'
import { BarChart3, CircleCheck, Gauge, ShieldAlert } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from 'recharts'
import { count, percent, type Evidence } from './api'
import { ErrorBox, Heading, Metric, Note, Panel, Pending, useResource } from './components'

const teal = '#007f75'
const blue = '#485c9b'
const amber = '#aa560f'
const grid = 'var(--chart-grid)'
const axis = { fontSize: 11, fill: 'var(--chart-axis)' }
const pctAxis = (n: number) => Math.round(n * 100) + '%'
const names: Record<string, string> = {
  baseline: 'Baseline', input48: '48 px input', embedding64: '64-D embedding', horizontal_flip: 'Horizontal flip',
  label_smoothing: 'Label smoothing', trained_cnn: 'Trained CNN', untrained_cnn: 'Untrained CNN',
  corner_rgb: 'Corner RGB', baseline_ce: 'Baseline CE', tuned_triplet: 'Tuned triplet', untrained: 'Untrained',
  clean: 'Clean', low_light: 'Low light', blur: 'Blur', jpeg35: 'JPEG 35', center_mask: 'Center mask', edge_mask: 'Edge mask',
  spatial_triplet: 'Spatial triplet', spatial_ce: 'Spatial CE', spatial_supcon: 'Spatial SupCon',
}
const name = (key: string) => names[key] ?? key.replaceAll('_', ' ')

type Series = { key: string; label: string; color: string }
type ChartRow = Record<string, string | number>
const rankSeries: Series = { key: 'rank1_accuracy', label: 'Rank-1', color: teal }
const rank5Series: Series = { key: 'recall_at_5', label: 'Rank-5', color: blue }

function ChartFrame({ title, data, columns, children }: {
  title: string; data: ChartRow[]; columns: { key: string; label: string; format?: (v: number) => string }[]; children: ReactNode
}) {
  return <>
    <div className="chart" aria-hidden="true">{children}</div>
    <details className="chart-data"><summary>View {title} data</summary><div className="table-wrap"><table><thead><tr>
      {columns.map(column => <th key={column.key}>{column.label}</th>)}</tr></thead><tbody>
      {data.map((row, i) => <tr key={i}>{columns.map(column => <td key={column.key}>
        {typeof row[column.key] === 'number' && column.format ? column.format(row[column.key] as number) : row[column.key]}</td>)}</tr>)}
      </tbody></table></div></details>
  </>
}

function Bars({ title, rows, series, category = 'label', format = percent }: {
  title: string; rows: ChartRow[]; series: Series[]; category?: string; format?: (n: number) => string
}) {
  return <ChartFrame title={title} data={rows} columns={[{ key: category, label: 'Condition' }, ...series.map(s => ({ ...s, format }))]}>
    <ResponsiveContainer width="100%" height="100%"><BarChart data={rows} margin={{ top: 12, right: 10, bottom: 10, left: -12 }}>
      <CartesianGrid stroke={grid} vertical={false} strokeDasharray="3 3" />
      <XAxis dataKey={category} tick={axis} height={58} interval={0} angle={rows.length > 4 ? -14 : 0} textAnchor={rows.length > 4 ? 'end' : 'middle'} />
      <YAxis tick={axis} tickFormatter={format === percent ? pctAxis : format} />
      <Tooltip formatter={v => format(Number(v))} />
      {series.length > 1 && <Legend />}
      {series.map(s => <Bar key={s.key} dataKey={s.key} name={s.label} fill={s.color} radius={[5, 5, 0, 0]} maxBarSize={48} isAnimationActive={false} />)}
    </BarChart></ResponsiveContainer>
  </ChartFrame>
}

function Trend({ history, score }: { history: Evidence['history']; score: boolean }) {
  const series = score ? [{ key: 'val_rank1', label: 'Validation Rank-1', color: teal }, { key: 'val_map', label: 'Validation mAP', color: blue }]
    : [{ key: 'train_loss', label: 'Training objective', color: teal }, { key: 'val_retrieval_nll_scale16', label: 'Validation retrieval NLL', color: blue }]
  const format = score ? percent : (n: number) => n.toFixed(2)
  return <ChartFrame title={score ? 'retrieval curve' : 'loss curve'} data={history} columns={[{ key: 'epoch', label: 'Epoch' }, ...series.map(s => ({ ...s, format }))]}>
    <ResponsiveContainer width="100%" height="100%"><LineChart data={history} margin={{ top: 12, right: 12, left: -10, bottom: 4 }}>
      <CartesianGrid stroke={grid} strokeDasharray="3 3" />
      <XAxis dataKey="epoch" tick={axis} label={{ value: 'Epoch', position: 'insideBottom', offset: -1 }} height={34} />
      <YAxis tick={axis} tickFormatter={score ? pctAxis : undefined} />
      <Tooltip formatter={v => format(Number(v))} labelFormatter={epoch => 'Epoch ' + epoch} /><Legend />
      {series.map(s => <Line key={s.key} dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={2.5} dot={false} isAnimationActive={false} />)}
    </LineChart></ResponsiveContainer>
  </ChartFrame>
}

function Reliability({ methods }: { methods: Evidence['reliability'] }) {
  const rows = Object.entries(methods).flatMap(([model, value]) => value.bins.map(bin => ({ model: model === 'constant' ? 'Constant' : 'Logistic cosine', ...bin })))
  return <ChartFrame title="reliability" data={rows} columns={[
    { key: 'model', label: 'Method' }, { key: 'mean_confidence', label: 'Mean probability', format: percent },
    { key: 'accuracy', label: 'Observed correctness', format: percent }, { key: 'count', label: 'Queries' }
  ]}>
    <ResponsiveContainer width="100%" height="100%"><ScatterChart margin={{ top: 14, right: 16, left: 0, bottom: 12 }}>
      <CartesianGrid stroke={grid} /><XAxis type="number" dataKey="mean_confidence" name="Mean probability" tickFormatter={pctAxis} domain={[0, 1]} tick={axis} />
      <YAxis type="number" dataKey="accuracy" name="Observed correctness" tickFormatter={pctAxis} domain={[0, 1]} tick={axis} />
      <ZAxis type="number" dataKey="count" name="Queries" range={[35, 250]} />
      <ReferenceLine stroke="#7c8ba2" strokeDasharray="4 4" segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} />
      <Tooltip formatter={(v, label) => label === 'Queries' ? String(v) : percent(Number(v))} /><Legend />
      <Scatter data={rows.filter(row => row.model === 'Logistic cosine')} name="Logistic cosine" fill={teal} isAnimationActive={false} />
      <Scatter data={rows.filter(row => row.model === 'Constant')} name="Constant" fill={blue} isAnimationActive={false} />
    </ScatterChart></ResponsiveContainer>
  </ChartFrame>
}

function Efficiency({ rows }: { rows: Evidence['efficiency'] }) {
  return <>
    <div className="chart" aria-hidden="true"><ResponsiveContainer width="100%" height="100%"><ScatterChart margin={{ top: 14, right: 20, left: 0, bottom: 10 }}>
      <CartesianGrid stroke={grid} /><XAxis type="number" dataKey="latency_ms" name="CPU latency (ms)" tick={axis} domain={[0, 1.6]} />
      <YAxis type="number" dataKey="rank1_accuracy" name="Validation Rank-1" tick={axis} tickFormatter={pctAxis} domain={[0, .5]} />
      <ZAxis type="number" dataKey="model_bytes" name="Bytes" range={[65, 260]} />
      <Tooltip formatter={(v, label) => label === 'Validation Rank-1' ? percent(Number(v)) : Number(v).toLocaleString('en-US', { maximumFractionDigits: 3 })} />
      <Legend />{rows.map((row, i) => <Scatter key={row.model} name={row.model} data={[row]} fill={[teal, blue, amber, '#873c8c'][i]} isAnimationActive={false} />)}
    </ScatterChart></ResponsiveContainer></div>
    <div className="table-wrap"><table><thead><tr><th>Model</th><th>Latency</th><th>Bytes</th><th>Rank-1</th><th>Unknown FAR</th><th>Size / latency Pareto</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.model}><td>{row.model}</td><td>{row.latency_ms.toFixed(3)} ms</td><td>{count(row.model_bytes)}</td>
        <td>{percent(row.rank1_accuracy)}</td><td>{percent(row.unknown_far)}</td>
        <td>{row.dominated_by_model_bytes_latency_ms.length ? 'Dominated by ' + row.dominated_by_model_bytes_latency_ms.join(', ') : 'Frontier'}</td></tr>)}</tbody></table></div>
  </>
}

const tabNames = ['Retrieval', 'Training and ablations', 'Calibration', 'Robustness and efficiency', 'Photo quality study'] as const
export function Analytics() {
  const { value: evidence, error, retry } = useResource<Evidence>('/evidence')
  const [tab, setTab] = useState<typeof tabNames[number]>('Retrieval')
  return <>
    <Heading title="Research Results" description="Explore measured LFW results by cohort, operating point and experimental condition." />
    <div className="tabs" aria-label="Analytics views">{tabNames.map(label => <button key={label} aria-pressed={tab === label} onClick={() => setTab(label)}>{label}</button>)}</div>
    {tab === 'Photo quality study' ? <QualityStudy /> : error ? <ErrorBox text={error} retry={retry} /> : !evidence ? <Pending /> : <>
      {tab === 'Retrieval' && <>
        <div className="metrics">
          <Metric label="Fresh final Rank-1" value={percent(evidence.final.retrieval.rank1_accuracy)} detail="100 enrolled queries" icon={<BarChart3 size={19} />} />
          <Metric label="Fresh final Rank-5" value={percent(evidence.final.retrieval.recall_at_5)} detail="Image-rank retrieval metric" icon={<BarChart3 size={19} />} />
          <Metric label="Accepted correct" value={evidence.final.acceptance.correct_known_accepts + ' / ' + evidence.final.acceptance.known_count} detail="Fresh final enrolled queries" icon={<CircleCheck size={19} />} />
          <Metric label="Unknown FAR" value={percent(evidence.final.acceptance.unknown_far)} detail={evidence.final.acceptance.unknown_accepts + ' / ' + evidence.final.acceptance.unknown_count + ' fresh unknowns'} icon={<ShieldAlert size={19} />} />
        </div>
        <div className="split">
          <Panel title="Fresh final · retrieval at K" note="Frozen triplet CNN. Rank metrics use reference-image order before cutoff or identity collapsing.">
            <Bars title="retrieval at K" rows={[
              { label: 'Rank-1', value: evidence.final.retrieval.rank1_accuracy },
              { label: 'Rank-5', value: evidence.final.retrieval.recall_at_5 },
              { label: 'Rank-10', value: evidence.final.retrieval.recall_at_10 },
              { label: 'mAP', value: evidence.final.retrieval.mean_average_precision }
            ]} series={[{ key: 'value', label: 'Result', color: teal }]} />
          </Panel>
          <Panel title="Historical clean test · baselines" note="Original exploratory test cohort, with 80 enrolled queries.">
            <Bars title="historical baseline" rows={evidence.exploratory.map(row => ({ ...row, label: name(row.model) }))} series={[rankSeries, rank5Series]} />
          </Panel>
        </div>
      </>}
      {tab === 'Training and ablations' && <>
        <div className="split">
          <Panel title="Learning curves" note="Seed 42. Training objective and validation retrieval NLL measure different quantities."><Trend history={evidence.history} score={false} /></Panel>
          <Panel title="Validation retrieval by epoch" note="Original validation queries. The selected checkpoint is epoch 24."><Trend history={evidence.history} score /></Panel>
        </div>
        <div className="split">
          <Panel title="Single-factor ablations" note="Original validation, means across three seeds for the initial CE experiment.">
            <Bars title="ablation" rows={evidence.ablation.map(row => ({ ...row, label: name(row.model) }))}
              series={[{ key: 'rank1_mean', label: 'Mean Rank-1', color: teal }, { key: 'map_mean', label: 'Mean mAP', color: blue }]} />
            <p className="micro">Rank-1 seed SD · {evidence.ablation.map(row => name(row.model) + ' ' + percent(row.rank1_sd)).join(' · ')}</p>
          </Panel>
          <Panel title="Triplet model · validation comparison" note="Same original validation cohort. Training recipe and data scope also changed.">
            <Bars title="triplet validation" rows={[
              { label: 'Original CE', rank1_accuracy: evidence.comparison.old_rank1 },
              { label: 'Selected triplet', rank1_accuracy: evidence.comparison.new_rank1 },
            ]} series={[rankSeries]} />
            <p className="micro">Paired identity mean gain: {(evidence.comparison.paired_identity_mean_improvement * 100).toFixed(2)} percentage points.</p>
          </Panel>
        </div>
      </>}
      {tab === 'Calibration' && <>
        <div className="split">
          <Panel title="Validation reliability" note="Identity-grouped, out-of-fold candidate correctness. Marker size represents bin count."><Reliability methods={evidence.reliability} /></Panel>
          <Panel title="Brier loss by cohort" note="Lower is better. Validation and fresh-test estimates are shown as separate groups.">
            <Bars title="Brier loss" format={v => v.toFixed(3)} rows={[
              { label: 'Validation · OOF', logistic: evidence.reliability.logistic_cosine.brier, constant: evidence.reliability.constant.brier },
              { label: 'Fresh final', logistic: evidence.final.calibration.brier, constant: evidence.final.calibration.constant_validation_prevalence_brier }
            ]} series={[{ key: 'logistic', label: 'Logistic cosine', color: teal }, { key: 'constant', label: 'Constant', color: blue }]} />
          </Panel>
        </div>
        <Panel title="Frozen cutoff · fresh final acceptance" note="The unknown FAR target on validation was 5%.">
          <div className="summary-row"><span>Unknown FAR <strong>{percent(evidence.final.acceptance.unknown_far)}</strong></span>
            <span>Accepted precision <strong>{percent(evidence.final.acceptance.accepted_precision)}</strong></span>
            <span>Candidate AUROC <strong>{evidence.final.candidate_discrimination.auroc.toFixed(3)}</strong></span>
            <span>ECE <strong>{percent(evidence.final.calibration.ece)}</strong></span></div>
          <p className="micro">{evidence.final.acceptance.known_wrong_accepts} wrong enrolled acceptances · {evidence.final.acceptance.known_rejections} enrolled rejections · one-sided 95% upper FAR bound {percent(evidence.final.acceptance.unknown_far_upper95_one_sided)}.</p>
        </Panel>
      </>}
      {tab === 'Robustness and efficiency' && <>
        <div className="split">
          <Panel title="Validation stress tests" note="Saved multi-query development results. Unknown FAR uses the same frozen cutoff.">
            <Bars title="validation stress" rows={evidence.stress.map(row => ({ ...row, label: name(row.condition) }))} series={[rankSeries, { key: 'unknown_far', label: 'Unknown FAR', color: amber }]} />
          </Panel>
          <Panel title="Paired shifted test · enrolled only" note="Previously saved evaluation on 80 paired probes. This cohort has no unknown queries.">
            <Bars title="paired shift" rows={evidence.shift.map(row => ({ ...row, label: name(row.model) }))}
              series={[{ key: 'clean', label: 'Unshifted Rank-1', color: teal }, { key: 'shifted', label: 'Shifted Rank-1', color: blue }]} />
            <p className="micro">Tuned CNN rejected {evidence.shift.find(row => row.model === 'tuned_triplet')?.rejected} of 80 shifted queries.</p>
          </Panel>
        </div>
        <Panel title="CPU efficiency and Pareto trade-offs" note="Original validation. Plot compares latency against Rank-1; marker size represents saved model bytes.">
          <Efficiency rows={evidence.efficiency} />
        </Panel>
      </>}
      <Note title="Evidence scope">Charts read saved experiment artifacts. The final, exploratory, validation and paired-shift cohorts answer different questions. Live searches use the development gallery.</Note>
    </>}
  </>
}
