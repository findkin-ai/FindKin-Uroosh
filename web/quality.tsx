import report from './quality-results.json'
import { count, percent } from './api'
import { Note, Panel } from './components'

export function QualityStudy() {
  return <>
    <Panel title="Photo quality classification study" note="Controlled degradations on 80 held-out flower photos, with four variants per photo.">
      <p className="micro">The study compares clean images, blur, reduced illumination and JPEG compression. The 320 training sources, 80 validation sources and 80 test sources are disjoint.</p>
      <div className="table-wrap"><table><thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>CPU median</th><th>Checkpoint</th></tr></thead><tbody>
        {report.models.map(row => <tr key={row.name}><th scope="row">{row.name}</th><td>{percent(row.accuracy)}</td><td>{percent(row.f1)}</td><td>{row.latency.toFixed(2)} ms</td><td>{count(row.bytes)} B</td></tr>)}
      </tbody></table></div>
      <p className="micro">CPU timing covers batch-one model scoring. Image preparation is outside the timing.</p>
      <details className="disclosure result-details"><summary>Per-condition results and model details</summary>
        {report.models.map(row => <section key={row.name}>
          <h3>{row.name}</h3>
          <p>{count(row.params)} parameters · macro precision {percent(row.precision)} · macro recall {percent(row.recall)}</p>
          <div className="table-wrap"><table><thead><tr><th>Condition</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>
            {Object.entries(row.classes).map(([label, m]) => <tr key={label}><th scope="row">{label}</th><td>{percent(m.precision)}</td><td>{percent(m.recall)}</td><td>{percent(m['f1-score'])}</td></tr>)}
          </tbody></table></div>
        </section>)}
      </details>
    </Panel>
    <Note title="Experimental research only">The study measures recognition of controlled image transformations on flower photos. It provides no cutoff or accuracy estimate for warning on a portrait upload.</Note>
  </>
}
