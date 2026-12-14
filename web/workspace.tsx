import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Aperture, ArrowRight, FlaskConical, Images, RotateCcw, ScanFace, Search, SlidersHorizontal, Upload, X } from 'lucide-react'
import { api, count, message, type Attribution, type Example, type Gallery, type Reference, type Robustness, type SearchResult } from './api'
import { Decision, ErrorBox, Heading, Metric, Note, Panel, Pending, Ranking, useResource } from './components'

export type Probe = { preview: string; file?: File; example?: Example }
export type QueryState = { probe: Probe; result: SearchResult; reference?: number }

export function IdentitySearch({ onExplain, lastQuery, setLastQuery }: {
  lastQuery?: QueryState; setLastQuery: (state?: QueryState) => void; onExplain: (state: QueryState) => void
}) {
  const gallery = useResource<Gallery>('/gallery')
  const [probe, setProbe] = useState<Probe | undefined>(lastQuery?.probe)
  const [result, setResult] = useState(lastQuery?.result)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const request = useRef<AbortController | null>(null)
  const reader = useRef<FileReader | null>(null)
  useEffect(() => () => { request.current?.abort(); reader.current?.abort() }, [])
  function clear() {
    request.current?.abort()
    reader.current?.abort()
    setBusy(false); setProbe(undefined); setLastQuery(); setResult(undefined); setError('')
    if (input.current) input.current.value = ''
  }
  function chooseFile(file?: File) {
    if (!file) return
    clear()
    if (!/\.(png|jpe?g)$/i.test(file.name) || (file.type && !['image/png', 'image/jpeg'].includes(file.type))) {
      setError('Choose a JPEG or PNG image.'); return
    }
    if (file.size > 8 * 1024 * 1024 || !file.size) {
      setError('Choose a nonempty image no larger than 8 MiB.'); return
    }
    const loader = new FileReader()
    reader.current = loader
    loader.onload = () => setProbe({ preview: String(loader.result), file })
    loader.onerror = () => setError('The browser could not read the selected image.')
    loader.readAsDataURL(file)
  }
  async function run(event: FormEvent) {
    event.preventDefault()
    if (!probe) return
    const controller = new AbortController()
    request.current = controller
    setBusy(true); setError(''); setResult(undefined); setLastQuery()
    try {
      const result = await api<SearchResult>(probe.example ? '/examples/' + probe.example.id + '/inference' : '/inference',
        { method: 'POST', body: probe.file, signal: controller.signal })
      if (!controller.signal.aborted) { setResult(result); setLastQuery({ probe, result }) }
    } catch (error) {
      if (!controller.signal.aborted) setError(message(error))
    } finally {
      if (!controller.signal.aborted) setBusy(false)
    }
  }
  return <>
    <Heading title="Photo Search" description="Compare one photo with the approved research gallery. Your photo stays on this device." />
    <div className="workspace-grid">
      <Panel title="Query image" note="Use a clear photo with one centered face. JPEG or PNG, up to 8 MiB.">
        <form onSubmit={run} className="query-form" aria-busy={busy}>
          <input ref={input} type="file" accept=".jpg,.jpeg,.png" className="sr-only" tabIndex={-1} aria-label="Choose query image" onChange={e => chooseFile(e.currentTarget.files?.[0])} />
          {probe ? <div className="query-preview" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); chooseFile(e.dataTransfer.files[0]) }}><img src={probe.preview} alt="Selected query preview" onError={() => setError('The preview could not be decoded. Choose another image.')} />
            <button type="button" className="icon-button preview-clear" aria-label="Remove image" onClick={clear}><X size={19} /></button></div> :
            <button type="button" className={'drop-zone ' + (dragging ? 'dragging' : '')} onClick={() => input.current?.click()}
              onDragOver={event => { event.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={event => { event.preventDefault(); setDragging(false); chooseFile(event.dataTransfer.files[0]) }}>
              <span className="upload-icon"><Upload size={23} /></span><strong>Drop a photo here</strong><span>or select to browse on this device</span>
            </button>}
          <label className="field">Prepared example<select disabled={busy || !gallery.value} value={probe?.example?.id ?? ''} onChange={event => {
            const example = gallery.value?.examples.find(row => row.id === event.target.value)
            clear(); if (example) setProbe({ preview: example.image, example })
          }}><option value="">Choose an authorized example</option>{gallery.value?.examples.map(example => <option key={example.id}>{example.id}</option>)}</select></label>
          {gallery.error && <ErrorBox text={gallery.error} retry={gallery.retry} />}
          {error && <ErrorBox text={error} />}
          <div className="actions"><button className="button primary" type="submit" disabled={!probe || busy}><Search size={17} />{busy ? 'Searching…' : 'Search photo'}</button>
            <button className="button secondary" type="button" onClick={clear} disabled={!probe && !error}><RotateCcw size={16} />Reset</button></div>
        </form>
      </Panel>
      <Panel title="Suggested candidates" note="Up to five distinct candidates, most similar first.">
        {busy ? <Pending>Comparing your photo with the reference gallery…</Pending> : result && probe ? <>
          <Decision result={result} />
          <Ranking candidates={result.candidates} onExplain={reference => onExplain({ probe, result, reference })} />
          <details className="disclosure result-details"><summary>How the score and decision work</summary>
            <p>Cosine similarity ranges from −1 to 1. It measures similarity between image embeddings and carries no probability of identity.</p>
            <p>Leading score {result.candidates[0].score.toFixed(4)} · frozen cutoff {result.cutoff.toFixed(4)} · {result.latency_ms.toFixed(1)} ms model and ranking on the local CPU.</p>
          </details>
        </> : <div className="empty"><Search size={30} /><strong>Your results will appear here</strong><p>Add a photo or choose a prepared example to get started.</p></div>}
      </Panel>
    </div>
    <Note title="Use a clear portrait">FindKin does not check whether a face is present. A non-portrait can still produce rankings. Similarity scores describe resemblance, and any suggested candidate requires independent review.</Note>
  </>
}

export function GalleryPage() {
  const { value, error, retry } = useResource<Gallery>('/gallery')
  const [filter, setFilter] = useState('')
  const [preview, setPreview] = useState<Reference>()
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => { if (preview) dialog.current?.showModal() }, [preview])
  if (error) return <ErrorBox text={error} retry={retry} />
  if (!value) return <Pending />
  const matched = value.references.filter(row => row.id.toLowerCase().includes(filter.trim().toLowerCase()))
  return <>
    <Heading title="Reference Gallery" description="Browse the pseudonymous LFW development references used by the localhost model." />
    <div className="metrics two"><Metric label="Reference views" value={count(value.references.length)} detail="Original validation gallery" icon={<Images size={19} />} />
      <Metric label="Enrolled identities" value={new Set(value.references.map(row => row.id)).size} detail="Two views per identity" icon={<ScanFace size={19} />} /></div>
    <Panel title="Development references" note="Filter by candidate ID and open a thumbnail for a larger preview.">
      <label className="field gallery-filter">Filter by candidate ID<input type="search" placeholder="e.g. FK-001" value={filter} onChange={e => setFilter(e.target.value)} /></label>
      <p className="micro" role="status">{matched.length} of {value.references.length} views</p>
      {!matched.length && <div className="empty"><Images size={28} /><strong>No matching references</strong><p>Clear the filter or enter a different candidate ID.</p></div>}
      <div className="gallery-grid">{matched.map((row, index) => <button className="image-card" key={row.row} onClick={() => setPreview(row)}>
        <img loading="lazy" src={row.image} alt={'LFW development view of ' + row.id} /><strong>{row.id}</strong><small>Reference {index + 1} of {matched.length}</small></button>)}</div>
    </Panel>
    <Note title="Dataset scope">LFW contains public-figure photographs collected for academic face-recognition research. Pseudonyms conceal name labels; images remain identifiable and should stay in this local research workspace.</Note>
    <dialog ref={dialog} onClose={() => setPreview(undefined)} aria-labelledby="reference-preview">
      {preview && <><div className="dialog-head"><h2 id="reference-preview">{preview.id}</h2><button className="icon-button" aria-label="Close preview" onClick={() => dialog.current?.close()}><X size={20} /></button></div>
        <img className="dialog-image" src={preview.image} alt={'Development reference for ' + preview.id} /></>}
    </dialog>
  </>
}

export function Explanation({ query }: { query?: QueryState }) {
  const [row, setRow] = useState(query?.reference ?? query?.result.candidates[0].row)
  const [result, setResult] = useState<Attribution>()
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!query || row === undefined) return
    const controller = new AbortController()
    setResult(undefined); setError('')
    const path = query.probe.example ? '/examples/' + query.probe.example.id + '/explain/' + row : '/explain/' + row
    api<Attribution>(path, { method: 'POST', body: query.probe.file, signal: controller.signal })
      .then(value => { if (!controller.signal.aborted) setResult(value) })
      .catch(error => { if (!controller.signal.aborted) setError(message(error)) })
    return () => controller.abort()
  }, [query, row, attempt])
  return <>
    <Heading title="Explain a Result" description="Inspect which query regions support the cosine score for a selected reference." />
    {!query ? <Panel title="Open an explanation from Photo Search"><div className="empty">
      <Aperture size={34} /><p>Run a query and choose the explanation button beside a ranked candidate.</p>
      <a className="button primary" href="#search">Open Photo Search <ArrowRight size={17} /></a>
    </div></Panel> : <Panel title="Cosine-targeted Grad-CAM" note="The reference embedding stays fixed while gradients flow into the final convolutional map of the resized query.">
      <label className="field gallery-filter">Candidate to explain<select value={row} onChange={e => setRow(Number(e.target.value))}>
        {query.result.candidates.map(candidate => <option key={candidate.row} value={candidate.row}>{candidate.id}</option>)}</select></label>
      {error ? <ErrorBox text={error} retry={() => setAttempt(a => a + 1)} /> : result ? <>
        <div className="visual-grid">{[
          ['Original query', query.probe.preview], ['Activation heatmap', result.heatmap], ['Overlay', result.overlay]
        ].map(([label, src]) => <figure key={label}><img src={src} alt={label} /><figcaption>{label}</figcaption></figure>)}</div>
        <p className="micro">Similarity to {result.reference.id} · cosine {result.score.toFixed(4)}</p>
        {!result.has_signal && <Note title="No positive activation">Grad-CAM found no positive response for the selected cosine target.</Note>}
      </> : <Pending>Computing attribution…</Pending>}
    </Panel>}
    <Note title="Interpretation">Warm regions indicate stronger positive contribution in this local attribution. The heatmap is coarse and depends on the selected reference. It provides neither causal evidence nor identity confirmation.</Note>
  </>
}

export function RobustnessLab() {
  const gallery = useResource<Gallery>('/gallery')
  const [chosen, setChosen] = useState('')
  const defaultSettings = { brightness: 1, blur: 1, jpeg: 100, occlusion: 0 }
  const [settings, setSettings] = useState(defaultSettings)
  const [result, setResult] = useState<Robustness>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const example = gallery.value?.examples.find(row => row.id === (chosen || gallery.value?.examples[0]?.id))
  const range = [
    { key: 'brightness', label: 'Brightness', min: .25, max: 1, step: .05, value: Math.round(settings.brightness * 100) + '%' },
    { key: 'blur', label: 'Box blur kernel', min: 1, max: 11, step: 2, value: settings.blur + ' px' },
    { key: 'jpeg', label: 'JPEG quality', min: 15, max: 100, step: 1, value: settings.jpeg === 100 ? 'Off' : String(settings.jpeg) },
    { key: 'occlusion', label: 'Center mask side', min: 0, max: .65, step: .05, value: Math.round(settings.occlusion * 100) + '%' },
  ] as const
  async function run(event: FormEvent) {
    event.preventDefault()
    if (!example) return
    setBusy(true); setResult(undefined); setError('')
    try {
      setResult(await api<Robustness>('/robustness/' + example.id, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(settings),
      }))
    } catch (error) { setError(message(error)) } finally { setBusy(false) }
  }
  return <>
    <Heading title="Image Robustness Lab" description="Rerank one prepared development example under controlled image degradation." />
    <div className="workspace-grid">
      <Panel title="Perturbation controls" note="Controls apply to the 64 × 64 model input in the order shown.">
        {gallery.error ? <ErrorBox text={gallery.error} retry={gallery.retry} /> : !example ? <Pending /> : <form className="query-form" onSubmit={run}>
          <label className="field">Prepared example<select value={example.id} disabled={busy} onChange={e => { setChosen(e.target.value); setResult(undefined); setError('') }}>
            {gallery.value?.examples.map(row => <option key={row.id}>{row.id}</option>)}</select></label>
          <div className="slider-list">{range.map(control => <label key={control.key}><span>{control.label}<strong>{control.value}</strong></span>
            <input type="range" min={control.min} max={control.max} step={control.step} value={settings[control.key]} disabled={busy}
              onChange={e => { setSettings({ ...settings, [control.key]: Number(e.target.value) }); setResult(undefined) }} /></label>)}</div>
          <div className="actions"><button className="button primary" disabled={busy}><SlidersHorizontal size={17} />{busy ? 'Comparing…' : 'Apply and compare'}</button>
            <button className="button secondary" type="button" disabled={busy} onClick={() => { setSettings(defaultSettings); setResult(undefined); setError('') }}><RotateCcw size={16} />Reset</button></div>
        </form>}
      </Panel>
      <Panel title="Live comparison" note="Baseline and altered query use the same gallery, model and cutoff.">
        {error && <ErrorBox text={error} />}
        {busy ? <Pending>Reranking both query inputs…</Pending> : result && example ? <>
          <div className="visual-grid visual-two"><figure><img src={example.image} alt="Clean development probe" /><figcaption>Original development view</figcaption></figure>
            <figure><img src={result.preview} alt="Altered input" /><figcaption>Altered model input</figcaption></figure></div>
          <p className="micro">Expected gallery ID {result.expected} · lead cosine change {(result.altered.candidates[0].score - result.clean.candidates[0].score).toFixed(4)}</p>
          <div className="table-wrap"><table><thead><tr><th>Input</th><th>Leading ID</th><th>Cosine</th><th>Gate</th></tr></thead><tbody>
            {([['Clean', result.clean], ['Altered', result.altered]] as const).map(([label, value]) => <tr key={label}><td>{label}</td>
              <td>{value.candidates[0].id}</td><td>{value.candidates[0].score.toFixed(4)}</td><td>{value.above_cutoff ? 'Review' : 'Rejected'}</td></tr>)}
          </tbody></table></div>
        </> : <div className="empty"><FlaskConical size={32} /><strong>Ready to compare</strong><p>Adjust a control and apply it to inspect the change in ranking.</p></div>}
      </Panel>
    </div>
    {result && <div className="split"><Panel title="Clean ranking"><Ranking candidates={result.clean.candidates} /></Panel>
      <Panel title="Altered ranking"><Ranking candidates={result.altered.candidates} /></Panel></div>}
    <Note title="Live demonstration">This comparison uses one original validation example. Saved multi-query robustness experiments are available in Model Analytics.</Note>
  </>
}
