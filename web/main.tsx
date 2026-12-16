import { lazy, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, Aperture, ArrowDownRight, ArrowRight, BarChart3, BookOpen, CircuitBoard, ClipboardList, Cpu, FlaskConical, Focus, GalleryHorizontalEnd, ImagePlus, GitBranch, House, Info, Layers3, LockKeyhole, Menu, Moon, ScanFace, Search, ShieldAlert, Sun, UserPlus, UserRoundSearch, X } from 'lucide-react'
import { count, percent, type Evidence, type Health, type Model } from './api'
import { ErrorBox, Heading, Metric, Note, Panel, Pending, useResource } from './components'
import { Explanation, GalleryPage, IdentitySearch, RobustnessLab, type QueryState } from './workspace'
const Analytics = lazy(() => import('./analytics').then(module => ({ default: module.Analytics })))
import { CaseWorkspace, PublicReport } from './cases'
import { CaseReceipt, TrackReport } from './case-tracking'
import type { Receipt } from './case-api'
import './style.css'
import './refinement.css'
import './product.css'

const QualityAssessment = lazy(() => import('./quality-research').then(module => ({ default: module.QualityAssessment })))
const QualityResearch = lazy(() => import('./quality-research').then(module => ({ default: module.QualityResearch })))

const pages = {
  home: { label: 'Home', icon: House },
  'report-found': { label: 'Found report', icon: UserPlus },
  'report-missing': { label: 'Missing report', icon: UserRoundSearch },
  track: { label: 'Track My Report', icon: Search },
  'report-received': { label: 'Report confirmation', icon: ClipboardList },
  cases: { label: 'Reviewer workspace', icon: ClipboardList },
  'case-notifications': { label: 'Reviewer workspace', icon: ClipboardList },
  search: { label: 'Photo Search', icon: Search },
  gallery: { label: 'Reference Gallery', icon: GalleryHorizontalEnd },
  explain: { label: 'Explain a Result', icon: Aperture },
  analytics: { label: 'Research Results', icon: BarChart3 },
  robustness: { label: 'Image Robustness Lab', icon: FlaskConical },
  model: { label: 'Model Details', icon: CircuitBoard },
  'quality-assessment': { label: 'Assess Image Quality', icon: ImagePlus },
  'quality-research': { label: 'Image Quality Results', icon: BarChart3 },
  about: { label: 'About FindKin', icon: Info },
}
type Page = keyof typeof pages
function current(hash: string): Page {
  const slug = hash.slice(1)
  if (slug.startsWith('case/') || slug.startsWith('cases/')) return 'cases'
  return Object.hasOwn(pages, slug) ? slug as Page : 'home'
}

function Pipeline() {
  const steps = [
    { title: 'Prepare image', text: 'Aligned RGB crop, bicubic resize to 64 × 64, scale to [0, 1].', icon: ScanFace },
    { title: 'Encode features', text: 'Three convolution blocks, 2 × 2 pooling grid, L2-normalized 128-D vector.', icon: Layers3 },
    { title: 'Rank and review', text: 'Cosine against the development gallery, then a fixed gate for human review.', icon: Focus },
  ]
  return <ol className="pipeline">{steps.map(({ title, text, icon: Icon }) => <li key={title}>
    <span className="step-icon"><Icon size={21} /></span><div><strong>{title}</strong><p>{text}</p></div>
  </li>)}</ol>
}

function Home({ health }: { health?: Health }) {
  const evidence = useResource<Evidence>('/evidence')
  const model = useResource<Model>('/model')
  const final = evidence.value?.final
  return <>
    <section className="hero">
      <div className="hero-copy">
        <h1>Case workspace</h1>
        <p>Create a fictional missing or found report, then review possible connections using location, dates and descriptions.</p>
        <div className="actions">
          <a className="button hero-primary" href="#report-found"><UserPlus size={19} /> I Found Someone <ArrowRight size={17} /></a>
          <a className="button hero-secondary" href="#report-missing"><UserRoundSearch size={19} /> Someone Is Missing <ArrowRight size={17} /></a>
        </div>
        <p className="hero-privacy"><LockKeyhole size={15} /> Reports and attachments stay in the private workspace on this device.</p>
      </div>

    </section>
    <Note title="Educational prototype">Practice with fictional cases. A potential link is a lead for human review. This workspace does not contact responders or confirm identity or reunification.</Note>
    <section className="home-how" aria-labelledby="getting-started">
      <div className="section-row"><h2 id="getting-started">How case review works</h2><a href="#track" className="text-link">Track My Report <ArrowRight size={15} /></a></div>
      <ol className="home-steps">
        <li><span className="step-icon"><ClipboardList size={21} /></span><h3>Save a report</h3><p>Choose missing or found. Record when and where it happened and the details a reviewer needs.</p></li>
        <li><span className="step-icon"><Search size={21} /></span><h3>Compare report details</h3><p>Either kind of report can come first. The workspace uses written details to suggest records to inspect.</p></li>
        <li><span className="step-icon"><ShieldAlert size={21} /></span><h3>Review and document</h3><p>A local reviewer can explain a decision, add notes and track the status of a report.</p></li>
      </ol>
    </section>
    <Panel title="Photo Search research demo" note="The frozen CNN compares authorized examples with a fixed academic gallery. Case attachments stay separate.">
      <a className="button secondary" href="#search"><Search size={17} /> Start Photo Search</a>
    </Panel>
    <details className="panel disclosure home-technical">
      <summary><span>Technical details and measured results</span><span className="disclosure-caption">AI341 Deep Neural Networks · GIKI</span></summary>
      <div className="disclosure-body">
    <div className="section-row"><h2>Fresh final evaluation</h2><a href="#analytics" className="text-link">See measured results <ArrowRight size={15} /></a></div>
    {evidence.error ? <ErrorBox text={evidence.error} retry={evidence.retry} /> : !final ? <Pending /> : <div className="metrics">
      <Metric label="Rank-1 retrieval" value={percent(final.retrieval.rank1_accuracy)} detail="100 enrolled queries" icon={<BarChart3 size={20} />} />
      <Metric label="Rank-5 retrieval" value={percent(final.retrieval.recall_at_5)} detail="Frozen CNN · before cutoff" icon={<Activity size={20} />} />
      <Metric label="Correct accepted" value={final.acceptance.correct_known_accepts + ' / ' + final.acceptance.known_count} detail="Enrolled queries at the frozen cutoff" icon={<Focus size={20} />} />
      <Metric label="Unknown false accepts" value={percent(final.acceptance.unknown_far)} detail={final.acceptance.unknown_accepts + ' of ' + final.acceptance.unknown_count + ' unknown queries'} icon={<ShieldAlert size={20} />} />
    </div>}
    <div className="split">
      <Panel title="How retrieval works"><Pipeline /></Panel>
      <Panel title="Active model" note="Local classroom runtime">
        <div className="model-tile"><div className="step-icon"><Cpu size={22} /></div><div><strong>Spatial Triplet CNN</strong><p>Frozen custom PyTorch model</p></div>
          <span className={'status ' + (health?.ready ? 'online' : 'offline')}><i />{health?.ready ? 'Ready' : 'Unavailable'}</span></div>
        <div className="model-data"><div><span>Development gallery</span><strong>{model.value ? model.value.reference_images + ' views · ' + model.value.reference_identities + ' identities' : '—'}</strong></div>
          <div><span>Rejection cutoff</span><strong>{model.value?.cutoff.toFixed(4) ?? '—'}</strong></div>
          <div><span>Query processing</span><strong>Local CPU</strong></div></div>
        <a className="text-link" href="#model">Inspect the model <ArrowRight size={15} /></a>
      </Panel>
    </div>
      </div>
    </details>
  </>
}

function ModelInfo() {
  const { value, error, retry } = useResource<Model>('/model')
  const stages = [
    ['Input', '3 × 64 × 64', 'RGB, bicubic, pixel values divided by 255'],
    ['Conv block 1', '32 × 32 × 32', '3 × 3 Conv · BatchNorm · ReLU · 2 × 2 MaxPool'],
    ['Conv block 2', '64 × 16 × 16', '3 × 3 Conv · BatchNorm · ReLU · 2 × 2 MaxPool'],
    ['Conv block 3', '128 × 16 × 16', '3 × 3 Conv · BatchNorm · ReLU'],
    ['Adaptive pool', '128 × 2 × 2', 'Preserves location on a coarse grid'],
    ['Projection', '128 values', 'Flatten 512 features · Linear · L2 normalization']
  ]
  return <>
    <Heading title="Model Details" description="Architecture, training protocol and operational limits of the frozen custom CNN." />
    {error ? <ErrorBox text={error} retry={retry} /> : !value ? <Pending /> : <div className="metrics">
      <Metric label="Parameters" value={count(value.parameters)} detail="Frozen inference model" icon={<Cpu size={20} />} />
      <Metric label="Embedding dimensions" value={value.embedding} detail="Unit L2 norm" icon={<Layers3 size={20} />} />
      <Metric label="Training images" value={count(value.training_images)} detail={value.training_identities + ' training identities'} icon={<GalleryHorizontalEnd size={20} />} />
      <Metric label="Selected epoch" value={value.epoch} detail={'Seed ' + value.seed + ' · original validation selection'} icon={<GitBranch size={20} />} />
    </div>}
    <div className="split">
      <Panel title="CNN pipeline" note="Tensor dimensions are channels × height × width.">
        <ol className="architecture">{stages.map(([title, dims, desc]) => <li key={title}><div><strong>{title}</strong><p>{desc}</p></div><code>{dims}</code></li>)}</ol>
      </Panel>
      <Panel title="Training and selection">
        <div className="prose stack"><div><h3>Classification objective</h3><p>Scaled cross-entropy makes embeddings distinguish training identities using a supervised classification head. Only the embedding encoder ships in the demo.</p></div>
          <div><h3>Batch-hard triplet objective</h3><p>For each anchor, the loss pulls its hardest same-identity example closer than its hardest different-identity example, with margin 0.2. For unit embeddings, squared Euclidean distance equals 2 − 2 × cosine. The combined objective adds the triplet loss weighted by 0.5.</p></div>
          <div><h3>Identity-disjoint design</h3><p>Training identities stay separate from validation and final identities. The final cohort came from reserved identities; the app uses two reference views per enrolled development identity.</p></div>
          <div><h3>Frozen operating point</h3><p>Validation selected a cutoff of {value?.cutoff.toFixed(7) ?? '0.8194849'} using an unknown FAR ceiling. The final results quantify how that cutoff transfers to new identities.</p></div></div>
      </Panel>
    </div>
    <Panel title="Model card" note="Intended use · local academic research and classroom demonstration.">
      <div className="prose stack"><p>Experiments use aligned LFW portraits of public figures. The model does not detect or align faces in arbitrary images. Performance varies with input quality, gallery composition and distribution shift. The dataset cannot establish operational accuracy, fairness, or suitability for search and rescue.</p>
        <p>Keep dataset images on the authorized workstation. Uploads are processed in memory for a single request. Candidate scores are cosine similarities, and Grad-CAM provides a spatial attribution for a selected score.</p>
        <p>CPU efficiency comparisons and their measurement scope appear in <a href="#analytics">Research Results</a>. Full technical documentation is in the repository’s MODEL_CARD.md.</p>
        {value && <div><h3>Checkpoint SHA-256</h3><code className="digest">{value.checkpoint}</code></div>}</div>
    </Panel>
  </>
}

function About() {
  return <>
    <Heading title="About FindKin" description="A semester research project for AI341 Deep Neural Networks at GIKI." />
    <div className="split">
      <Panel title="Research objectives"><div className="prose stack"><p>Build a custom CNN for retrieval of unseen identities, measure the effect of training objectives and image conditions, and study rejection at an independently selected cutoff.</p>
        <p>FindKin ranks reference candidates to support a human review workflow. The evaluation quantifies what happens when the query identity is enrolled and when it is absent from the gallery.</p>
        <a className="text-link" href="#model">Read the model card <ArrowRight size={15} /></a></div></Panel>
      <Panel title="Academic context"><div className="prose stack"><p>FindKin was developed for AI341 Deep Neural Networks at Ghulam Ishaq Khan Institute. The university submission includes author and contribution details.</p>
        <p>The project compares identity retrieval, candidate rejection and robustness on controlled research cohorts.</p></div></Panel>
    </div>
    <Panel title="Methods and sources"><div className="prose stack">
      <p>FindKin uses the funneled variant of <a href="https://vis-www.cs.umass.edu/lfw/" target="_blank" rel="noreferrer">Labeled Faces in the Wild</a> (Huang et al., 2007). The project defines its own identity-disjoint retrieval protocol. Its results are specific to that protocol.</p>
      <p>Cosine-targeted Grad-CAM adapts the gradient-weighted localization method of Selvaraju et al. (2017) to the similarity of a fixed reference embedding.</p>
      <p>The comparison includes trained and untrained CNNs, corner-color baselines, controlled ablations and image perturbations. The IEEE report and executed analysis notebook are stored in the repository’s report directory.</p>
      <p>AI assistance supported implementation, diagnostics, documentation and presentation. Scores and charts come from local inference or saved experiments.</p>
    </div></Panel>
    <Note title="Scope and limitations">FindKin provides research evidence on aligned LFW portraits. Its false accepts, missed matches and sensitivity to image degradation require supervised interpretation.</Note>
  </>
}

const groups: { label: string; items: Page[] }[] = [
  { label: 'Case workspace', items: ['home', 'report-found', 'report-missing', 'track', 'cases'] },
  { label: 'Facial retrieval research', items: ['search', 'gallery', 'explain', 'analytics', 'robustness', 'model'] },
  { label: 'Image quality research', items: ['quality-assessment', 'quality-research'] },
  { label: 'Project', items: ['about'] },
]
function App() {
  const [route, setRoute] = useState(window.location.hash)
  const page = current(route)
  const [operatorKey, setOperatorKey] = useState('')
  const [receipt, setReceipt] = useState<Receipt>()
  const [open, setOpen] = useState(false)
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    let saved: string | null = null
    try { saved = localStorage.getItem('findkin-theme') } catch { /* storage is optional */ }
    if (saved === 'dark' || saved === 'light') return saved
    return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  })
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('findkin-theme', theme) } catch { /* storage is optional */ }
  }, [theme])
  function closeMenu() {
    setOpen(false)
    requestAnimationFrame(() => document.querySelector<HTMLButtonElement>('.mobile-menu')?.focus())
  }
  useEffect(() => {
    if (!open) return
    const drawer = document.getElementById('sidebar')
    const resize = matchMedia('(min-width: 901px)')
    drawer?.querySelector<HTMLElement>('.mobile-close')?.focus()
    function handleKey(event: KeyboardEvent) {
      if (event.key === 'Escape') { closeMenu(); return }
      if (event.key !== 'Tab') return
      const items = Array.from(drawer?.querySelectorAll<HTMLElement>('a,button') ?? [])
      const first = items[0], last = items[items.length - 1]
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus() }
      if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus() }
    }
    function closeOnDesktop() { if (resize.matches) setOpen(false) }
    window.addEventListener('keydown', handleKey)
    resize.addEventListener('change', closeOnDesktop)
    return () => {
      window.removeEventListener('keydown', handleKey)
      resize.removeEventListener('change', closeOnDesktop)
    }
  }, [open])
  const [lastQuery, setLastQuery] = useState<QueryState>()
  const health = useResource<Health>('/health')
  useEffect(() => {
    function navigate() {
      setRoute(window.location.hash); setOpen(false); window.scrollTo(0, 0)
      requestAnimationFrame(() => document.getElementById('main')?.focus({ preventScroll: true }))
    }
    window.addEventListener('hashchange', navigate)
    return () => window.removeEventListener('hashchange', navigate)
  }, [])
  useEffect(() => { document.title = pages[page].label + ' | FindKin' }, [page])
  const active = health.value?.ready && !health.error
  return <div className="shell">
    <button className="skip-link" onClick={() => document.getElementById('main')?.focus()}>Skip to content</button>
    {open && <button className="mobile-backdrop" aria-label="Close navigation" onClick={closeMenu} />}
    <aside className={'sidebar ' + (open ? 'open' : '')} id="sidebar" role={open ? 'dialog' : undefined} aria-modal={open || undefined} aria-label="FindKin navigation">
      <div className="brand-wrap"><a className="brand" href="#home"><span className="brand-icon"><Focus size={25} strokeWidth={2.3} /></span><span>FindKin<small>Research workspace</small></span></a>
        <button className="mobile-close icon-button" aria-label="Close navigation" onClick={closeMenu}><X size={20} /></button></div>
      <nav aria-label="Primary navigation">{groups.map(group => <div className="nav-group" key={group.label}>
        <p>{group.label}</p>{group.items.map(slug => { const { label, icon: Icon } = pages[slug]
          return <a key={slug} href={'#' + slug} aria-current={page === slug ? 'page' : undefined} onClick={() => { if (open && page === slug) closeMenu() }}><Icon size={18} strokeWidth={1.8} />{label}</a>
        })}</div>)}</nav>
      <div className="sidebar-foot"><BookOpen size={17} /><div><strong>AI341 · DNN Project</strong><small>GIKI · Research prototype</small></div></div>
    </aside>
    <div className="main-shell" inert={open}><header className="topbar">
      <div className="breadcrumb"><button className="mobile-menu icon-button" aria-label="Open navigation" aria-controls="sidebar" aria-expanded={open} onClick={() => setOpen(!open)}><Menu size={22} /></button>
        <span>FindKin</span><span aria-hidden="true">/</span><strong>{pages[page].label}</strong></div>
      <div className="topbar-actions">
        <button type="button" className="icon-button theme-toggle" aria-label="Dark theme" aria-pressed={theme === 'dark'} title={theme === 'dark' ? 'Use light theme' : 'Use dark theme'} onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}>{theme === 'light' ? <Moon size={19} /> : <Sun size={19} />}</button>
        <button className={'status ' + (active ? 'online' : 'offline')} onClick={health.retry} title="Refresh model status"><i />{active ? 'Local model ready' : health.value || health.error ? 'Model unavailable' : 'Checking model'}</button></div>
    </header>
      <main id="main" tabIndex={-1} className="content">
        {page === 'home' && <Home health={health.value} />}
        {(page === 'cases' || page === 'case-notifications') && <CaseWorkspace operatorKey={operatorKey} setKey={setOperatorKey}
          route={route} />}
        {page === 'report-found' && <PublicReport key="found" kind="found" onSaved={setReceipt} />}
        {page === 'report-missing' && <PublicReport key="missing" kind="missing" onSaved={setReceipt} />}
        {page === 'report-received' && <CaseReceipt receipt={receipt} />}
        {page === 'track' && <TrackReport receipt={receipt} />}
        {page === 'search' && <IdentitySearch lastQuery={lastQuery} setLastQuery={setLastQuery} onExplain={state => { setLastQuery(state); window.location.hash = 'explain' }} />}
        {page === 'gallery' && <GalleryPage />}
        {page === 'explain' && <Explanation query={lastQuery} />}
        {page === 'analytics' && <Suspense fallback={<Pending />}><Analytics /></Suspense>}
        {page === 'quality-assessment' && <Suspense fallback={<Pending />}><QualityAssessment /></Suspense>}
        {page === 'quality-research' && <Suspense fallback={<Pending />}><QualityResearch /></Suspense>}
        {page === 'robustness' && <RobustnessLab />}
        {page === 'model' && <ModelInfo />}
        {page === 'about' && <About />}
      </main>
      <footer className="footer"><span>FindKin · Local research prototype</span><a href="#about">Project information <ArrowDownRight size={14} /></a></footer>
    </div>
  </div>
}
createRoot(document.getElementById('root')!).render(<App />)
