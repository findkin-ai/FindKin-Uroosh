import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { ArrowLeft, ArrowUpRight, Bell, CheckCircle2, Clock3, ImageOff, Inbox, Link2, Radio, Search, Users, X } from 'lucide-react'
import { casePhoto, caseRequest, type CaseDetail, type CaseStatus, type Decision } from './case-api'
import { message } from './api'
import { ErrorBox, Metric, Panel, Pending } from './components'
import './review-dashboard.css'

interface ReportPreview {
  id: string
  occurred: string
  age: number
  location: string
  clothing: string
  status: CaseStatus
  has_photo: boolean
}
interface ReviewerAlert {
  id: number
  found: ReportPreview
  missing: ReportPreview
  reasons: string[]
  conflicts: string[]
  created_at: string
  read_at: string | null
  decision: Decision | null
  pending: boolean
}
interface SimulatedSMS {
  id: number
  case_id: string
  created_at: string
  message: string
  status: string
}
export interface MonitorSnapshot {
  status: string
  interval_seconds: number
  last_checked_at: string | null
  pending: number
  unread: number
  counts: { found: number; missing: number; by_status: Record<CaseStatus, number> }
  notifications: ReviewerAlert[]
  sms_outbox: SimulatedSMS[]
}

export function useMonitor(operatorKey: string) {
  const [data, setData] = useState<MonitorSnapshot>()
  const [error, setError] = useState('')
  const [refresh, setRefresh] = useState(0)
  useEffect(() => {
    if (!operatorKey) { setData(undefined); setError(''); return }
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    async function load() {
      try {
        const snapshot = await caseRequest<MonitorSnapshot>(operatorKey, '/monitor', { signal: controller.signal })
        if (!controller.signal.aborted) { setData(snapshot); setError('') }
      } catch (error) {
        if (!controller.signal.aborted) setError(message(error))
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(load, 4000)
      }
    }
    void load()
    return () => { controller.abort(); if (timer) clearTimeout(timer) }
  }, [operatorKey, refresh])
  return { data, error, reload: () => setRefresh(value => value + 1) }
}

export function NotificationBadge({ count }: { count: number }) {
  return count > 0 ? <span className="case-notification-badge" aria-label={count + ' unread'}>{count}</span> : null
}

function readable(value: string) {
  if (value.length === 10) return new Date(value + 'T12:00:00').toLocaleDateString([], {dateStyle: 'medium'})
  return new Date(value).toLocaleString([], {dateStyle: 'medium', timeStyle: 'short'})
}

function MetricsSummary({ data }: { data: MonitorSnapshot }) {
  const fresh = data.notifications.filter(item => item.pending && !item.read_at).length
  return <>
    <section className="review-monitor" aria-label="Automatic monitoring status">
      <span className="review-monitor-icon"><Radio size={21} /></span>
      <div><strong>Automatic monitoring</strong><p>New reports checked as they arrive · every {data.interval_seconds} seconds</p></div>
      <span className={'status ' + (data.status === 'Running' ? 'online' : 'offline')}><i />{data.status}</span>
      <div className="review-last-check"><Clock3 size={15} /> Last check <time dateTime={data.last_checked_at || undefined}>
        {data.last_checked_at ? readable(data.last_checked_at) : 'Waiting for first check'}
      </time></div>
    </section>
    <div className="review-metrics">
      <a className="review-metric-link" href="#cases/missing"><Metric label="Missing-person reports" value={data.counts.missing} detail="All missing reports" icon={<Search size={18} />} /></a>
      <a className="review-metric-link" href="#cases/found"><Metric label="Found-person reports" value={data.counts.found} detail="All found reports" icon={<Users size={18} />} /></a>
      <a className="review-metric-link" href="#cases/new"><Metric label="New potential connections" value={fresh} detail="Unread and pending" icon={<Link2 size={18} />} /></a>
      <a className="review-metric-link" href="#cases/pending"><Metric label="Pending reviews" value={data.pending} detail="Awaiting a decision" icon={<Inbox size={18} />} /></a>
      <a className="review-metric-link" href="#cases/resolved"><Metric label="Resolved cases" value={data.counts.by_status.Resolved} detail="Administrative status" icon={<CheckCircle2 size={18} />} /></a>
    </div>
  </>
}

export function PrivatePreview({ report, operatorKey, label, thumbnail = false }: {
  report: Pick<ReportPreview, 'id' | 'has_photo'>; operatorKey: string; label: string; thumbnail?: boolean
}) {
  const [photo, setPhoto] = useState('')
  const [failure, setFailure] = useState(false)
  useEffect(() => {
    setPhoto(''); setFailure(false)
    if (!report.has_photo) return
    const controller = new AbortController()
    let url: string | undefined
    casePhoto(operatorKey, report.id, controller.signal, thumbnail).then(blob => {
      if (controller.signal.aborted) return
      url = URL.createObjectURL(blob)
      setPhoto(url)
    }).catch(() => { if (!controller.signal.aborted) setFailure(true) })
    return () => { controller.abort(); if (url) URL.revokeObjectURL(url) }
  }, [operatorKey, report.id, report.has_photo, thumbnail])
  return <div className="review-photo">
    {photo && !failure ? <img src={photo} alt={'Private photograph for the ' + label.toLowerCase() + ' report'} onError={() => setFailure(true)} />
      : <div className="review-photo-placeholder"><ImageOff size={28} />
        <p>{failure ? 'Photo unavailable' : report.has_photo ? 'Loading private photo…' : 'No photo supplied'}</p></div>}
  </div>
}

function ReportSide({ report, label, operatorKey }: { report: ReportPreview; label: 'Missing' | 'Found'; operatorKey: string }) {
  return <section className="review-side" aria-label={label + ' report'}>
    <div className="review-side-label"><span className={'review-tag review-tag-' + label.toLowerCase()}>{label}</span>
      <span className="review-case-id">{report.id}</span></div>
    <PrivatePreview report={report} operatorKey={operatorKey} label={label} />
    <dl className="review-facts">
      <div><dt>Approximate age</dt><dd>{report.age} years</dd></div>
      <div><dt>{label === 'Missing' ? 'Last known location' : 'Found location'}</dt><dd>{report.location}</dd></div>
      <div><dt>{label === 'Missing' ? 'Last seen' : 'Found on'}</dt><dd>{readable(report.occurred)}</dd></div>
      <div><dt>Clothing</dt><dd>{report.clothing || 'Unspecified'}</dd></div>
    </dl>
  </section>
}

type DialogState = { alert: ReviewerAlert; action: 'approve' | 'dismiss' | 'details' }

function ConnectionCard({ alert, operatorKey, open }: {
  alert: ReviewerAlert; operatorKey: string; open: (state: DialogState) => void
}) {
  return <article className="review-connection" aria-labelledby={'connection-' + alert.id}>
    <header className="review-card-header">
      <div><div className="review-card-heading"><h3 id={'connection-' + alert.id}>Potential Case Connection</h3>
        <NotificationBadge count={alert.read_at ? 0 : 1} /></div>
        <p>Discovered <time dateTime={alert.created_at}>{readable(alert.created_at)}</time></p></div>
      <span className={'case-badge ' + (alert.pending ? 'case-under-review' : 'case-resolved')}>
        {alert.pending ? 'Pending review' : alert.decision === 'Potentially Related' ? 'Approved for investigation' : alert.decision ?? 'Closed'}
      </span>
    </header>
    <div className="review-pair">
      <ReportSide report={alert.missing} label="Missing" operatorKey={operatorKey} />
      <ReportSide report={alert.found} label="Found" operatorKey={operatorKey} />
    </div>
    <div className="review-evidence">
      <section><h4>Why these reports were suggested</h4>
        {alert.reasons.length > 0 ? <ul>{alert.reasons.map(reason => <li key={reason}>{reason}</li>)}</ul> : <p>The original details are no longer comparable.</p>}
      </section>
      <section><h4>Differences to verify</h4>
        {alert.conflicts.length > 0 ? <ul className="review-conflicts">{alert.conflicts.map(conflict => <li key={conflict}>{conflict}</li>)}</ul>
          : <p>No conflicts flagged by the structured checks.</p>}
      </section>
    </div>
    <p className="review-photo-note">This suggestion uses report details. Photos are displayed for human inspection.</p>
    <div className="actions review-card-actions">
      {alert.pending && <>
        <button type="button" className="button primary" onClick={() => open({alert, action: 'approve'})}><CheckCircle2 size={17} /> Approve Further Investigation &amp; Notify</button>
        <button type="button" className="button secondary" onClick={() => open({alert, action: 'dismiss'})}>Dismiss Connection</button>
      </>}
      <button type="button" className="button secondary" onClick={() => open({alert, action: 'details'})}>View Full Details <ArrowUpRight size={16} /></button>
    </div>
  </article>
}

export function ReviewDialog({ title, children, close, busy }: { title: string; children: ReactNode; close: () => void; busy?: boolean }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => { dialog.current?.showModal() }, [])
  return <dialog ref={dialog} className="review-dialog" aria-labelledby="review-dialog-title" onCancel={event => {event.preventDefault(); if (!busy) close()}}>
    <div className="review-dialog-heading"><h2 id="review-dialog-title">{title}</h2>
      <button type="button" className="icon-button" aria-label="Close dialog" disabled={busy} onClick={close}><X size={18} /></button>
    </div>
    {children}
  </dialog>
}

function FullDetails({ alert, operatorKey, close }: { alert: ReviewerAlert; operatorKey: string; close: () => void }) {
  const [records, setRecords] = useState<CaseDetail[]>()
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    Promise.all([alert.missing.id, alert.found.id].map(id => caseRequest<CaseDetail>(operatorKey, '/' + id, {signal: controller.signal})))
      .then(records => { if (!controller.signal.aborted) setRecords(records) })
      .catch(error => { if (!controller.signal.aborted) setError(message(error)) })
    return () => controller.abort()
  }, [alert, operatorKey])
  return <ReviewDialog title="Full report details" close={close}>
    {error ? <ErrorBox text={error} /> : !records ? <Pending>Loading both reports…</Pending> : <div className="review-detail-pair">
      {records.map(record => <section key={record.id} className="case-comparison-column">
        <h3>{record.kind === 'missing' ? 'Missing report' : 'Found report'}</h3>
        <p className="micro">{record.id} · {record.status}</p>
        <dl className="review-facts">
          {record.name && <div><dt>Name</dt><dd>{record.name}</dd></div>}
          <div><dt>Submitted</dt><dd>{readable(record.created_at)}</dd></div>
          <div><dt>Relevant date</dt><dd>{readable(record.occurred)}</dd></div>
          <div><dt>Location</dt><dd>{record.location}</dd></div>
          <div><dt>Approximate age</dt><dd>{record.age} years</dd></div>
          <div><dt>Clothing</dt><dd>{record.clothing || 'Unspecified'}</dd></div>
          <div><dt>Distinguishing details</dt><dd>{record.distinguishing || 'None recorded'}</dd></div>
          <div><dt>Additional notes</dt><dd>{record.notes || 'None recorded'}</dd></div>
        </dl>
        <a href={'#case/' + record.id} className="text-link" onClick={close}>Open individual report <ArrowUpRight size={15} /></a>
      </section>)}
    </div>}
  </ReviewDialog>
}

function ConfirmDecision({ state, operatorKey, close, saved }: {
  state: DialogState
  operatorKey: string
  close: () => void
  saved: (text: string) => void
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const approving = state.action === 'approve'
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const note = String(new FormData(event.currentTarget).get('note') ?? '').trim()
    if (approving && !note) { setError('Enter a review note before approving.'); return }
    setBusy(true); setError('')
    try {
      await caseRequest(operatorKey, '/' + state.alert.missing.id + '/links', {
        method: 'POST', body: JSON.stringify({
          related_id: state.alert.found.id, decision: approving ? 'Potentially Related' : 'Dismissed',
          note: note || 'The reviewer dismissed this connection from the dashboard.', mark_read: true,
        }),
      })
      saved(approving ? 'Review approved. Both reporters were notified in FindKin, and two simulated SMS entries are recorded.'
        : 'Connection dismissed. The decision is recorded in Reviewed connections.')
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  return <ReviewDialog title={approving ? 'Approve further investigation?' : 'Dismiss this connection?'} close={close} busy={busy}>
    <p className="review-dialog-copy">{approving ? 'Both reporters will receive private in-app updates. The SMS outbox records a simulation. No real messages are sent.'
      : 'This moves the pair to Reviewed connections without creating reporter notices.'}</p>
    <form className="query-form" onSubmit={submit}>
      <label className="field">Review note {approving && <span className="required-marker">Required</span>}
        <textarea name="note" required={approving} disabled={busy} maxLength={1000} rows={3} autoFocus /></label>
      {error && <ErrorBox text={error} />}
      <div className="actions"><button type="submit" className="button primary" disabled={busy}>
        {busy ? 'Saving…' : approving ? 'Confirm Approval & Notify' : 'Confirm Dismissal'}</button>
        <button type="button" className="button secondary" onClick={close} disabled={busy}>Cancel</button></div>
    </form>
  </ReviewDialog>
}

export function ReviewerDashboard({ operatorKey, data, error, reload, directory, connectionView }: {
  operatorKey: string
  data?: MonitorSnapshot
  error: string
  reload: () => void
  directory: ReactNode
  connectionView?: 'new' | 'pending'
}) {
  const [section, setSection] = useState<'pending' | 'reviewed'>('pending')
  const [dialog, setDialog] = useState<DialogState>()
  const [feedback, setFeedback] = useState('')
  const [directoryOpen, setDirectoryOpen] = useState(false)
  const [problem, setProblem] = useState('')
  async function open(state: DialogState) {
    setFeedback(''); setProblem(''); setDialog(state)
    if (state.action === 'details' && !state.alert.read_at) {
      try {
        await caseRequest(operatorKey, '/monitor/notifications/' + state.alert.id + '/read', { method: 'POST' })
        reload()
      } catch (error) { setProblem(message(error)) }
    }
  }
  if (!data) return error ? <ErrorBox text={error} retry={reload} /> : <Pending>Loading the case-review dashboard…</Pending>
  const activeSection = connectionView ? 'pending' : section
  const cards = data.notifications.filter(item =>
    item.pending === (activeSection === 'pending') && (connectionView !== 'new' || !item.read_at),
  )
  return <>
    {connectionView ? <a className="text-link" href="#cases"><ArrowLeft size={16} /> Back to Dashboard</a> : <MetricsSummary data={data} />}
    {error && <ErrorBox text={error} retry={reload} />}
    {problem && <ErrorBox text={problem} />}
    <div aria-live="polite">{feedback && <div className="notice accepted" role="status"><CheckCircle2 size={18} />{feedback}</div>}</div>
    <section className="review-connections" aria-labelledby="review-connections-heading">
      <div className="review-section-heading"><div><h2 id="review-connections-heading">{connectionView === 'new' ? 'New potential connections' : connectionView === 'pending' ? 'Pending reviews' : 'Potential connections'} <NotificationBadge count={connectionView ? 0 : data.unread} /></h2>
        <p>Compare reports and decide which leads need further investigation.</p></div><Bell size={23} aria-hidden="true" /></div>
      {!connectionView && <div className="tabs" aria-label="Connection status">
        <button type="button" aria-pressed={section === 'pending'} onClick={() => setSection('pending')}>Pending reviews ({data.pending})</button>
        <button type="button" aria-pressed={section === 'reviewed'} onClick={() => setSection('reviewed')}>Reviewed connections ({data.notifications.length - data.pending})</button>
      </div>}
      {connectionView === 'new' && <p className="micro" role="status">{cards.length} unread connections awaiting review</p>}
      {!cards.length && <div className="empty"><Inbox size={28} /><strong>{section === 'pending' ? 'You’re all caught up' : 'No reviewed connections yet'}</strong>
        <p>{section === 'pending' ? 'New potential connections will appear here automatically.' : 'Approved and dismissed connections will appear here.'}</p></div>}
      {cards.map(alert => <ConnectionCard key={alert.id} alert={alert} operatorKey={operatorKey} open={state => void open(state)} />)}
    </section>
    {!connectionView && <><details className="panel disclosure review-secondary"><summary>Simulated SMS outbox <span className="micro"> · {data.sms_outbox.length} entries</span></summary>
      <p className="micro">Classroom simulation. No real SMS is sent.</p>
      {!data.sms_outbox.length && <p className="micro">Entries appear after a reviewer approves a connection.</p>}
      <ol className="case-list">{data.sms_outbox.map(entry => <li className="case-notice-row" key={entry.id}>
        <div><strong>{entry.case_id}</strong><p className="micro">{entry.status} · {readable(entry.created_at)}</p><p>{entry.message}</p></div>
      </li>)}</ol>
    </details>
    <details className="panel disclosure review-secondary" onToggle={event => setDirectoryOpen(event.currentTarget.open)}>
      <summary>Case directory</summary>{directoryOpen && directory}
    </details></>}
    {dialog?.action === 'details' ? <FullDetails key={dialog.alert.id} alert={dialog.alert} operatorKey={operatorKey} close={() => setDialog(undefined)} />
      : dialog && <ConfirmDecision key={dialog.alert.id + dialog.action} state={dialog} operatorKey={operatorKey} close={() => setDialog(undefined)}
        saved={text => {setDialog(undefined); setFeedback(text); reload()}} />}
  </>
}
