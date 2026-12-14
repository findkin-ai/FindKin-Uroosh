import { useEffect, useState, type FormEvent } from 'react'
import { ArrowRight, CheckCircle2, ClipboardCopy, Home, Search } from 'lucide-react'
import { message } from './api'
import { caseRequest, type Receipt, type TrackedReport } from './case-api'
import { NotificationBadge } from './case-notifications'
import { ErrorBox, Heading, Note, Panel } from './components'

function ReferenceValue({ label, value, onCopy }: { label: string; value: string; onCopy: () => void }) {
  const id = 'receipt-' + label.toLowerCase().replaceAll(' ', '-')
  return <div className="field reference-value"><label htmlFor={id}>{label}</label><span>
    <input id={id} readOnly value={value} onFocus={event => event.currentTarget.select()} />
    <button type="button" className="button secondary" aria-label={'Copy ' + label.toLowerCase()} onClick={onCopy}><ClipboardCopy size={16} /> Copy</button>
  </span></div>
}

export function CaseReceipt({ receipt }: { receipt?: Receipt }) {
  const [feedback, setFeedback] = useState('')
  async function copy(label: string, value: string) {
    try {
      await navigator.clipboard.writeText(value)
      setFeedback(label + ' copied.')
    } catch {
      setFeedback('Select the value and use your keyboard to copy it.')
    }
  }
  return <>
    <Heading title={receipt ? 'Your report was saved' : 'Report confirmation'}
      description={receipt ? 'Keep your case reference and private tracking token together.' : 'Use your saved case ID and tracking token to view your report status.'} />
    <Panel title={receipt ? 'Your private tracking details' : 'Track an existing report'} className="case-unlock">
      {receipt && <div className="case-receipt">
        <div className="notice accepted"><CheckCircle2 size={20} /><p>Case status is <strong>{receipt.status}</strong>. A reviewer can inspect the report in the local workspace.</p></div>
        <ReferenceValue label="Case ID" value={receipt.id} onCopy={() => void copy('Case ID', receipt.id)} />
        <ReferenceValue label="Private tracking token" value={receipt.tracking_token} onCopy={() => void copy('Tracking token', receipt.tracking_token)} />
        <p className="micro">Save both values before leaving or refreshing this page. The workspace cannot recover a lost tracking token.</p>
        {feedback && <p className="micro" role="status">{feedback}</p>}
      </div>}
      <div className="actions"><a className="button primary" href="#track"><Search size={17} /> Track My Report <ArrowRight size={16} /></a>
        <a className="button secondary" href="#home"><Home size={16} /> Return to Home</a></div>
    </Panel>
  </>
}

export function TrackReport({ receipt }: { receipt?: Receipt }) {
  const [result, setResult] = useState<TrackedReport>()
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [credentials, setCredentials] = useState<{ case_id: string; token: string }>()
  const [reading, setReading] = useState<number>()
  const [noticeError, setNoticeError] = useState('')
  useEffect(() => {
    if (!credentials || reading !== undefined) return
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    function schedule() { timer = setTimeout(refresh, 5000) }
    async function refresh() {
      try {
        const next = await caseRequest<TrackedReport>('', '/track', {
          method: 'POST', body: JSON.stringify(credentials), signal: controller.signal,
        })
        if (!controller.signal.aborted) setResult(next)
      } catch (error) {
        if (!controller.signal.aborted) {
          setResult(undefined); setCredentials(undefined); setError(message(error))
        }
      } finally {
        if (!controller.signal.aborted) schedule()
      }
    }
    schedule()
    return () => { controller.abort(); clearTimeout(timer) }
  }, [credentials, reading])
  async function track(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    const values = {
      case_id: String(data.get('case-id')).trim().toUpperCase(),
      token: String(data.get('tracking-token')).trim(),
    }
    setResult(undefined); setCredentials(undefined); setError(''); setNoticeError(''); setBusy(true)
    try {
      setResult(await caseRequest<TrackedReport>('', '/track', { method: 'POST', body: JSON.stringify(values) }))
      setCredentials(values)
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  async function markRead(id: number) {
    if (!credentials) return
    setReading(id); setNoticeError('')
    try {
      await caseRequest('', '/track/notifications/' + id + '/read', {
        method: 'POST', body: JSON.stringify(credentials),
      })
      setResult(await caseRequest<TrackedReport>('', '/track', {
        method: 'POST', body: JSON.stringify(credentials),
      }))
    } catch (error) { setNoticeError(message(error)) }
    finally { setReading(undefined) }
  }
  return <>
    <Heading title="Track My Report" description="Check the status of your own report using the two values issued at submission." />
    <Panel title="Enter your tracking details" className="case-unlock">
      <form className="query-form" onSubmit={track} autoComplete="off">
        <label className="field">Case ID <span className="required-marker">Required</span><input name="case-id" defaultValue={receipt?.id} required maxLength={19} placeholder="FK-…" /></label>
        <label className="field">Private tracking token <span className="required-marker">Required</span><input name="tracking-token" type="password" defaultValue={receipt?.tracking_token} required maxLength={43} autoComplete="off" /></label>
        {error && <ErrorBox text={error} />}
        <button className="button primary" disabled={busy || reading !== undefined}><Search size={17} />{busy ? 'Checking status…' : 'Check report status'}</button>
      </form>
    </Panel>
    {result && <>
      <Panel title={'Report ' + result.id} note={result.kind === 'found' ? 'Found-person report' : 'Missing-person report'}>
        <p role="status"><strong>Current status: {result.status}</strong></p>
        <ol className="case-history">{result.status_history.map((row, index) => <li key={index}>
          <small>{new Date(row.at).toLocaleString()}</small><strong>{row.event}</strong><p>{row.summary}</p>
        </li>)}</ol>
      </Panel>
      <Panel title="Report notifications" note="Reviewer-approved updates for your report. This inbox refreshes automatically while open.">
        <div role="status">{result.unread_notifications} unread <NotificationBadge count={result.unread_notifications} /></div>
        {noticeError && <ErrorBox text={noticeError} />}
        {!result.notifications.length && <p className="micro">No reviewer-approved notifications yet.</p>}
        <ol className="case-list">{result.notifications.map(notice => <li className="case-notice-row" key={notice.id}>
          <div><p>{notice.message}</p><p className="micro">{new Date(notice.created_at).toLocaleString()}</p></div>
          {!notice.read_at && <button className="button secondary" disabled={reading !== undefined} onClick={() => void markRead(notice.id)}>Mark as read</button>}
        </li>)}</ol>
      </Panel>
    </>}
    <Note title="Private tracking">Tracking shows report status and reviewer-approved notifications. Contact details, photographs and reviewer notes stay in the reviewer workspace.</Note>
  </>
}
