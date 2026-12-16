import { useEffect, useRef, useState, type FormEvent } from 'react'
import { ArrowLeft, ArrowRight, Bell, ClipboardList, LockKeyhole, MapPin, Search, ShieldAlert, Upload } from 'lucide-react'
import { casePhoto, caseRequest, statuses, type CaseBrief, type CaseDetail, type CaseDirectory, type CaseLinks, type CaseStatus, type Decision, type Kind, type Receipt } from './case-api'
import { message } from './api'
import { ErrorBox, Heading, Note, Panel, Pending } from './components'
import { CaseComparison } from './case-comparison'
import { NotificationBadge, PrivatePreview, ReviewDialog, ReviewerDashboard, useMonitor } from './case-notifications'
import './cases.css'
import './review-directory.css'

const uploadLimit = 4 * 1024 * 1024

function useCaseData<T>(key: string, path: string) {
  const [data, setData] = useState<T>()
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    setData(undefined)
    setError('')
    caseRequest<T>(key, path, { signal: controller.signal }).then(value => {
      if (!controller.signal.aborted) setData(value)
    }).catch(error => {
      if (!controller.signal.aborted) setError(message(error))
    })
    return () => controller.abort()
  }, [key, path, attempt])
  return { data, error, retry: () => setAttempt(value => value + 1) }
}

function time(value: string) {
  if (value.length === 10) return new Date(value + 'T12:00:00').toLocaleDateString()
  return new Date(value).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })
}

function caseTitle(record: CaseBrief) {
  return record.name ?? 'Found-person report'
}

function StatusTag({ status }: { status: CaseStatus | Decision }) {
  return <span className={'case-badge case-' + status.toLowerCase().replaceAll(' ', '-')}>{status}</span>
}

function ProtectedUnlock({ onUnlock }: { onUnlock: (key: string) => void }) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const key = String(new FormData(event.currentTarget).get('operator-key')).trim()
    setBusy(true); setError('')
    try {
      await caseRequest(key, '/access')
      onUnlock(key)
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  return <Panel title="Unlock the case workspace" note="The local operator key is required to review reports in protected mode." className="case-unlock">
    <form className="query-form" onSubmit={submit} autoComplete="off">
      <label className="field">Operator key<input name="operator-key" type="password" required maxLength={120} autoComplete="off" /></label>
      {error && <ErrorBox text={error} />}
      <button className="button primary" disabled={busy}><LockKeyhole size={17} />{busy ? 'Unlocking…' : 'Unlock workspace'}</button>
      <details className="disclosure result-details"><summary>Where is my operator key?</summary>
        <p>The local server creates an operator.key file in the FindKin case workspace. The README shows how to open it on this device. Treat it like a password.</p>
      </details>
    </form>
  </Panel>
}

function Unlock({ onUnlock }: { onUnlock: (key: string) => void }) {
  const config = useCaseData<{ demo_reviewer: boolean }>('', '/config')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  async function enter() {
    setBusy(true); setError('')
    try {
      const result = await caseRequest<{ reviewer_token: string }>('', '/demo/enter', { method: 'POST' })
      onUnlock(result.reviewer_token)
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  if (config.error) return <ErrorBox text={config.error} retry={config.retry} />
  if (!config.data) return <Pending>Checking reviewer mode…</Pending>
  if (!config.data.demo_reviewer) return <ProtectedUnlock onUnlock={onUnlock} />
  return <Panel title="Demo Reviewer Mode" note="This localhost workspace uses fictional reports and synthetic attachments." className="case-unlock">
    {error && <ErrorBox text={error} />}
    <button className="button primary" disabled={busy} onClick={enter}><LockKeyhole size={17} />{busy ? 'Opening…' : 'Enter Reviewer Workspace'}</button>
  </Panel>
}

function Required() {
  return <span className="required-marker">Required</span>
}

function dataImage(file: File) {
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onerror = () => reject(new Error('This attachment could not be read.'))
    reader.onload = () => resolve(String(reader.result).split(',', 2)[1])
    reader.readAsDataURL(file)
  })
}

function localTimestamp(value: string) {
  const signed = -new Date(value).getTimezoneOffset()
  const absolute = Math.abs(signed)
  const pad = (number: number) => String(number).padStart(2, '0')
  return value + ':00' + (signed >= 0 ? '+' : '-') + pad(Math.floor(absolute / 60)) + ':' + pad(absolute % 60)
}

export function PublicReport({ kind, onSaved }: { kind: Kind; onSaved: (receipt: Receipt) => void }) {
  const config = useCaseData<{ demo_reviewer: boolean }>('', '/config')
  const form = useRef<HTMLFormElement>(null)
  const [dragging, setDragging] = useState(false)
  const [file, setFile] = useState<File>()
  const [preview, setPreview] = useState('')
  const [attachmentError, setAttachmentError] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (!file) { setPreview(''); return }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  function choose(photo?: File) {
    setAttachmentError(''); setFile(undefined)
    if (!photo || busy) return
    if (!/\.(png|jpe?g)$/i.test(photo.name) || (photo.type && !['image/png', 'image/jpeg'].includes(photo.type))) {
      setAttachmentError('Choose a JPEG or PNG attachment.'); return
    }
    if (!photo.size || photo.size > uploadLimit) {
      setAttachmentError('Choose a nonempty image no larger than 4 MiB.'); return
    }
    setFile(photo)
  }
  function clearPhoto() {
    choose()
    if (input.current) input.current.value = ''
  }
  function loadExample() {
    if (!form.current) return
    const missing = kind === 'missing'
    const values = { name: 'Fictional Avery Linden', age: '24',
      occurred: missing ? '2024-03-07' : '2024-03-08T15:30',
      location: 'Cedarbridge Library Courtyard', clothing: 'Mint jacket and tan trousers',
      distinguishing: 'Orange scarf with silver stripes', notes: 'Fictional classroom exercise.',
      contact: 'classroom-reporter@example.test' }
    for (const [name, value] of Object.entries(values)) {
      const field = form.current.elements.namedItem(name)
      if (field instanceof HTMLInputElement || field instanceof HTMLTextAreaElement) field.value = value
    }
    const canvas = document.createElement('canvas')
    canvas.width = 160; canvas.height = 120
    const context = canvas.getContext('2d')
    if (!context) return
    context.fillStyle = missing ? '#b5ddc4' : '#85b6a7'; context.fillRect(0, 0, 160, 120)
    context.fillStyle = '#284f46'; context.fillRect(33, 77, 94, 43)
    context.fillStyle = '#e8c4a4'; context.beginPath(); context.arc(80, 55, 24, 0, 2 * Math.PI); context.fill()
    context.fillStyle = '#c46d36'; context.fillRect(45, 78, 70, 12)
    const png = canvas.toDataURL('image/png').split(',')[1]
    choose(new File([Uint8Array.from(atob(png), char => char.charCodeAt(0))], 'synthetic-classroom-attachment.png', { type: 'image/png' }))
  }
  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    const text = (name: string) => String(data.get(name) ?? '').trim()
    if (attachmentError) return
    setBusy(true); setError('')
    try {
      const created = await caseRequest<Receipt>('', '', { method: 'POST', body: JSON.stringify({
        kind, name: kind === 'missing' ? text('name') : null,
        occurred: kind === 'missing' ? text('occurred') : localTimestamp(text('occurred')),
        age: Number(text('age')), location: text('location'), clothing: text('clothing'),
        distinguishing: text('distinguishing'), notes: text('notes'), contact: text('contact'),
        consent: data.has('consent'), photo_base64: file ? await dataImage(file) : null,
      }) })
      onSaved(created)
      location.hash = 'report-received'
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  const missing = kind === 'missing'
  return <>
    <Heading title={missing ? 'Someone Is Missing' : 'I Found Someone'} description="Share the details of a fictional report for local human review." />
    <Note title="Use fictional reports">Use fictional names, places and contacts. Attach only synthetic or authorized images. The case workspace is a local learning tool. It does not notify responders or verify a person’s identity.</Note>
    <Panel title={missing ? 'About the missing person' : 'About the person you found'} note="Required fields are marked. You receive a case ID and a private tracking token after submission.">
      <form ref={form} className="case-form" onSubmit={submit} aria-busy={busy} autoComplete="off">
        <fieldset disabled={busy}>
          {config.data?.demo_reviewer && <div className="case-example"><button type="button" className="button secondary" onClick={loadExample}>Load fictional example</button><p className="micro">Includes a synthetic attachment. Review the details and confirm consent before submitting.</p></div>}
          <div className="case-fields">
            {missing && <label className="field">Name or demonstration name <Required /><input name="name" required maxLength={100} /></label>}
            <label className="field">Approximate age <Required /><input name="age" type="number" inputMode="numeric" min={0} max={120} required /></label>
            <label className="field">{missing ? 'Date last seen' : 'Date and time found'} <Required /><input name="occurred" type={missing ? 'date' : 'datetime-local'} required /></label>
            <label className="field">{missing ? 'Last known location' : 'Location found'} <Required /><input list="case-location-options" name="location" placeholder="For example, Willow Community Park" minLength={2} maxLength={160} required /></label>
            {config.data?.demo_reviewer && <datalist id="case-location-options"><option>Cedarbridge Library Courtyard</option><option>Willow Community Park</option><option>Oakridge Transit Hall</option></datalist>}
            <label className="field">Clothing description<textarea name="clothing" rows={2} maxLength={500} /></label>
            <label className="field">Distinguishing details<textarea name="distinguishing" rows={2} maxLength={500} /></label>
            <label className="field case-full">Additional notes<textarea name="notes" rows={3} maxLength={2000} placeholder="Only details needed to review this fictional report" /></label>
            <div className={'case-attachment case-full ' + (dragging ? 'dragging' : '')}
              onDragOver={event => { event.preventDefault(); if (!busy) setDragging(true) }}
              onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false) }}
              onDrop={event => { event.preventDefault(); setDragging(false); if (!busy) choose(event.dataTransfer.files[0]) }}>
              <input ref={input} type="file" className="sr-only" tabIndex={-1} aria-label="Authorized photograph" accept=".jpg,.jpeg,.png" onChange={event => choose(event.target.files?.[0])} />
              <strong>Authorized photograph (optional)</strong>
              {!preview && <button type="button" className="case-drop-button" onClick={() => input.current?.click()}><Upload size={19} /> Drop a photo here or choose a file</button>}
              <p className="micro">JPEG or PNG up to 4 MiB. Reviewers open attachments privately.</p>
              {attachmentError && <ErrorBox text={attachmentError} />}
              {preview && <img className="case-photo" src={preview} alt="Optional attachment preview" onError={() => setAttachmentError('The preview could not be decoded. Remove this attachment.')} />}
              {(file || attachmentError) && <div className="actions"><button type="button" className="button secondary" onClick={clearPhoto}>Remove attachment</button>
                <button type="button" className="button secondary" onClick={() => input.current?.click()}>Choose another photo</button></div>}
            </div>
            <label className="field case-full">Reporter contact <Required /> <span className="micro">Visible only through the restricted contact control</span><input name="contact" placeholder="reporter@example.test" minLength={3} maxLength={220} required /></label>
            <label className="case-check case-full"><input type="checkbox" name="consent" required /> <span>I confirm this is a fictional demonstration report and I am authorized to use any attached photo. <Required /></span></label>
          </div>
        </fieldset>
        {error && <ErrorBox text={error} />}
        {busy && <Pending>Submitting the report…</Pending>}
        <div className="actions"><button className="button primary" disabled={busy || Boolean(attachmentError)}><ClipboardList size={17} />{busy ? 'Submitting…' : 'Submit report'}</button>
          <a className="button secondary" href="#home">Return to Home</a></div>
      </form>
    </Panel>
  </>
}

type DirectoryView = Kind | 'resolved'
const directoryTitles = { missing: 'Missing-person reports', found: 'Found-person reports', resolved: 'Resolved cases' }

function ReportDirectoryCard({ record, operatorKey, view, onDelete }: {
  record: CaseDirectory['items'][number]
  operatorKey: string
  view?: DirectoryView
  onDelete: () => void
}) {
  const date = new Date(record.created_at).toLocaleDateString([], { dateStyle: 'medium', timeZone: 'UTC' })
  const detailLink = '#case/' + record.id + (view ? '?from=' + view : '')
  return <tr className="directory-card">
    <td><div className="directory-identity">
      <div className="directory-thumbnail"><PrivatePreview report={record} operatorKey={operatorKey} label={record.kind} thumbnail /></div>
      <div><strong>{caseTitle(record)}</strong><p className="review-case-id">{record.id}</p></div>
    </div></td>
    <td data-label="Type">{record.kind === 'found' ? 'Found' : 'Missing'}</td>
    <td data-label="Approx. age">{record.age}</td>
    <td data-label="Location">{record.location}</td>
    <td data-label="Submitted"><time dateTime={record.created_at}>{date}</time></td>
    <td data-label="Status"><StatusTag status={record.status} /></td>
    <td><div className="directory-card-actions">
      <a className="button secondary" href={detailLink} aria-label={'View details for ' + record.id}>View Details</a>
      <button type="button" className="button secondary" onClick={onDelete} aria-label={'Delete report ' + record.id}>Delete</button>
    </div></td>
  </tr>
}

function DeleteDirectoryReport({ operatorKey, record, close, saved }: {
  operatorKey: string; record: CaseBrief; close: () => void; saved: () => void
}) {
  const [confirmation, setConfirmation] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function remove(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (confirmation !== record.id) return
    setBusy(true); setError('')
    try {
      await caseRequest(operatorKey, '/' + record.id, { method: 'DELETE', body: JSON.stringify({ confirmation }) })
      saved()
    } catch (error) { setError(message(error)); setBusy(false) }
  }
  return <ReviewDialog title="Delete this report?" close={close} busy={busy}>
    <p className="review-dialog-copy">This permanently removes the report and its attachment, contact, links and tracking history. Enter <strong>{record.id}</strong> to confirm.</p>
    <form className="query-form" onSubmit={remove}>
      <label className="field">Confirm case ID<input value={confirmation} disabled={busy} required autoFocus onChange={event => setConfirmation(event.target.value)} /></label>
      {error && <ErrorBox text={error} />}
      <div className="actions">
        <button type="submit" className="button case-danger" disabled={busy || confirmation !== record.id}>{busy ? 'Deleting…' : 'Delete permanently'}</button>
        <button type="button" className="button secondary" disabled={busy} onClick={close}>Cancel</button>
      </div>
    </form>
  </ReviewDialog>
}

function Directory({ operatorKey, view, onChange }: {
  operatorKey: string; view?: DirectoryView; onChange: () => void
}) {
  const [kind, setKind] = useState('')
  const [status, setStatus] = useState('')
  const [query, setQuery] = useState('')
  const [from, setFrom] = useState('')
  const [to, setTo] = useState('')
  const [page, setPage] = useState(1)
  const [deleting, setDeleting] = useState<CaseBrief>()
  const [notice, setNotice] = useState('')
  const selectedKind = view === 'missing' || view === 'found' ? view : kind
  const selectedStatus = view === 'resolved' ? 'Resolved' : status
  const invalidDates = Boolean(from && to && from > to)
  const params = new URLSearchParams({ page: String(page) })
  if (selectedKind) params.set('kind', selectedKind)
  if (selectedStatus) params.set('status', selectedStatus)
  if (query.trim()) params.set('q', query.trim())
  if (from && !invalidDates) params.set('submitted_from', from)
  if (to && !invalidDates) params.set('submitted_to', to)
  const result = useCaseData<CaseDirectory>(operatorKey, '?' + params.toString())
  function saved() {
    if (result.data && page > 1 && result.data.items.length === 1) setPage(page - 1)
    else result.retry()
    setNotice('Report deleted.')
    setDeleting(undefined)
    onChange()
  }
  function clear() {
    setKind(''); setStatus(''); setQuery(''); setFrom(''); setTo(''); setPage(1)
  }
  const filtered = Boolean(kind || status || query.trim() || from || to)
  return <>
    {view && <div className="actions"><a className="text-link" href="#cases"><ArrowLeft size={16} /> Back to Dashboard</a></div>}
    {notice && <p className="notice accepted" role="status">{notice}</p>}
    <Panel title={view ? 'Reports' : 'Search case records'} note="Browse all submitted reports, including reports without connections.">
      <div className="directory-filters">
        <label className="field">Search reports<input type="search" placeholder="Case ID, name or location" maxLength={100} value={query} onChange={event => { setPage(1); setQuery(event.target.value) }} /></label>
        {(!view || view === 'resolved') && <label className="field">Report type<select value={kind} onChange={event => { setPage(1); setKind(event.target.value) }}><option value="">All reports</option><option value="found">Found</option><option value="missing">Missing</option></select></label>}
        {view !== 'resolved' && <label className="field">Status<select value={status} onChange={event => { setPage(1); setStatus(event.target.value) }}><option value="">All statuses</option>{statuses.map(value => <option key={value}>{value}</option>)}</select></label>}
        <label className="field">Submitted from (UTC)<input type="date" value={from} max={to || undefined} onChange={event => { setPage(1); setFrom(event.target.value) }} /></label>
        <label className="field">Submitted through (UTC)<input type="date" value={to} min={from || undefined} onChange={event => { setPage(1); setTo(event.target.value) }} /></label>
      </div>
      {filtered && <div className="actions"><button type="button" className="button secondary" onClick={clear}>Clear filters</button></div>}
      {invalidDates ? <ErrorBox text="Choose an end date on or after the start date." /> :
        result.error ? <ErrorBox text={result.error} retry={result.retry} /> : !result.data ? <Pending>Loading private reports…</Pending> : <>
          <p className="micro" role="status">{result.data.matched} matching {result.data.matched === 1 ? 'report' : 'reports'}</p>
          {result.data.items.length ? <div className="table-wrap directory-table-wrap"><table className="directory-table">
            <caption className="sr-only">{view ? directoryTitles[view] : 'Case reports'}</caption>
            <thead><tr>{['Report', 'Type', 'Approx. age', 'Location', 'Submitted', 'Status', 'Actions'].map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
            <tbody className="directory-list">{result.data.items.map(record =>
            <ReportDirectoryCard key={record.id} record={record} operatorKey={operatorKey} view={view} onDelete={() => { setNotice(''); setDeleting(record) }} />)}</tbody></table></div>
            : <div className="empty"><Search size={23} /><strong>{filtered ? 'No reports match these filters' : 'No reports here yet'}</strong>
              <p>{filtered ? 'Clear or adjust your filters to see more reports.' : view === 'resolved' ? 'Reports appear here when their status is set to Resolved.' : 'Submitted reports appear here automatically.'}</p></div>}
          {(page > 1 || result.data.matched > result.data.page_size) && <div className="actions">
            <button type="button" className="button secondary" disabled={page === 1} onClick={() => setPage(page - 1)}>Previous page</button>
            <span>Page {page}</span>
            <button type="button" className="button secondary" disabled={page * result.data.page_size >= result.data.matched} onClick={() => setPage(page + 1)}>Next page</button>
          </div>}
        </>}
    </Panel>
    {deleting && <DeleteDirectoryReport operatorKey={operatorKey} record={deleting} close={() => setDeleting(undefined)} saved={saved} />}
  </>
}

function LinkReview({ link, submit }: {
  link: CaseBrief
  submit: (decision: Decision, note: string) => Promise<void>
}) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    setBusy(true); setError('')
    try { await submit(data.get('decision') as Decision, String(data.get('note')).trim()) }
    catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  return <details className="disclosure result-details">
    <summary>Record review of {link.id}</summary>
    <form className="query-form" onSubmit={run}>
      <label className="field">Review decision<select name="decision" required defaultValue=""><option value="" disabled>Select a decision</option><option value="Potentially Related">Confirm further investigation and notify reporters</option><option>Dismissed</option></select></label>
      <p className="micro">A confirmation adds a private notification for each reporter and a simulated SMS entry. No real messages are sent.</p>
      <label className="field">Review rationale<textarea name="note" required maxLength={1000} rows={2} /></label>
      {error && <ErrorBox text={error} />}
      <button className="button primary" disabled={busy}>{busy ? 'Saving review…' : 'Save link review'}</button>
    </form>
  </details>
}

function CaseReview({ operatorKey, id, back }: { operatorKey: string; id: string; back?: DirectoryView }) {
  const detail = useCaseData<CaseDetail>(operatorKey, '/' + id)
  const links = useCaseData<CaseLinks>(operatorKey, '/' + id + '/links')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [contact, setContact] = useState('')
  const [showPhoto, setShowPhoto] = useState(false)
  const [image, setImage] = useState('')
  const [statusMessage, setStatusMessage] = useState('')
  const [confirmation, setConfirmation] = useState('')
  useEffect(() => {
    if (!showPhoto) { setImage(''); return }
    const controller = new AbortController()
    let url: string | undefined
    casePhoto(operatorKey, id, controller.signal).then(blob => {
      if (!controller.signal.aborted) {
        url = URL.createObjectURL(blob)
        setImage(url)
      }
    }).catch(error => {
      if (!controller.signal.aborted) { setError(message(error)); setShowPhoto(false) }
    })
    return () => {
      controller.abort()
      if (url) URL.revokeObjectURL(url)
    }
  }, [operatorKey, id, showPhoto])
  async function update(path: string, method: string, payload: object, success: string) {
    setBusy(true); setError(''); setStatusMessage('')
    try {
      await caseRequest(operatorKey, '/' + id + path, { method, body: JSON.stringify(payload) })
      if (method === 'DELETE') { location.hash = 'cases'; return }
      setStatusMessage(success)
      detail.retry()
      links.retry()
    } catch (error) { setError(message(error)) }
    finally { setBusy(false) }
  }
  async function showContact() {
    setError('')
    if (contact) { setContact(''); return }
    try { setContact((await caseRequest<{ contact: string }>(operatorKey, '/' + id + '/contact')).contact) }
    catch (error) { setError(message(error)) }
  }
  const record = detail.data
  return <>
    <div className="actions"><a className="text-link" href={back ? '#cases/' + back : '#cases'}><ArrowLeft size={16} /> {back ? 'Back to ' + directoryTitles[back].toLowerCase() : 'Back to reviewer dashboard'}</a></div>
    {error && <ErrorBox text={error} />}
    {statusMessage && <div className="notice accepted" role="status">{statusMessage}</div>}
    {detail.error ? <ErrorBox text={detail.error} retry={detail.retry} /> : !record ? <Pending>Loading case details…</Pending> : <>
      <Panel title={caseTitle(record)} note={record.id}>
        <div className="case-detail-status"><StatusTag status={record.status} /><span className="micro">Created {time(record.created_at)}</span></div>
        <dl className="case-facts">
          <div><dt>{record.kind === 'found' ? 'Found date and time' : 'Date last seen'}</dt><dd>{time(record.occurred)}</dd></div>
          <div><dt>Location</dt><dd>{record.location}</dd></div>
          <div><dt>Approximate age</dt><dd>{record.age}</dd></div>
          <div><dt>Clothing</dt><dd>{record.clothing || 'None recorded'}</dd></div>
          <div><dt>Distinguishing details</dt><dd>{record.distinguishing || 'None recorded'}</dd></div>
          <div><dt>Additional notes</dt><dd>{record.notes || 'None recorded'}</dd></div>
        </dl>
        <div className="actions">
          <button type="button" className="button secondary" aria-expanded={Boolean(contact)} onClick={showContact}><LockKeyhole size={15} />{contact ? 'Hide restricted contact' : 'Show restricted contact'}</button>
          {record.has_photo && <button type="button" className="button secondary" aria-expanded={showPhoto} onClick={() => setShowPhoto(value => !value)}>{showPhoto ? 'Hide private photo' : 'Show private photo'}</button>}
        </div>
        {contact && <p className="case-private" role="status"><strong>Restricted reporter contact</strong><br />{contact}</p>}
        {showPhoto && (image ? <img className="case-photo" src={image} alt="Authorized private case attachment" /> : <Pending>Loading private attachment…</Pending>)}
      </Panel>
      <div className="split">
        <Panel title="Update status">
          <form className="query-form" onSubmit={event => {
            event.preventDefault()
            const value = new FormData(event.currentTarget).get('status') as CaseStatus
            void update('/status', 'PATCH', { status: value }, 'Status saved.')
          }}>
            <label className="field">Case status<select name="status" key={record.status} defaultValue={record.status}>{statuses.map(value => <option key={value}>{value}</option>)}</select></label>
            <button className="button primary" disabled={busy}>Save status</button>
            <p className="micro">Resolved and Closed are administrative tracking labels. They do not verify a person’s identity or a reunification.</p>
          </form>
        </Panel>
        <Panel title="Add review note">
          <form className="query-form" onSubmit={event => {
            event.preventDefault()
            const note = String(new FormData(event.currentTarget).get('note')).trim()
            void update('/notes', 'POST', { note }, 'Review note saved.')
          }}>
            <label className="field">Review note<textarea name="note" required maxLength={1000} rows={2} /></label>
            <button className="button primary" disabled={busy}>Save review note</button>
          </form>
        </Panel>
      </div>
      <Panel title="Potential case links" note="Compare location, dates, approximate ages and recorded descriptions. Use the information as a lead for human review.">
        {links.error ? <ErrorBox text={links.error} retry={links.retry} /> : !links.data ? <Pending>Comparing structured report details…</Pending> : <>
          {!links.data.suggestions.length && !links.data.reviewed.length && <div className="empty"><Search size={23} /><strong>No related records to review</strong><p>Suggestions are updated when new fictional reports are saved.</p></div>}
          <div className="case-link-list">
            {links.data.suggestions.map(link => <section className="case-link" key={link.case.id}>
              <a className="text-link" href={'#case/' + link.case.id}>{link.case.id} · {caseTitle(link.case)} <ArrowRight size={15} /></a>
              <ul>{link.reasons.map(reason => <li key={reason}>{reason}</li>)}</ul>
              {link.concern && <div className="notice rejected"><ShieldAlert size={16} /><p>{link.concern}</p></div>}
              <CaseComparison operatorKey={operatorKey} current={record} otherId={link.case.id} />
              <LinkReview link={link.case} submit={async (decision, note) => {
                await caseRequest(operatorKey, '/' + id + '/links', { method: 'POST', body: JSON.stringify({ related_id: link.case.id, decision, note }) })
                setStatusMessage('Link review saved. Review decisions do not establish identity.')
                detail.retry(); links.retry()
              }} />
            </section>)}
            {links.data.reviewed.map(link => <section className="case-link" key={link.case.id}>
              <div className="case-detail-status"><a className="text-link" href={'#case/' + link.case.id}>{link.case.id} · {caseTitle(link.case)} <ArrowRight size={15} /></a>
                <StatusTag status={link.decision} /></div>
              <p className="case-note">{link.note}</p><p className="micro">Reviewed {time(link.updated_at)}</p>
              <CaseComparison operatorKey={operatorKey} current={record} otherId={link.case.id} />
            </section>)}
          </div>
        </>}
      </Panel>
      <Panel title="Case tracking">
        <ol className="case-history">{record.tracking.map((row, index) => <li key={index}><small>{time(row.created_at)}</small><strong>{row.event}</strong><p>{row.message}</p></li>)}</ol>
      </Panel>
      <details className="panel disclosure">
        <summary>Delete this case</summary>
        <form className="query-form" onSubmit={event => {
          event.preventDefault()
          void update('', 'DELETE', { confirmation }, 'Case deleted.')
        }}>
          <p>Deletion removes this report, attachment, contact and case links from the local workspace. Enter {record.id} to confirm.</p>
          <label className="field">Confirm case ID<input required value={confirmation} onChange={event => setConfirmation(event.target.value)} /></label>
          <button className="button case-danger" disabled={busy || confirmation !== record.id}>Delete case permanently</button>
        </form>
      </details>
    </>}
  </>
}

export function CaseWorkspace({ operatorKey, setKey, route }: {
  operatorKey: string
  setKey: (key: string) => void
  route: string
}) {
  const monitor = useMonitor(operatorKey)
  const [path, search] = route.slice(1).split('?')
  const id = path.startsWith('case/') ? path.slice(5) : undefined
  const view = path.split('/')[1]
  const directoryView = !id && (view === 'missing' || view === 'found' || view === 'resolved') ? view : undefined
  const connectionView = !id && (view === 'new' || view === 'pending') ? view : undefined
  const from = new URLSearchParams(search).get('from')
  const back = from === 'missing' || from === 'found' || from === 'resolved' ? from : undefined
  const title = !operatorKey ? 'Reviewer workspace' : id ? 'Case details' : directoryView ? directoryTitles[directoryView] : 'Reviewer workspace'
  return <>
    <Heading title={title} description="Review potential connections, inspect reports and follow up."
      action={operatorKey ? <button className="button secondary case-lock" onClick={() => setKey('')}><LockKeyhole size={16} /> Leave reviewer workspace</button> : undefined} />
    {!operatorKey ? <Unlock onUnlock={setKey} /> : id ? <>
      <div className="case-notification-bar"><a className="button secondary" href="#cases"><Bell size={17} /> Reviewer dashboard <NotificationBadge count={monitor.data?.unread ?? 0} /></a></div>
      <CaseReview key={id} operatorKey={operatorKey} id={id} back={back} />
    </> : directoryView ? <Directory key={directoryView} operatorKey={operatorKey} view={directoryView} onChange={monitor.reload} />
      : <ReviewerDashboard key={connectionView ?? 'dashboard'} operatorKey={operatorKey} {...monitor} connectionView={connectionView}
          directory={<Directory operatorKey={operatorKey} onChange={monitor.reload} />} />}
  </>
}
