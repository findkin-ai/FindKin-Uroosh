import { useEffect, useState } from 'react'
import { casePhoto, caseRequest, type CaseDetail } from './case-api'
import { ErrorBox, Pending } from './components'
import { message } from './api'

function ComparisonPhoto({ operatorKey, record, visible }: {
  operatorKey: string; record: CaseDetail; visible: boolean
}) {
  const [photo, setPhoto] = useState('')
  const [error, setError] = useState('')
  useEffect(() => {
    setPhoto('')
    setError('')
    if (!visible || !record.has_photo) return
    const controller = new AbortController()
    let url: string | undefined
    casePhoto(operatorKey, record.id, controller.signal).then(blob => {
      if (!controller.signal.aborted) {
        url = URL.createObjectURL(blob)
        setPhoto(url)
      }
    }).catch(error => { if (!controller.signal.aborted) setError(message(error)) })
    return () => { controller.abort(); if (url) URL.revokeObjectURL(url) }
  }, [operatorKey, record.has_photo, record.id, visible])
  if (!visible) return null
  if (!record.has_photo) return <p className="micro">No attachment on this report.</p>
  if (error) return <ErrorBox text={error} />
  return photo ? <img className="case-photo" src={photo} alt={'Private attachment for ' + record.kind + ' report'} /> : <Pending>Loading attachment…</Pending>
}

function ComparisonBody({ operatorKey, current, otherId }: { operatorKey: string; current: CaseDetail; otherId: string }) {
  const [other, setOther] = useState<CaseDetail>()
  const [error, setError] = useState('')
  const [showPhotos, setShowPhotos] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    caseRequest<CaseDetail>(operatorKey, '/' + otherId, { signal: controller.signal }).then(other => {
      if (!controller.signal.aborted) setOther(other)
    }).catch(error => { if (!controller.signal.aborted) setError(message(error)) })
    return () => controller.abort()
  }, [operatorKey, otherId])
  if (error) return <ErrorBox text={error} />
  if (!other) return <Pending>Loading the other report…</Pending>
  const pair = current.kind === 'found' ? [current, other] : [other, current]
  return <>
    <div className="case-comparison-grid">
      {pair.map(record => <section key={record.id} className="case-comparison-column">
        <h3>{record.kind === 'found' ? 'Found report' : 'Missing report'}</h3>
        <p className="micro">{record.id} · {record.status}</p>
        {record.name && <p><strong>{record.name}</strong></p>}
        <dl>
          <dt>{record.kind === 'found' ? 'Found date and time' : 'Date last seen'}</dt>
          <dd>{record.occurred.length === 10 ? record.occurred : new Date(record.occurred).toLocaleString()}</dd>
          <dt>Location</dt><dd>{record.location}</dd>
          <dt>Approximate age</dt><dd>{record.age}</dd>
          <dt>Clothing</dt><dd>{record.clothing || 'None recorded'}</dd>
          <dt>Distinguishing details</dt><dd>{record.distinguishing || 'None recorded'}</dd>
        </dl>
        <ComparisonPhoto operatorKey={operatorKey} record={record} visible={showPhotos} />
      </section>)}
    </div>
    <button className="button secondary" type="button" aria-expanded={showPhotos} onClick={() => setShowPhotos(value => !value)}>{showPhotos ? 'Hide private attachments' : 'Inspect private attachments'}</button>
    <p className="micro">Compare manually. This workspace makes no biometric comparison.</p>
  </>
}

export function CaseComparison({ operatorKey, current, otherId }: { operatorKey: string; current: CaseDetail; otherId: string }) {
  const [open, setOpen] = useState(false)
  return <details className="disclosure result-details" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>Compare both reports</summary>
    {open && <ComparisonBody key={otherId} operatorKey={operatorKey} current={current} otherId={otherId} />}
  </details>
}
