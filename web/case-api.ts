export const statuses = ['Open', 'Under Review', 'Potentially Related', 'Resolved', 'Closed'] as const
export type CaseStatus = typeof statuses[number]
export type Kind = 'found' | 'missing'
export type Decision = 'Potentially Related' | 'Dismissed'

export interface CaseBrief {
  id: string
  kind: Kind
  name: string | null
  occurred: string
  age: number
  location: string
  status: CaseStatus
  updated_at: string
  has_photo: boolean
}
export interface CaseDetail extends CaseBrief {
  clothing: string
  distinguishing: string
  notes: string
  consent: boolean
  created_at: string
  tracking: { event: string; message: string; created_at: string }[]
}
export interface CaseDirectory {
  items: (CaseBrief & { created_at: string })[]
  counts: { found: number; missing: number; by_status: Record<CaseStatus, number> }
  matched: number
  page: number
  page_size: number
}
export interface Suggestion {
  case: CaseBrief
  reasons: string[]
  concern: string | null
}
export interface ReviewedLink {
  case: CaseBrief
  decision: Decision
  note: string
  updated_at: string
}
export interface Receipt { id: string; kind: Kind; status: CaseStatus; tracking_token: string }
export interface TrackedReport {
  id: string
  kind: Kind
  status: CaseStatus
  created_at: string
  status_history: { event: string; at: string; summary: string }[]
  notifications: { id: number; message: string; created_at: string; read_at: string | null }[]
  unread_notifications: number
}
export interface CaseLinks { suggestions: Suggestion[]; reviewed: ReviewedLink[] }

async function caseResponse(key: string, path: string, options: RequestInit = {}) {
  const headers = new Headers(options.headers)
  if (key) headers.set('Authorization', 'Bearer ' + key)
  if (options.body) headers.set('Content-Type', 'application/json')
  let response: Response
  try {
    response = await fetch('/api/cases' + path, { ...options, headers })
  } catch (error) {
    if (options.signal?.aborted) throw error
    throw new Error('The local case service could not be reached.')
  }
  if (!response.ok) {
    const error = await response.json().catch(() => null)
    throw new Error(typeof error?.detail === 'string' ? error.detail : 'The case workspace could not complete that request.')
  }
  return response
}

export async function caseRequest<T>(key: string, path: string, options?: RequestInit): Promise<T> {
  const response = await caseResponse(key, path, options)
  if (response.status === 204) return undefined as T
  return await response.json()
}

export async function casePhoto(key: string, id: string, signal: AbortSignal, thumbnail = false) {
  const response = await caseResponse(key, '/' + id + '/photo' + (thumbnail ? '?thumbnail=true' : ''), { signal })
  return response.blob()
}
