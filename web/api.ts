export type Reference = { row: number; id: string; image: string }
export type Example = { id: string; image: string }
export type Gallery = { references: Reference[]; examples: Example[]; role: string }
export type Candidate = Reference & { score: number }
export type SearchResult = { candidates: Candidate[]; cutoff: number; above_cutoff: boolean; latency_ms: number }
export type Attribution = { reference: Reference; score: number; original: string; heatmap: string; overlay: string; has_signal: boolean }
export type Robustness = { clean: SearchResult; altered: SearchResult; preview: string; expected: string }
export type Health = { ready: boolean; evidence_ready: boolean; runtime: string; model: string }
export type Model = { name: string; checkpoint: string; seed: number; epoch: number; input: number; embedding: number; parameters: number; cutoff: number; reference_images: number; reference_identities: number; training_images: number; training_identities: number }
export type Evidence = {
  final: {
    retrieval: { rank1_accuracy: number; recall_at_5: number; recall_at_10: number; mean_average_precision: number }
    acceptance: { unknown_accepts: number; unknown_count: number; unknown_far: number; unknown_far_upper95_one_sided: number; correct_known_accepts: number; known_count: number; known_wrong_accepts: number; known_rejections: number; accepted_precision: number }
    calibration: { brier: number; constant_validation_prevalence_brier: number; ece: number }
    candidate_discrimination: { auroc: number; ap: number }
  }
  history: { epoch: number; train_loss: number; val_rank1: number; val_map: number; val_retrieval_nll_scale16: number }[]
  ablation: { model: string; rank1_mean: number; rank1_sd: number; map_mean: number }[]
  validation: { model: string; seed: number; epoch: number; rank1_accuracy: number; mean_average_precision: number }[]
  exploratory: { model: string; rank1_accuracy: number; recall_at_5: number }[]
  comparison: { old_rank1: number; new_rank1: number; paired_identity_mean_improvement: number }
  reliability: Record<string, { brier: number; ece: number; bins: { mean_confidence: number; accuracy: number; count: number }[] }>
  efficiency: { model: string; logical_parameters: number; model_bytes: number; latency_ms: number; rank1_accuracy: number; unknown_far: number; dominated_by_model_bytes_latency_ms: string[] }[]
  stress: { condition: string; rank1_accuracy: number; unknown_far: number }[]
  shift: { model: string; clean: number; shifted: number; rejected: number }[]
}

export async function api<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch('/api' + path, options)
  } catch {
    throw new Error('The local service could not be reached. Check that FindKin is running and retry.')
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    throw new Error(typeof payload?.detail === 'string' ? payload.detail : 'The local service could not complete this request.')
  }
  return response.json()
}

export function message(error: unknown) {
  return error instanceof Error ? error.message : 'Something went wrong. Please retry.'
}

export const percent = (value: number) => (value * 100).toFixed(1) + '%'
export const count = (value: number) => value.toLocaleString('en-US')
