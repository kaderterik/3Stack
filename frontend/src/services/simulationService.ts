import type { DeformationConfig, ModelEditJob, ModelEditRequest } from '../types/simulation'

export interface SimulationService {
  getConfiguration?(modelId: string, signal: AbortSignal): Promise<DeformationConfig>
  /** Completed edits provide a separate, versioned asset URL. */
  startEdit(edit: ModelEditRequest, signal: AbortSignal): Promise<ModelEditJob>
  getEdit(jobId: string, signal: AbortSignal): Promise<ModelEditJob>
}

type ServiceConfig = {
  editUrl: (modelId: string) => string
  jobUrl: (jobId: string) => string
  decodeEdit: (payload: unknown) => ModelEditJob
  parameters?: { url: (modelId: string) => string; decode: (payload: unknown) => DeformationConfig }
}

export function createSimulationService({ editUrl, jobUrl, decodeEdit, parameters }: ServiceConfig): SimulationService {
  async function fetchJson(url: string, init: RequestInit): Promise<unknown> {
    const response = await fetch(url, init)
    if (!response.ok) throw new Error(`Simulation request returned HTTP ${response.status}.`)
    return response.json()
  }

  return {
    getConfiguration: parameters && (async (modelId, signal) => parameters.decode(await fetchJson(parameters.url(modelId), { signal }))),
    startEdit: async (edit, signal) => decodeEdit(await fetchJson(editUrl(edit.modelId), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(edit),
      signal,
    })),
    getEdit: async (jobId, signal) => decodeEdit(await fetchJson(jobUrl(jobId), { signal })),
  }
}
