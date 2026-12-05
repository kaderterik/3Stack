import { useEffect, useMemo, useState } from 'react'
import type { SimulationService } from '../services/simulationService'
import type { HeadModel } from '../types/reconstruction'
import type { ComparisonData, DeformationConfig, ModelEditJob, NoseParameters, SimulationSession } from '../types/simulation'
import { sameParameters, zeroParameters } from './useEditHistory'

const pollingDelay = 1000

export function useNoseSimulation(
  session: SimulationSession | null,
  values: NoseParameters,
  committed: NoseParameters,
  service?: SimulationService,
  saved?: ComparisonData | null,
) {
  const model = session?.originalModel
  const metadata = model?.simulation
  const modelId = metadata?.modelId
  const id = session?.id
  const persisted = saved?.sessionId === id ? saved : undefined
  const [remoteConfig, setRemoteConfig] = useState<{ id: string; config?: DeformationConfig; failed?: true }>()
  const [result, setResult] = useState<{ id: string; parameters: NoseParameters; job: ModelEditJob }>()

  useEffect(() => {
    if (!id || session?.demo || !modelId || metadata?.deformation || persisted?.configuration || !service?.getConfiguration) return
    const controller = new AbortController()
    const { signal } = controller
    service.getConfiguration(modelId, signal)
      .then((config) => { if (!signal.aborted) setRemoteConfig({ id, config }) })
      .catch(() => { if (!signal.aborted) setRemoteConfig({ id, failed: true }) })
    return () => controller.abort()
  }, [id, modelId, metadata?.deformation, persisted?.configuration, service, session?.demo])

  const config = metadata?.deformation ?? persisted?.configuration ?? (remoteConfig?.id === id ? remoteConfig?.config : undefined)
  const calibrated = Number.isFinite(config?.millimetersPerUnit) && (config?.millimetersPerUnit ?? 0) > 0
  const relative = !session?.demo && config?.method.kind === 'relative'
  const remote = !session?.demo && calibrated && config?.method.kind === 'remote' && Boolean(modelId && service)
  const settled = sameParameters(values, committed)
  const needsEdit = !sameParameters(committed, zeroParameters)
  const active = remote && settled && needsEdit
  const cached = useMemo<ModelEditJob | undefined>(() => {
    if (persisted?.editKind !== 'remote' || !sameParameters(persisted.requestedParameters ?? persisted.parameters, committed)) return undefined
    return { status: 'completed', model: persisted.editedModel, version: persisted.version, parameters: persisted.parameters }
  }, [committed, persisted])
  const job = result?.id === id && result?.parameters === committed ? result?.job : cached
  const needsRequest = active && job?.status !== 'completed' && job?.status !== 'failed'

  useEffect(() => {
    if (!needsRequest || !id || !service || !modelId) return
    const controller = new AbortController()
    const { signal } = controller
    let timer: ReturnType<typeof setTimeout>

    async function poll(previous?: ModelEditJob) {
      if (signal.aborted || !service || !modelId || !id) return
      try {
        const job = previous && (previous.status === 'queued' || previous.status === 'processing')
          ? await service.getEdit(previous.jobId, signal)
          : await service.startEdit({ modelId, parameters: committed }, signal)
        if (signal.aborted) return
        setResult({ id, parameters: committed, job })
        if (job.status === 'queued' || job.status === 'processing') {
          timer = setTimeout(() => void poll(job), pollingDelay)
        }
      } catch {
        if (!signal.aborted) setResult({ id, parameters: committed, job: { status: 'failed', error: 'Model güncellenemedi.' } })
      }
    }

    timer = setTimeout(() => void poll(), 0)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [needsRequest, committed, id, modelId, service])

  const completed = remote && needsEdit && job?.status === 'completed' ? job : undefined
  const invalidOutput = completed && (!completed.model.url || completed.model.url === model?.url)
  const updated = invalidOutput ? undefined : completed
  const editedModel: HeadModel | undefined = useMemo(() => {
    if (!model) return undefined
    return updated
      ? {
        ...updated.model,
        simulation: {
          ...metadata,
          ...updated.model.simulation,
          deformation: updated.configuration ?? updated.model.simulation?.deformation ?? config,
        },
      }
      : { ...model, simulation: { ...metadata, deformation: config } }
  }, [updated, model, metadata, config])
  const error = invalidOutput ? 'Düzenleme servisi ayrı bir model çıktısı vermedi.'
    : remote && job?.status === 'failed' ? job.error ?? 'Model güncellenemedi.'
    : remoteConfig?.id === id && remoteConfig?.failed ? 'Düzenleme ayarları alınamadı.' : undefined

  return {
    config,
    calibrated,
    relative,
    remote,
    editedModel,
    updated: Boolean(updated),
    version: updated?.version,
    appliedParameters: updated?.parameters ?? committed,
    updating: Boolean(needsRequest),
    error,
  }
}
