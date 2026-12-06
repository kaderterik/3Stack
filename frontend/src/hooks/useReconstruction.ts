import { useEffect, useState } from 'react'
import type { ReconstructionService } from '../services/reconstructionService'
import type { ReconstructionJob, ReconstructionRequest } from '../types/reconstruction'

const idleJob: ReconstructionJob = { status: 'idle', serviceStatus: 'waiting' }
const queuedJob: ReconstructionJob = { status: 'queued', serviceStatus: 'waiting' }
const pollInterval = 1500

export function useReconstruction(request: ReconstructionRequest | null, service?: ReconstructionService) {
  const [snapshot, setSnapshot] = useState<{ requestId: string; job: ReconstructionJob }>()
  const requestId = request?.id

  useEffect(() => {
    if (!request || !service) return
    const controller = new AbortController()
    const { signal } = controller
    const startedAt = performance.now()
    const elapsed = () => (performance.now() - startedAt) / 1000
    let timer: ReturnType<typeof setTimeout>

    function publish(job: ReconstructionJob) {
      if (!signal.aborted && request) setSnapshot({ requestId: request.id, job: { ...job, startedAt } })
    }

    async function refresh(jobId?: string) {
      if (signal.aborted || !service || !request) return
      try {
        const job = jobId ? await service.getJob(jobId, signal) : await service.createJob(request, signal, publish)
        if (signal.aborted) return
        const finished = job.status === 'completed' || job.status === 'failed'
        publish(finished ? { ...job, elapsedSeconds: job.elapsedSeconds ?? elapsed() } : job)
        if (job.status === 'queued' || job.status === 'processing') {
          timer = setTimeout(() => void refresh(job.jobId), pollInterval)
        }
      } catch (error) {
        if (signal.aborted) return
        setSnapshot((previous) => ({
          requestId: request.id,
          job: {
            ...(previous?.requestId === request.id ? previous.job : queuedJob),
            status: 'failed',
            serviceStatus: 'unavailable',
            startedAt,
            elapsedSeconds: elapsed(),
            error: error instanceof Error ? error.message : 'Model oluşturma işlemi tamamlanamadı.',
          },
        }))
      }
    }

    // Let Strict Mode finish its effect replay before sending a job request.
    timer = setTimeout(() => {
      publish(queuedJob)
      void refresh()
    }, 0)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [request, service])

  if (!request || !service) return idleJob
  return snapshot && snapshot.requestId === requestId ? snapshot.job : queuedJob
}
