import type { ReconstructionJob, ReconstructionRequest, ServerReconstructionJob } from '../types/reconstruction'

export interface ReconstructionService {
  createJob(
    request: ReconstructionRequest,
    signal: AbortSignal,
    onProgress?: (job: ReconstructionJob) => void,
  ): Promise<ServerReconstructionJob>
  getJob(jobId: string, signal: AbortSignal): Promise<ServerReconstructionJob>
}

type ServiceConfig = {
  generateUrl: string
  jobUrl: (jobId: string) => string
  encodeRequest: (request: ReconstructionRequest) => BodyInit
  decodeJob: (payload: unknown) => ServerReconstructionJob
}

export function createReconstructionService(config: ServiceConfig): ReconstructionService {
  async function request(url: string, options: RequestInit) {
    const response = await fetch(url, options)
    if (!response.ok) throw new Error(`Reconstruction request returned HTTP ${response.status}.`)
    return config.decodeJob(await response.json())
  }

  return {
    createJob: (input, signal) => request(config.generateUrl, {
      method: 'POST',
      body: config.encodeRequest(input),
      signal,
    }),
    getJob: (jobId, signal) => request(config.jobUrl(jobId), { signal }),
  }
}
