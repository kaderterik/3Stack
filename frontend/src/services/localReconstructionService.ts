import type { PhotoApi } from './api'
import type { ReconstructionService } from './reconstructionService'

export const localPhotoApi: PhotoApi = {
  async getAnalysisStatus() {
    return 'active'
  },
  async analyzePhoto(file, view, signal) {
    const { analyzeLocalPhoto } = await import('./facePhoto')
    signal.throwIfAborted()
    return analyzeLocalPhoto(file, view, signal)
  },
}

export const localReconstructionService: ReconstructionService = {
  async createJob(request, signal, onProgress) {
    const { generateFace } = await import('./generateFace')
    signal.throwIfAborted()
    return generateFace(request, signal, onProgress)
  },
  async getJob() {
    throw new Error('Yerel model işlemi ayrı bir sorgu gerektirmez.')
  },
}
