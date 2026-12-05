import type { AnalysisStatus, QualityReport, RequiredView } from '../types/photo'

export interface PhotoApi {
  getAnalysisStatus(signal: AbortSignal): Promise<AnalysisStatus>
  analyzePhoto?(photo: File, view: RequiredView, signal: AbortSignal): Promise<QualityReport>
}

export const photoApi: PhotoApi = {
  async getAnalysisStatus() {
    return 'waiting'
  },
}
