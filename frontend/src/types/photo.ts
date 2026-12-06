export type RequiredView = 'front' | 'rightOblique' | 'leftOblique'
export type ProfileView = 'rightProfile' | 'leftProfile'
export type PhotoView = RequiredView | ProfileView
export type MediaKind = 'photo' | 'video'
export type AnalysisStatus = 'waiting' | 'active' | 'unavailable'

export type QualityCriterion = 'angle' | 'face' | 'resolutionAndLight' | 'blurAndLight'
export type QualityResult =
  | { status: 'waiting' | 'analyzing' | 'success' }
  | { status: 'failure'; message?: string }
export type QualityReport = Record<QualityCriterion, QualityResult>

export type ModelInput = {
  photos: Record<RequiredView, File>
  optional: { rightProfile: File | null; leftProfile: File | null; video: File | null }
}
