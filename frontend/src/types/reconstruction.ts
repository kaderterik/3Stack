import type { ModelInput, ProfileView } from './photo'
import type { ModelSimulationMetadata } from './simulation'
import type { FacePhoto } from '../services/facePhoto'
import type { FlameFit } from '../services/flameClient'

export type ReconstructionStatus = 'idle' | 'queued' | 'processing' | 'completed' | 'failed'
export type ReconstructionStage = 'face' | 'nose' | 'texture'
export type StageStatus = 'pending' | 'processing' | 'completed' | 'failed'
export type ReconstructionEngine = 'flame' | 'basic'

/** Coordinates are in the original glTF scene space, before viewport scaling. */
export type FaceLandmark = readonly [x: number, y: number, z: number]

export type HeadModel = {
  url: string
  resolution?: string
  coverage?: 'estimated-head'
  hairStatus?: 'estimated' | 'no-reliable-visible-hair' | 'geometry-rejected' | 'estimation-failed'
  engine?: ReconstructionEngine
  landmarks?: readonly FaceLandmark[]
  simulation?: ModelSimulationMetadata
}

export type ReconstructionJob = {
  status: ReconstructionStatus
  method?: 'local'
  jobId?: string
  progress?: number
  activeStage?: ReconstructionStage
  /** Local start time on the performance.now() clock. */
  startedAt?: number
  elapsedSeconds?: number
  estimatedRemainingSeconds?: number
  matchedLandmarks?: number
  faceStatus?: StageStatus
  noseStatus?: StageStatus
  textureProgress?: number
  model?: HeadModel
  intermediateModel?: HeadModel
  flameDraft?: { fit: FlameFit; photos: readonly FacePhoto[] }
  usedProfiles?: readonly ProfileView[]
  profileWarnings?: string[]
  device?: { name: string; cpu?: string; gpu?: string }
  serviceStatus?: 'active' | 'waiting' | 'unavailable'
  analysisImages?: { face?: string; nose?: string; refinement?: string }
  error?: string
}

export type ReconstructionRequest = {
  id: string
  input: ModelInput
}

export type ServerReconstructionJob = ReconstructionJob & { jobId: string }
