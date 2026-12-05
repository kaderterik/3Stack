import type { RequiredView } from './photo'
import type { FaceLandmark, HeadModel } from './reconstruction'
import type { ComparisonArtifacts } from './comparison'

export type NoseParameter = 'noseLength' | 'tipProjection' | 'tipRotation' | 'bridgeHeight' | 'noseWidth' | 'alarWidth'
export type NoseParameters = Record<NoseParameter, number>
export type ParameterRange = { min: number; max: number; step: number; unit?: string }
export type ParameterRanges = Partial<Record<NoseParameter, ParameterRange>>

type Axis = '+X' | '-X' | '+Y' | '-Y' | '+Z' | '-Z'
export type ModelCoordinates = { up: Axis; forward: Axis; target?: FaceLandmark }

export type MorphBinding = {
  mesh?: string
  target: string
  /** Backend-supplied parameter-to-weight deltas relative to the original mesh. */
  samples: readonly { value: number; weight: number }[]
}

export type MorphBindings = Partial<Record<NoseParameter, readonly MorphBinding[]>>

export type RelativeNoseLandmarks = Record<'bridge' | 'dorsum' | 'tip' | 'base' | 'leftAla' | 'rightAla', FaceLandmark>

export type DeformationConfig = {
  millimetersPerUnit?: number
  parameters: ParameterRanges
  method: { kind: 'morph'; bindings: MorphBindings } | { kind: 'remote' }
    | { kind: 'relative'; landmarks: RelativeNoseLandmarks }
}

export type ModelSimulationMetadata = {
  modelId?: string
  patientId?: string
  coordinates?: ModelCoordinates
  undersideImage?: string
  deformation?: DeformationConfig
  comparison?: ComparisonArtifacts
}

export type SimulationSession = {
  id: string
  patientId: string
  originalModel: HeadModel
  photos: Partial<Record<RequiredView, File>>
  demo?: boolean
}

export type ModelEdits = { originalModel: HeadModel; editedModel: HeadModel; parameters: NoseParameters }
export type ComparisonData = ModelEdits & {
  sessionId: string
  patientSessionId?: string
  patientId: string
  editKind: 'none' | 'morph' | 'remote' | 'relative'
  requestedParameters?: NoseParameters
  configuration?: DeformationConfig
  relativeFactor?: number
  version?: string
  demo?: boolean
}

export type ModelEditRequest = { modelId: string; parameters: NoseParameters }
export type ModelEditJob =
  | { status: 'queued' | 'processing'; jobId: string }
  | { status: 'completed'; model: HeadModel; version?: string; parameters?: NoseParameters; configuration?: DeformationConfig }
  | { status: 'failed'; error?: string }

export type CameraAngle = 'front' | 'rightOblique' | 'leftOblique' | 'rightProfile' | 'leftProfile' | 'underside'
export type CameraCommand = { id: number; action: CameraAngle | 'rear' | 'reset' | 'zoom' }
export type ViewMode = 'textured' | 'mesh' | 'wireframe'
