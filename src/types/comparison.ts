import type { FaceLandmark } from './reconstruction'

export type ComparisonMode = 'side' | 'curtain' | 'overlay' | 'difference'

export type ComparisonAlignment = {
  verified: true
  /** Column-major transform from the edited asset to original glTF units and axes. */
  editedToOriginal?: readonly number[]
}

export type SurfaceDifference = {
  verified: true
  /** Signed distance in original glTF units, indexed by the edited GLB mesh vertex. */
  meshes: readonly { mesh: string; values: readonly number[] }[]
}

export type ComparisonMeasurements = {
  verified: true
  /** Both endpoints are already registered in the original glTF scene space. */
  lines: readonly { label: string; start: FaceLandmark; end: FaceLandmark; view?: 'before' | 'after' }[]
}

export type ComparisonArtifacts = {
  alignment?: ComparisonAlignment
  difference?: SurfaceDifference
  measurements?: ComparisonMeasurements
}
