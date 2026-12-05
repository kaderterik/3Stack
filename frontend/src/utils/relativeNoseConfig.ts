import type { FaceLandmark } from '../types/reconstruction'
import type { DeformationConfig, NoseParameter, RelativeNoseLandmarks } from '../types/simulation'

export const relativeNoseParameters = [
  'noseLength', 'tipProjection', 'tipRotation', 'bridgeHeight', 'noseWidth', 'alarWidth',
] as const satisfies readonly NoseParameter[]

export function relativeNoseConfig(points: readonly FaceLandmark[], indices: readonly number[]): DeformationConfig | undefined {
  const get = (index: number) => points[indices.indexOf(index)]
  const landmarks: RelativeNoseLandmarks = {
    bridge: get(168), dorsum: get(195), tip: get(4), base: get(2), leftAla: get(98), rightAla: get(327),
  }
  if (!Object.values(landmarks).every((point) => point?.length === 3 && point.every(Number.isFinite))) return undefined
  const parameters = Object.fromEntries(relativeNoseParameters.map((name) => [name, { min: -1, max: 1, step: .05 }]))
  return { parameters, method: { kind: 'relative', landmarks } }
}
