import { Mesh, type Object3D } from 'three'
import type { MorphBinding, MorphBindings, NoseParameter, NoseParameters } from '../types/simulation'

type Target = {
  influences: number[]
  index: number
  baseline: number
  samples: MorphBinding['samples']
}

function validSamples(samples: MorphBinding['samples']) {
  return samples.length >= 2
    && samples.some(({ value, weight }) => value === 0 && weight === 0)
    && samples.every(({ value, weight }, i) =>
      Number.isFinite(value) && Number.isFinite(weight) && (i === 0 || value > samples[i - 1].value))
}

function interpolate(samples: MorphBinding['samples'], value: number) {
  const upper = samples.findIndex((sample) => sample.value >= value)
  if (upper < 0) return samples[samples.length - 1].weight
  if (upper === 0) return samples[0].weight
  const a = samples[upper - 1]
  const b = samples[upper]
  return a.weight + (b.weight - a.weight) * ((value - a.value) / (b.value - a.value))
}

/** The root must be an independent scene instance with its own influence arrays. */
export function createMorphAdapter(root: Object3D, bindings?: MorphBindings) {
  const meshes: Mesh[] = []
  root.traverse((node) => { if (node instanceof Mesh) meshes.push(node) })
  const targets = new Map<NoseParameter, Target[]>()

  for (const [parameter, entries] of Object.entries(bindings ?? {}) as [NoseParameter, readonly MorphBinding[]][]) {
    const groups = entries.map(({ mesh, target, samples }) => {
      if (!validSamples(samples)) return []
      return meshes.flatMap((node) => {
        const index = node.morphTargetDictionary?.[target]
        const influences = node.morphTargetInfluences
        if ((mesh !== undefined && mesh !== node.name) || index === undefined || !influences || !Number.isFinite(influences[index])) return []
        return [{ influences, index, baseline: influences[index], samples }]
      })
    })
    if (groups.length && groups.every((group) => group.length > 0)) targets.set(parameter, groups.flat())
  }

  return {
    supported: [...targets.keys()],
    apply(parameters: NoseParameters) {
      for (const group of targets.values()) {
        for (const { influences, index, baseline } of group) influences[index] = baseline
      }
      for (const [parameter, group] of targets) {
        for (const { influences, index, samples } of group) {
          influences[index] += interpolate(samples, parameters[parameter])
        }
      }
    },
  }
}
