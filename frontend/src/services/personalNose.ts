import type { FaceLandmark } from '../types/reconstruction'
import { createNoseMeshSafety } from '../utils/noseMeshSafety'
import type { FlameFit } from './flameClient'

export const noseControls = {
  dorsumSide: 'Sırtın yatay eğriliği',
  tipSide: 'Ucun yatay konumu',
  humpHeight: 'Kemer yüksekliği',
  humpPosition: 'Kemer konumu',
  dorsumDepth: 'Sırt derinliği',
  tipDepth: 'Ucun çıkıntısı',
  ala98: 'Sol kanat',
  ala327: 'Sağ kanat',
  bridgeHeight: 'Köprü yüksekliği',
} as const

type Control = keyof typeof noseControls
export type NoseCorrection = Record<Control, number>
export const neutralCorrection: NoseCorrection = {
  dorsumSide: 0, tipSide: 0, humpHeight: 0, humpPosition: 0, dorsumDepth: 0,
  tipDepth: 0, ala98: 0, ala327: 0, bridgeHeight: 0,
}

export const fitPoints = {
  168: 'Köprü', 197: 'Üst sırt', 195: 'Kemer', 5: 'Alt sırt', 4: 'Uç', 98: 'Sol kanat', 327: 'Sağ kanat',
} as const

export type FitPoint = keyof typeof fitPoints
export type NoseMark = { id: FitPoint; view: number; x: number; y: number }
type Pixel = [number, number]
type EditableFit = FlameFit & { editing: NonNullable<FlameFit['editing']> }
const dot = (a: FaceLandmark, b: FaceLandmark) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const offset = (point: FaceLandmark, delta: FaceLandmark, factor = 1): FaceLandmark =>
  [point[0] + factor * delta[0], point[1] + factor * delta[1], point[2] + factor * delta[2]]

function bound(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value))
}

function ramp(value: number) {
  const t = bound(value, 0, 1)
  return t * t * (3 - 2 * t)
}

function bump(d: number) {
  return Math.max(0, 1 - d * d) ** 2
}

const controlsForPoint: Record<FitPoint, readonly Control[]> = {
  168: ['bridgeHeight'],
  197: ['dorsumSide', 'dorsumDepth', 'humpHeight', 'humpPosition'],
  195: ['dorsumSide', 'dorsumDepth', 'humpHeight', 'humpPosition'],
  5: ['dorsumSide', 'dorsumDepth', 'humpHeight', 'humpPosition'],
  4: ['tipSide', 'tipDepth'],
  98: ['ala98'],
  327: ['ala327'],
}

export function makePersonalNose(fit: EditableFit, aspects: readonly number[]) {
  const { positions, triangles, landmarks, sourceIndices, editing } = fit
  const point = (id: number) => landmarks[sourceIndices.indexOf(id)]
  const root = point(168)
  const crest = point(195)
  const tip = point(4)
  const base = point(2)
  const alae = [point(98), point(327)] as const
  const height = Math.max(root[1] - base[1], .035)
  const width = Math.max(Math.abs(alae[0][0] - alae[1][0]), .023)
  const center = (alae[0][0] + alae[1][0]) / 2
  const front = Math.min(alae[0][2], alae[1][2]) - .38 * height
  const sideSign = Math.sign(alae[0][0] - alae[1][0]) || -1

  const domain = positions.map(([x, y, z]) =>
    ramp((width * .96 - Math.abs(x - center)) / (width * .23))
    * ramp((y - base[1] + .18 * height) / (.18 * height))
    * ramp((root[1] + .22 * height - y) / (.22 * height))
    * ramp((z - front) / (.24 * height)))

  function localWeight(p: FaceLandmark, a: FaceLandmark, radii: FaceLandmark) {
    const x = (p[0] - a[0]) / radii[0], y = (p[1] - a[1]) / radii[1], z = (p[2] - a[2]) / radii[2]
    return Math.max(0, 1 - x * x - y * y - z * z) ** 2
  }

  const moves = positions.map((p, i) => {
    if (!domain[i]) return null
    const dorsal = ramp((p[1] - tip[1] - .06 * height) / (.15 * height))
      * ramp((root[1] - p[1] - .025 * height) / (.13 * height))
    const tipGuard = ramp((tip[1] + .22 * height - p[1]) / (.18 * height))
    return {
      ridge: dorsal * localWeight(p, crest, [width * .48, height * .58, height * .55]),
      tip: tipGuard * localWeight(p, tip, [width * .54, height * .37, height * .48]),
      root: localWeight(p, root, [width * .60, height * .40, height * .56]),
      left: localWeight(p, alae[0], [width * .40, height * .34, height * .45]),
      right: localWeight(p, alae[1], [width * .40, height * .34, height * .45]),
      y: (p[1] - crest[1]) / height,
      center: dorsal * bump((p[0] - crest[0]) / (width * .54)) * bump((p[2] - crest[2]) / (height * .50)),
    }
  })
  const excursion = Float64Array.from(positions.flatMap((_, i) => Array<number>(3).fill(domain[i] ? height * .24 : 0)))
  let meshSafe: ReturnType<typeof createNoseMeshSafety> | undefined

  function delta(i: number, v: NoseCorrection): FaceLandmark {
    const w = moves[i]
    if (!w) return [0, 0, 0]
    const factor = height * domain[i]
    return [
      factor * (.15 * v.dorsumSide * w.ridge + .14 * v.tipSide * w.tip
        + .10 * sideSign * (v.ala98 * w.left - v.ala327 * w.right)),
      factor * (.10 * v.humpPosition * w.ridge),
      factor * (.14 * v.humpHeight * w.center * bump((w.y - .13 * v.humpPosition) / .34)
        + .10 * v.dorsumDepth * w.ridge + .17 * v.tipDepth * w.tip + .12 * v.bridgeHeight * w.root),
    ].map((d) => bound(d, -factor * .24, factor * .24)) as [number, number, number]
  }

  function anchorDelta(i: number, deltas: (vertex: number) => FaceLandmark): FaceLandmark {
    const p = editing.anchorVertices[i].map(deltas)
    const weight = editing.anchorWeights[i]
    return [0, 1, 2].map((axis) => p[0][axis] * weight[0] + p[1][axis] * weight[1] + p[2][axis] * weight[2]) as [number, number, number]
  }

  function project(view: number, source: FaceLandmark, change: FaceLandmark): FaceLandmark {
    const [x, y, z] = source
    const [r0, r1, r2] = editing.rotations[view]
    const f = fit.metrics.focal[view], a = aspects[view]
    const depth = Math.max(.08, z - dot(r2, change))
    return [.5 + ((x - .5) * z + f * dot(r0, change)) / depth,
      .5 + ((y - .5) * z - f * dot(r1, change) / a) / depth, depth]
  }

  function projectAnchor(view: number, i: number, change: FaceLandmark): Pixel {
    const [x, y] = fit.anchorUV[view][i]
    const [a, b, c] = editing.anchorVertices[i]
    const depths: FaceLandmark = [fit.views[view][a][2], fit.views[view][b][2], fit.views[view][c][2]]
    const [u, v] = project(view, [x, y, dot(depths, editing.anchorWeights[i])], change)
    return [u, v]
  }

  function projectNeutral(view: number, point: FaceLandmark) {
    const camera = editing.cameraOffsets?.[view]
    if (!camera) return undefined
    const [r0, r1, r2] = editing.rotations[view]
    const scale = fit.metrics.focal[view] / Math.max(.08, camera[2] - dot(r2, point))
    return [.5 + (dot(r0, point) + camera[0]) * scale,
      .5 - (dot(r1, point) + camera[1]) * scale / aspects[view]] satisfies Pixel
  }

  function displayedAnchor(result: FlameFit, view: number, id: number) {
    const i = sourceIndices.indexOf(id)
    return projectNeutral(view, result.landmarks[i]) ?? result.anchorUV[view][i]
  }

  function visible(view: number, id: number) {
    const index = fit.metrics.quality.noseSourceIndices.indexOf(id)
    return Boolean(index >= 0 && fit.metrics.quality.noseVisibility[view]?.[index])
  }

  function evaluate(values: NoseCorrection) {
    if (Object.values(values).every((value) => value === 0)) return { result: fit, factor: 1 }
    const displacement = positions.map((_, i) => delta(i, values))
    meshSafe ??= createNoseMeshSafety(Float64Array.from(positions.flat()), triangles, excursion, height * .40)
    for (const factor of [1, .75, .5, .25, .125]) {
      const moved = (i: number): FaceLandmark => offset([0, 0, 0], displacement[i], factor)
      const vertices = positions.map((p, i) => offset(p, displacement[i], factor))
      if (!meshSafe(Float64Array.from(vertices.flat()))) continue
      const anchors = landmarks.map((p, i) => offset(p, anchorDelta(i, moved)))
      const result: EditableFit = {
        ...fit, positions: vertices, landmarks: anchors,
        views: fit.views.map((row, view) => row.map((p, i) => domain[i] ? project(view, p, moved(i)) : p)),
        anchorUV: fit.anchorUV.map((row, view) => row.map((p, i) => {
          const d = anchorDelta(i, moved)
          return d.some((x) => x !== 0) ? projectAnchor(view, i, d) : p
        })),
      }
      return { result, factor }
    }
    return { result: fit, factor: 0 }
  }

  function fitMarks(values: NoseCorrection, marks: readonly NoseMark[]) {
    const observed = marks.filter((mark) => visible(mark.view, mark.id) && Number.isFinite(mark.x + mark.y)
      && mark.x >= 0 && mark.x <= 1 && mark.y >= 0 && mark.y <= 1)
    const frontal = observed.filter((mark) => mark.view === 0)
    const yawSide = (view: number) => view === 0 ? 0 : Math.sign(editing.rotations[view]?.[0][2] ?? 0)
    const paired = observed.filter((mark) => mark.view > 0
      && yawSide(mark.view) !== 0
      && observed.some((other) => other.id === mark.id && yawSide(other.view) === -yawSide(mark.view)))
    if (!frontal.length && !paired.length) return null

    function residual(mark: NoseMark, shape: NoseCorrection, horizontal: boolean) {
      const i = sourceIndices.indexOf(mark.id)
      const d = anchorDelta(i, (vertex) => delta(vertex, shape))
      const [x, y] = projectNeutral(mark.view, offset(landmarks[i], d)) ?? projectAnchor(mark.view, i, d)
      return [mark.x - x, horizontal ? 0 : (mark.y - y) * aspects[mark.view]] as const
    }

    const controls = { ...values }
    for (let pass = 0; pass < 6; pass++) for (const key of Object.keys(noseControls) as Control[]) {
      const horizontal = key === 'dorsumSide' || key === 'tipSide' || key.startsWith('ala')
      const input = (horizontal ? frontal : paired).filter(({ id }) => controlsForPoint[id].includes(key))
      if (!input.length) continue
      // Opposing photo marks must both support a depth change. Keep the screen axes
      // independent so an oblique depth adjustment doesn't override frontal asymmetry.
      // Use the actual fitted camera directions so a single optional profile may
      // pair with a 45° view on the opposite side. A same-side pair cannot move depth.
      const groups = horizontal ? [input] : [input.filter(p => yawSide(p.view) < 0), input.filter(p => yawSide(p.view) > 0)]
      const step = controls[key] > .95 ? -.025 : .025
      const probe = { ...controls, [key]: controls[key] + step }
      const evidence = groups.map((group) => group.reduce((sum, mark) => {
        const [px, py] = residual(mark, controls, horizontal)
        const [qx, qy] = residual(mark, probe, horizontal)
        const dx = (px - qx) / step, dy = (py - qy) / step
        sum.target += px * dx + py * dy
        sum.sensitivity += dx * dx + dy * dy
        sum.error += px * px + py * py
        return sum
      }, { target: 0, sensitivity: 0, error: 0 }))
      const target = evidence[0].target
      if (!target || evidence.some(e => e.sensitivity < 1e-8 || e.target * target <= 0)) continue
      const change = Math.sign(target) * Math.min(...evidence.map(e => Math.abs(e.target) / (e.sensitivity + .000004)))
      for (const fraction of [.85, .4, .2]) {
        const candidate = { ...controls, [key]: bound(controls[key] + fraction * change, -1, 1) }
        if (groups.every((group, i) => group.reduce((sum, mark) => {
          const [x, y] = residual(mark, candidate, horizontal)
          return sum + x * x + y * y
        }, 0) <= evidence[i].error)) {
          controls[key] = candidate[key]
          break
        }
      }
    }
    return Object.keys(noseControls).some(key => values[key as Control] !== controls[key as Control]) ? controls : null
  }

  function projectionLines(result: FlameFit, view: number) {
    const output: Pixel[][] = []
    for (let i = 0; i < triangles.length; i += 3) {
      const a = triangles[i], b = triangles[i + 1], c = triangles[i + 2]
      if (!(domain[a] > .2 && domain[b] > .2 && domain[c] > .2)) continue
      const [p,q,r] = [a,b,c].map((j) => projectNeutral(view, result.positions[j]) ?? result.views[view][j])
      if ((q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0]) >= 0) continue
      output.push([p,q,r,p].map(([x,y]) => [x,y]))
    }
    return output
  }

  return { evaluate, fitMarks, visible, displayedAnchor, projectionLines }
}
