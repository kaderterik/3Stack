import { BufferGeometry, Float32BufferAttribute, Vector3, type Color } from 'three'
import { clamp, type ScalpSampler } from './cards'
import { rasterDepth, type HairObservation } from './observations'

const turn = 2 * Math.PI
const mix = (a: number, b: number, t: number) => a + (b - a) * t
function smooth(t: number) {
  const v = clamp(t, 0, 1)
  return v * v * (3 - 2 * v)
}

type Shape = {
  length: number
  spread: number
  ends: number
  forward: number
  fall: number
  width: number
}

type Guide = {
  side: -1 | 1
  center: Vector3
  root: Vector3
  chin: number
  scale: number
}

const sections = 12
const ring = 10
const tubeFaces = Array.from({ length: (sections - 1) * ring }, (_, i) => {
  const row = Math.floor(i / ring) * ring
  const next = row + (i + 1) % ring
  return [i, next, i + ring, next, next + ring, i + ring]
}).flat()

// The lower guide opens toward the shoulder independently on either side.
// Above the chin it stays close to the lateral root and clear of the face.
function section(guide: Guide, shape: Shape, t: number, out: Float64Array) {
  const { side, center, root, chin, scale } = guide
  const y = mix(root.y, chin - shape.length * scale, t)
  const below = (chin - y) / scale
  const aroundJaw = smooth((below + .054) / .110)
  const belowCollar = smooth((below - .015) / .145)
  const spread = mix(shape.spread, shape.ends, belowCollar)
  const forward = mix(shape.forward, shape.fall, belowCollar)
  const taper = 1 - .80 * smooth((t - .72) / .28)
  const opening = smooth(t / .39)
  out[0] = mix(root.x, center.x + side * spread * scale, aroundJaw)
  out[1] = y
  out[2] = mix(root.z, center.z + forward * scale, aroundJaw)
  out[3] = mix(.012, shape.width, opening) * scale * taper
  out[4] = mix(.008, shape.width * .72, opening) * scale * taper
}

function fitViews(views: HairObservation[], drape: BufferGeometry) {
  const position = drape.getAttribute('position')
  const pixel = new Float64Array(3)
  return views.map(view => {
    const resolution = Math.min(1, 118 / Math.max(view.width, view.height))
    const width = Math.round(view.width * resolution)
    const height = Math.round(view.height * resolution)
    const size = width * height
    const depth = new Float32Array(size)
    const reward = new Float32Array(size)
    const world = Array.from({ length: position.count }, (_, i) => {
      view.camera.project(position.getX(i), position.getY(i), position.getZ(i), pixel)
      return Float64Array.from(pixel)
    })
    const existing = rasterDepth(world, drape.getIndex()!.array, width, height)
    const covered = new Uint8Array(size)
    let target = 0
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const sourceX = Math.floor((x + .5) * view.width / width)
      const sourceY = Math.floor((y + .5) * view.height / height)
      const src = sourceY * view.width + sourceX
      const i = y * width + x
      depth[i] = view.headDepth[src]
      covered[i] = Number.isFinite(existing[i]) && existing[i] < depth[i] - .001 ? 1 : 0
      const confidence = view.hairConfidence[src]
      if (view.hair[src] && confidence > .67) {
        reward[i] = .45 + .55 * clamp(view.signed[src] / 5, 0, 1)
        if (!covered[i]) target++
      } else if (view.signed[src] < -2) {
        reward[i] = Number.isFinite(depth[i]) ? -2.5 : -1.32
      }
    }
    return { view, width, height, depth, covered, reward, normalization: Math.max(target, .12 * size) }
  })
}

type FitView = ReturnType<typeof fitViews>[number]

function tubeProjection(guide: Guide, shape: Shape, frame: FitView) {
  const points: Float64Array[] = []
  const s = new Float64Array(5)
  for (let row = 0; row < sections; row++) {
    section(guide, shape, row / (sections - 1), s)
    for (let i = 0; i < ring; i++) {
      const angle = turn * i / ring
      const screen = new Float64Array(3)
      frame.view.camera.project(s[0] + s[3] * Math.cos(angle), s[1], s[2] + s[4] * Math.sin(angle), screen)
      points.push(screen)
    }
  }
  return rasterDepth(points, tubeFaces, frame.width, frame.height)
}

const prior: Shape = { length: .152, spread: .081, ends: .115, forward: .037, fall: .064, width: .026 }
const bounds = {
  length: [.075, .265, .042],
  spread: [.058, .123, .018],
  ends: [.064, .168, .025],
  forward: [.002, .110, .024],
  fall: [.002, .139, .031],
  width: [.013, .053, .010],
} as const

type Metric = { shape: Shape; value: number; views: number[] }

function fitSide(guide: Guide, frames: FitView[], signal: AbortSignal) {
  function score(shape: Shape): Metric {
    const views = frames.map(frame => {
      const projected = tubeProjection(guide, shape, frame)
      let sum = 0
      for (let i = 0; i < projected.length; i++) {
        const depth = projected[i]
        if (!frame.covered[i] && Number.isFinite(depth) && depth < frame.depth[i] - .001) sum += frame.reward[i]
      }
      return sum / frame.normalization
    })
    // Keep poorly observed tips and depth away from the search limits.
    const stretch = Math.max(0, shape.length - prior.length) * .075
    const bend = Math.abs(shape.fall - shape.forward) * .027 + Math.abs(shape.ends - shape.spread) * .022
    const value = views.reduce((sum, gain) => sum + gain, 0) / views.length - stretch - bend
    return { shape, value, views }
  }

  const starts = [prior,
    { ...prior, length: .216, fall: .100, ends: .136, width: .035 },
    { ...prior, forward: .065, fall: .102, ends: .092 }]
  let best = starts.map(score).reduce((a, b) => a.value > b.value ? a : b)
  for (const step of [1, .56, .30]) {
    signal.throwIfAborted()
    for (const key of Object.keys(bounds) as (keyof Shape)[]) {
      const [min, max, delta] = bounds[key]
      const current = best.shape
      for (const direction of [-1, 1]) {
        const result = score({ ...current, [key]: clamp(current[key] + direction * step * delta, min, max) })
        if (result.value > best.value) best = result
      }
    }
  }
  return best.views.filter(gain => gain > .003).length >= 2 && best.value > .006
    && best.views.every(gain => gain > -.030) ? best : undefined
}

function makeCards(guide: Guide, shape: Shape, palette: readonly Color[], wavy: boolean, sampler: ScalpSampler) {
  const positions: number[] = [], normals: number[] = [], uv: number[] = [], color: number[] = [], faces: number[] = []
  const point = new Vector3()
  const normal = new Vector3()
  const s = new Float64Array(5)
  const next = new Float64Array(5)
  const lanes = 26, rows = 20
  for (let layer = 0; layer < 3; layer++) for (let i = 0; i < lanes; i++) {
    const strand = layer * lanes + i
    const alpha = (i + .34 * layer) * turn / lanes
    const phase = Math.sin(strand * 71.31)
    const reach = .83 + .17 * (.5 + .5 * Math.cos(alpha * 2 + 1.42 * layer + .3 * phase))
    const tint = palette[1].clone().lerp(palette[phase > .16 ? 2 : 0], .22 + .10 * Math.abs(phase))
    const first = positions.length / 3
    for (let j = 0; j <= rows; j++) {
      const t = j / rows
      const progress = mix(.023 * layer, reach, t)
      section(guide, shape, progress, s)
      section(guide, shape, progress + .007, next)
      const spin = (.26 + .11 * Math.sin(alpha)) * t * guide.side
      const wave = (wavy ? .006 : .0029) * Math.sin(progress * 14 + alpha * 1.2) * Math.sin(t * Math.PI)
      const radius = .81 + .087 * layer + .024 * Math.sin(alpha * 5 + 2.1 * progress + layer)
      for (const edge of [-1, 1]) {
        const angle = alpha + spin + edge * (.21 + .042 * phase) * (1 - .89 * t ** 4)
        const x = Math.cos(angle), z = Math.sin(angle)
        point.set(s[0] + s[3] * x * radius + wave, s[1], s[2] + s[4] * z * radius + .48 * wave)
        sampler.clear(point, .0025)
        positions.push(point.x, point.y, point.z)
        const slope = ((next[0] - s[0]) * x + (next[2] - s[2]) * z) / (s[1] - next[1])
        normal.set(x, clamp(slope, -.90, .90), z).normalize()
        normals.push(normal.x, normal.y, normal.z)
        const tone = .90 + .08 * phase + .08 * t
        color.push(tint.r * tone, tint.g * tone, tint.b * tone)
        uv.push((512 + strand % 3 * 120 + (edge < 0 ? 5 : 115)) / 1024, (4 + t * 504) / 512)
      }
      if (j > 0) {
        const a = first + (j - 1) * 2
        faces.push(a, a + 2, a + 1, a + 1, a + 2, a + 3)
      }
    }
  }
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3))
  geometry.setAttribute('normal', new Float32BufferAttribute(normals, 3))
  geometry.setAttribute('uv', new Float32BufferAttribute(uv, 2))
  geometry.setAttribute('color', new Float32BufferAttribute(color, 3))
  geometry.setIndex(faces)
  return geometry
}

export function fitLongDrape(
  drape: BufferGeometry, sampler: ScalpSampler, center: Vector3, halfWidth: number, chin: number,
  views: HairObservation[], palette: readonly Color[], wavy: boolean, signal: AbortSignal,
) {
  const frames = fitViews(views, drape)
  const parts: BufferGeometry[] = []
  const fits = []
  try {
    for (const side of [-1, 1] as const) {
      const scale = clamp(halfWidth / .074, .85, 1.17)
      const guide = { side, center, chin, scale, root: sampler.point(side * 1.64, 1.47, .007) }
      const fit = fitSide(guide, frames, signal)
      if (!fit) continue
      parts.push(makeCards(guide, fit.shape, palette, wavy, sampler))
      fits.push({ side, ...fit.shape, evidence: fit.views.map((gain, i) => ({ view: frames[i].view.index, gain })) })
      for (const frame of frames) {
        const projected = tubeProjection(guide, fit.shape, frame)
        for (let i = 0; i < projected.length; i++) {
          if (Number.isFinite(projected[i]) && projected[i] < frame.depth[i] - .001) frame.covered[i] = 1
        }
      }
    }
    return { parts, fits }
  } catch (error) {
    parts.forEach(part => part.dispose())
    throw error
  }
}
