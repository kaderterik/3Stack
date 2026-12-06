import { BufferGeometry, Color, Float32BufferAttribute, Vector3 } from 'three'
import { clamp, frontContact, rootFade, type ScalpSampler } from './cards'
import type { FaceLandmark } from '../../types/reconstruction'
import type { HairObservation, fitScalp } from './observations'

const turn = Math.PI * 2
const samples = 64
const wrap = (i: number) => (i + samples) % samples

type Scalp = ReturnType<typeof fitScalp>

export function fitHairline(
  scalp: Scalp, sampler: ScalpSampler, views: HairObservation[], forehead: number, browTails: readonly FaceLandmark[],
) {
  const projected = new Float64Array(3)
  const sight = new Vector3()
  const brow = (browTails[0][1] + browTails[1][1]) * .5
  const tailLimit = (phi: number, point: Vector3) => {
    const tail = browTails[Math.sin(phi) < 0 ? 0 : 1]
    const side = Math.abs(point.x - scalp.center.x) - Math.abs(tail[0] - scalp.center.x)
    const nearFace = clamp((.016 - side) / .020, 0, 1) * clamp((point.z - tail[2] + .038) / .023, 0, 1)
    return point.y >= tail[1] - .030 + .043 * nearFace
  }
  const edges = Array.from({ length: samples }, (_, column) => {
    const phi = column * turn / samples
    const front = Math.max(0, Math.cos(phi))
    const rear = Math.max(0, -Math.cos(phi))
    const temple = Math.abs(Math.sin(phi)) ** 6
    const height = forehead * front + (scalp.crown - .109 - .038 * rear) * (1 - front) - .008 * temple
    const prior = Math.acos(clamp((height - scalp.center.y) / scalp.radii.y, -.93, .92))
    const candidates = Array.from({ length: 23 }, (_, i) => prior - .44 + i * .04).filter(theta => {
      const { point } = sampler.surface(phi, theta)
      return theta > .39 && theta < 2.64
        && (front < .32 || point.y >= brow + .012 * front)
        && (frontContact(phi) < .5 || tailLimit(phi, point))
    })
    if (!candidates.length) return prior
    const evidence = candidates.map(theta => {
      const { point, normal } = sampler.surface(phi, theta)
      let positive = 0, negative = 0, total = 0
      for (const view of views) {
        view.camera.project(point.x, point.y, point.z, projected)
        const [u, v, depth] = projected
        if (u <= 0 || u >= 1 || v <= 0 || v >= 1) continue
        const i = Math.floor(v * view.height) * view.width + Math.floor(u * view.width)
        const cosine = normal.dot(sight.subVectors(view.camera.origin, point).normalize())
        if (cosine < .20 || Math.abs(depth - view.headDepth[i]) > .010) continue
        const confidence = view.hairConfidence[i]
        const signed = view.signed[i]
        const weight = cosine ** 2 * clamp(Math.abs(signed) / 4, .18, 1)
        positive += weight * clamp((confidence - .45) / .4, 0, 1) * (signed > 0 ? 1 : 0)
        negative += weight * clamp((.52 - confidence) / .4, 0, 1) * (signed < 0 ? 1 : 0)
        total += weight
      }
      return total >= .12 ? clamp((positive - negative) / Math.max(total, .42), -1, 1) : 0
    })
    // Choose one consistent transition per arc. A disconnected patch of hair
    // below skin must not move the fitted roots down over the face.
    let best = prior, bestCost = Infinity
    for (const [i, theta] of candidates.entries()) {
      let cost = 2.2 * ((theta - prior) / .44) ** 2
      for (const [j, value] of evidence.entries()) cost += j <= i ? Math.max(0, -value) : Math.max(0, value)
      if (cost < bestCost) { best = theta; bestCost = cost }
    }
    return best
  })
  const profile = edges.map((value, i) =>
    (.44 * value + .22 * (edges[wrap(i - 1)] + edges[wrap(i + 1)]) + .06 * (edges[wrap(i - 2)] + edges[wrap(i + 2)])))
  return (phi: number) => {
    const f = ((phi / turn * samples) % samples + samples) % samples
    const i = Math.floor(f)
    const texture = (1 - .75 * frontContact(phi)) * (.010 * Math.sin(phi * 29 + .7) + .008 * Math.sin(phi * 53))
    return profile[i] + (profile[wrap(i + 1)] - profile[i]) * (f - i) + texture
  }
}

export function fitHairEnvelope(
  sampler: ScalpSampler, edge: (phi: number) => number, views: HairObservation[], lift: number,
) {
  const columns = 40, rows = 11
  const projected = new Float64Array(3)
  const sight = new Vector3(), offset = new Vector3()
  const samples = Array.from({ length: columns * rows }, (_, index) => {
    const phi = Math.floor(index / rows) / columns * turn
    const radial = (index % rows) / (rows - 1)
    const theta = radial * edge(phi)
    const { point, normal } = sampler.surface(phi, theta)
    const prior = (.005 + lift * .066) * (1 - .46 * radial)
    let lastSupported = 0, constrained = false
    for (let step = 1; step <= 14; step++) {
      const height = step * .0036
      offset.copy(point).addScaledVector(normal, height)
      let outside = 0, support = 0, silhouetteSupport = 0
      for (const view of views) {
        const facing = normal.dot(sight.subVectors(view.camera.origin, point).normalize())
        // Fronto-parallel displacement has little effect on an outline.
        if (facing < -.48 || facing > .90) continue
        view.camera.project(offset.x, offset.y, offset.z, projected)
        const [u, v, depth] = projected
        if (u <= .012 || u >= .988 || v <= .012 || v >= .988) continue
        const i = Math.floor(v * view.height) * view.width + Math.floor(u * view.width)
        const head = view.headDepth[i]
        if (depth > head + .004) continue
        const signed = view.signed[i], confidence = view.hairConfidence[i]
        const weight = 1 - facing ** 2
        if (signed >= 1 && confidence >= .64) {
          support += weight
          if (!Number.isFinite(head)) silhouetteSupport += weight
        }
        if (signed <= -2 && confidence < .35) outside += weight
      }
      if (outside >= .46 && outside > support * .70) {
        constrained = true
        break
      }
      if (silhouetteSupport >= .45) lastSupported = height
    }
    if (lastSupported > 0) return clamp(lastSupported * .93, .003, .045)
    return constrained ? Math.min(prior, .007) : prior
  })
  const apex = samples.filter((_, i) => i % rows === 0).sort((a, b) => a - b)[Math.floor(columns / 2)]
  const columnsSmoothed = samples.map((val, i) => {
    const previous = samples[(i + samples.length - rows) % samples.length]
    const next = samples[(i + rows) % samples.length]
    return (previous + 2 * val + next) / 4
  })
  // Adjacent ring estimates can select different depth steps. Smooth those
  // jumps and make the pole approach a single height from every direction.
  const filtered = columnsSmoothed.map((val, i) => {
    const row = i % rows
    if (row === 0) return apex
    const previous = row === 1 ? apex : columnsSmoothed[i - 1]
    const next = row === rows - 1 ? val : columnsSmoothed[i + 1]
    return (previous + 2 * val + next) / 4
  })
  return (phi: number, theta: number) => {
    const u = ((phi / turn * columns) % columns + columns) % columns
    const v = clamp(theta / edge(phi), 0, 1) * (rows - 1)
    const x = Math.floor(u), y = Math.floor(v)
    const read = (column: number) => {
      const start = (column % columns) * rows
      return filtered[start + y] + (filtered[start + Math.min(y + 1, rows - 1)] - filtered[start + y]) * (v - y)
    }
    return read(x) + (read(x + 1) - read(x)) * (u - x)
  }
}

export function buildRootBed(head: BufferGeometry, scalp: Scalp, edge: (phi: number) => number, tint: Color) {
  const xyz = head.getAttribute('position'), normals = head.getAttribute('normal')
  const skin = head.getAttribute('color')
  const faces = head.getIndex()!
  const positions: number[] = [], uv: number[] = [], colors: number[] = [], indices: number[] = [], shading: number[] = []
  const points = Array.from({ length: xyz.count }, (_, i) => {
    const p = new Vector3().fromBufferAttribute(xyz, i)
    const normal = new Vector3().fromBufferAttribute(normals, i)
    const x = (p.x - scalp.center.x) / scalp.radii.x, z = (p.z - scalp.center.z) / scalp.radii.z
    const rise = (p.y - scalp.center.y) / scalp.radii.y
    const phi = Math.atan2(x, z)
    const theta = Math.atan2(Math.hypot(x, z), rise)
    return { p, normal, tone: skin ? new Color().fromBufferAttribute(skin, i) : tint,
      frontal: frontContact(phi), distance: (edge(phi) - theta) / rootFade(phi) }
  })
  function clip(polygon: typeof points, level: number, inside: (distance: number) => boolean) {
    return polygon.flatMap((a, j) => {
      const b = polygon[(j + 1) % polygon.length]
      const result = inside(a.distance) ? [a] : []
      if (inside(a.distance) !== inside(b.distance)) {
        const t = (level - a.distance) / (b.distance - a.distance)
        result.push({ p: a.p.clone().lerp(b.p, t), normal: a.normal.clone().lerp(b.normal, t),
          tone: a.tone.clone().lerp(b.tone, t), frontal: a.frontal + (b.frontal - a.frontal) * t, distance: level })
      }
      return result
    })
  }
  const tone = new Color()
  function addPolygon(polygon: typeof points) {
    if (polygon.length < 3) return
    const first = positions.length / 3
    for (const v of polygon) {
      const n = v.normal.clone().normalize()
      const p = v.p.clone().addScaledVector(n, .00065)
      const density = clamp(v.distance, 0, 1)
      positions.push(p.x, p.y, p.z)
      shading.push(n.x, n.y, n.z)
      uv.push((996.5 + 26 * density) / 1024, .06 + .88 * clamp(.5 + p.y * 2 + p.x * 3 + p.z * 1.2, 0, 1))
      tone.copy(tint).multiplyScalar(.80 + .13 * density + .042 * Math.sin(p.x * 242 + p.z * 119))
      tone.lerp(v.tone, .61 * v.frontal * (1 - density) ** 2)
      colors.push(tone.r, tone.g, tone.b)
    }
    for (let j = 1; j + 1 < polygon.length; j++) indices.push(first, first + j, first + j + 1)
  }
  // Clip actual FLAME triangles at the root line. This scalp-close layer
  // fills the small gaps under fibers without changing the head mesh or UVs.
  for (let i = 0; i < faces.count; i += 3) {
    const triangle = [points[faces.getX(i)], points[faces.getX(i + 1)], points[faces.getX(i + 2)]]
    const clipped = clip(triangle, 0, distance => distance > 0)
    // A coarse scalp triangle can straddle the entire feather band. Split at
    // its inner edge so clamped UVs cannot stretch the fade through the patch.
    addPolygon(clip(clipped, 1, distance => distance < 1))
    addPolygon(clip(clipped, 1, distance => distance >= 1))
  }
  const bed = new BufferGeometry()
  bed.setAttribute('position', new Float32BufferAttribute(positions, 3))
  bed.setAttribute('color', new Float32BufferAttribute(colors, 3))
  bed.setAttribute('normal', new Float32BufferAttribute(shading, 3))
  bed.setAttribute('uv', new Float32BufferAttribute(uv, 2))
  bed.setIndex(indices)
  return bed
}
