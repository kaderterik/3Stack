import { BufferGeometry, Float32BufferAttribute, Triangle, Vector3, type BufferAttribute } from 'three'
import type { FlameFit } from '../flameClient'
import { fitScalp, type HairObservation } from './observations'

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))
const corners = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
const tetrahedra = [[0, 5, 1, 6], [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6]]

type Grid = {
  origin: Vector3
  step: number
  nx: number
  ny: number
  nz: number
}
type Scalp = ReturnType<typeof fitScalp>
export type HairStyle = 'short' | 'medium' | 'long-straight' | 'long-wavy' | 'tied'
const offset = (grid: Grid, x: number, y: number, z: number) => (z * grid.ny + y) * grid.nx + x
const dimensions = (grid: Grid) => grid.nx * grid.ny * grid.nz

function scalpPrior(scalp: Scalp, style: HairStyle, reach: number, sideBias: number, part: number | null, chin: number, brow: number) {
  const { center, radii, crown } = scalp
  const long = style === 'long-straight' || style === 'long-wavy'
  const short = style === 'short'
  const tied = style === 'tied'
  const bottom = short ? center.y - radii.y * .55 : tied ? chin - radii.y * .16 : chin - reach
  const width = radii.x * (short ? 1.31 : 1.58)
  const depth = radii.z * (tied ? 1.90 : short ? 1.33 : 1.52)
  const scalpMin = new Vector3(center.x - width, bottom - 0.012, center.z - depth)
  const scalpMax = new Vector3(center.x + width, crown + radii.y * 0.42, center.z + depth)
  function field(x: number, y: number, z: number) {
    const lateral = (x - center.x) / radii.x
    const rear = (z - center.z) / radii.z
    const rise = (y - center.y) / radii.y
    const angle = Math.atan2(lateral, rear)
    const partShift = (part ?? 0) * 0.8
    const wave = style === 'long-wavy' ? .07 * Math.sin(15 * rise + 2 * angle) : 0
    const locks = 0.030 * Math.cos(9 * (angle - partShift) + 7 * rise) + 0.013 * Math.cos(17 * angle - 5 * rise)
    const cap = (1 - Math.sqrt((lateral / 1.27) ** 2 + (rise / 1.36) ** 2 + (rear / 1.29) ** 2) + locks) * radii.x
    const capFloor = center.y - radii.y * (0.48 - 0.58 * clamp(rear, 0, 1))
    const capField = Math.min(cap, y - capFloor)
    const endFade = clamp((y - bottom) / 0.085, 0, 1)
    const rootSpread = 0.70 + 0.30 * clamp((center.y + radii.y * 0.48 - y) / (radii.y * 0.72), 0, 1)
    const drapeDepth = long ? 1.34 : 1.22
    const drape = (1 - Math.hypot((lateral - sideBias * 0.22 - wave) / ((0.93 + 0.56 * endFade) * rootSpread),
      (rear + 0.34) / (drapeDepth * (0.45 + 0.55 * endFade) * rootSpread)) + locks) * radii.x
    const tipHeight = bottom + (0.012 + 0.026 * Math.max(0, 1 - Math.abs(lateral))) * (1 + 0.45 * Math.sin(5 * angle + partShift))
    const drapeField = Math.min(drape, y - tipHeight, center.y + radii.y * 0.48 - y)
    const joined = Math.max(capField, drapeField) + Math.max(0, 0.024 - Math.abs(capField - drapeField)) ** 2 / 0.096
    const bun = (1 - Math.sqrt((lateral / .53) ** 2 + ((y - chin - radii.y * .25) / (radii.y * .43)) ** 2
      + ((rear + 1.11) / .64) ** 2) + locks) * radii.x
    const volume = short ? capField : tied ? Math.max(capField, bun, Math.min(drapeField, (-.36 - rear) * radii.z)) : joined
    // Near the central face, preserve the forehead, eye line and nose in model space.
    const centralFront = z - (center.z + radii.z * 0.21)
    const centralWidth = (0.70 - Math.abs(lateral)) * radii.x
    const anatomicalFloor = brow + 0.014 + 0.008 * clamp(1 - Math.abs(lateral), 0, 1)
    const faceFree = -Math.min(centralFront, centralWidth, anatomicalFloor - y)
    const frontDrape = -Math.min(brow - y - 0.065, z - center.z + 0.037, (0.83 - Math.abs(lateral)) * radii.x)
    return Math.min(volume, faceFree, frontDrape)
  }
  return { scalpMin, scalpMax, field, bottom }
}

// Scan the closed FLAME geometry along X. Each grid row stores its sorted triangle crossings.
function rasterSolid(grid: Grid, pos: BufferAttribute, indices: ArrayLike<number>) {
  const rows = Array.from({ length: grid.ny * grid.nz }, () => [] as number[])
  const { origin, step } = grid
  for (let n = 0; n < indices.length; n += 3) {
    const a = indices[n], b = indices[n + 1], c = indices[n + 2]
    const ay = (pos.getY(a) - origin.y) / step, az = (pos.getZ(a) - origin.z) / step
    const by = (pos.getY(b) - origin.y) / step, bz = (pos.getZ(b) - origin.z) / step
    const cy = (pos.getY(c) - origin.y) / step, cz = (pos.getZ(c) - origin.z) / step
    const area = (bz - cz) * (ay - cy) + (cy - by) * (az - cz)
    if (Math.abs(area) < 1e-9) continue
    const yLo = Math.max(0, Math.ceil(Math.min(ay, by, cy))), yHi = Math.min(grid.ny - 1, Math.floor(Math.max(ay, by, cy)))
    const zLo = Math.max(0, Math.ceil(Math.min(az, bz, cz))), zHi = Math.min(grid.nz - 1, Math.floor(Math.max(az, bz, cz)))
    for (let z = zLo; z <= zHi; z++) for (let y = yLo; y <= yHi; y++) {
      const wa = ((bz - cz) * (y - cy) + (cy - by) * (z - cz)) / area
      const wb = ((cz - az) * (y - cy) + (ay - cy) * (z - cz)) / area
      if (Math.min(wa, wb, 1 - wa - wb) < -1e-7) continue
      rows[z * grid.ny + y].push(wa * pos.getX(a) + wb * pos.getX(b) + (1 - wa - wb) * pos.getX(c))
    }
  }
  const solid = new Uint8Array(dimensions(grid))
  for (const [n, row] of rows.entries()) {
    row.sort((a, b) => a - b)
    const crossings = row.filter((v, i) => i === 0 || v - row[i - 1] > 1e-7)
    // Ignore complete intervals outside the grid and treat odd rows conservatively.
    for (let pair = 0; pair + 1 < crossings.length; pair += 2) {
      const first = Math.max(0, Math.ceil((crossings[pair] - origin.x) / step))
      const last = Math.min(grid.nx - 1, Math.floor((crossings[pair + 1] - origin.x) / step))
      if (last >= first) solid.fill(1, n * grid.nx + first, n * grid.nx + last + 1)
    }
  }
  return solid
}

function skinClearance(grid: Grid, solid: Uint8Array, head: BufferGeometry) {
  const { origin, step } = grid
  const distance = Float32Array.from(solid, v => v ? 0 : (step * 3) ** 2)
  const pos = head.getAttribute('position'), index = head.getIndex()!.array
  const tri = new Triangle()
  const point = new Vector3(), nearest = new Vector3()
  for (let i = 0; i < index.length; i += 3) {
    tri.a.fromBufferAttribute(pos, index[i]); tri.b.fromBufferAttribute(pos, index[i + 1]); tri.c.fromBufferAttribute(pos, index[i + 2])
    const bound = (axis: 'x' | 'y' | 'z', count: number) => [
      Math.max(0, Math.floor((Math.min(tri.a[axis], tri.b[axis], tri.c[axis]) - origin[axis]) / step) - 3),
      Math.min(count - 1, Math.ceil((Math.max(tri.a[axis], tri.b[axis], tri.c[axis]) - origin[axis]) / step) + 3),
    ]
    const [a, b] = bound('x', grid.nx), [c, d] = bound('y', grid.ny), [e, f] = bound('z', grid.nz)
    for (let z = e; z <= f; z++) for (let y = c; y <= d; y++) for (let x = a; x <= b; x++) {
      const voxel = offset(grid, x, y, z)
      if (distance[voxel] === 0) continue
      point.set(origin.x + x * step, origin.y + y * step, origin.z + z * step)
      tri.closestPointToPoint(point, nearest)
      distance[voxel] = Math.min(distance[voxel], nearest.distanceToSquared(point))
    }
  }
  return distance.map(value => Math.sqrt(value) / step)
}

function soften(grid: Grid, values: Float32Array, rounds: number) {
  const { nx, ny, nz } = grid
  const stride = nx * ny
  let result = values
  for (let pass = 0; pass < rounds; pass++) {
    const out = result.slice()
    for (let z = 1; z < nz - 1; z++) for (let y = 1; y < ny - 1; y++) for (let x = 1; x < nx - 1; x++) {
      const i = offset(grid, x, y, z)
      out[i] = (result[i] * 3 + result[i - 1] + result[i + 1] + result[i - nx] + result[i + nx] + result[i - stride] + result[i + stride]) / 9
    }
    result = out
  }
  return result
}

function keepScalpComponent(grid: Grid, field: Float32Array, crown: number) {
  const { nx, ny, nz, origin, step } = grid
  const plane = nx * ny
  const visited = new Uint8Array(field.length)
  const queue = new Int32Array(field.length)
  let best = new Int32Array(), bestScore = 0
  for (let n = 0; n < field.length; n++) {
    if (visited[n] || field[n] <= 0) continue
    visited[n] = 1
    queue[0] = n
    let size = 1, reachesCrown = 0
    for (let read = 0; read < size; read++) {
      const i = queue[read], x = i % nx, y = Math.floor(i / nx) % ny, z = Math.floor(i / plane)
      if (origin.y + y * step > crown - 0.028) reachesCrown++
      const visit = (j: number) => {
        if (!visited[j] && field[j] > 0) {
          visited[j] = 1
          queue[size++] = j
        }
      }
      if (x > 0) visit(i - 1)
      if (x < nx - 1) visit(i + 1)
      if (y > 0) visit(i - nx)
      if (y < ny - 1) visit(i + nx)
      if (z > 0) visit(i - plane)
      if (z < nz - 1) visit(i + plane)
    }
    if (reachesCrown && size + reachesCrown * 2 > bestScore) {
      best = queue.slice(0, size)
      bestScore = size + reachesCrown * 2
    }
  }
  if (!best.length) throw new Error('Üç açıdan bağlı bir saç hacmi oluşturulamadı.')
  visited.fill(0)
  for (const index of best) visited[index] = 1
  for (let i = 0; i < field.length; i++) if (field[i] > 0 && !visited[i]) field[i] = -0.25
  return best.length
}

function extractSurface(grid: Grid, field: Float32Array) {
  const vertices: number[] = []
  const triangles: number[] = []
  const edgeVertices = new Map<number, number>()
  const plane = grid.nx * grid.ny, count = field.length
  const coordinates = (index: number) => new Vector3(index % grid.nx, Math.floor(index / grid.nx) % grid.ny, Math.floor(index / plane))
  const crossing = (a: number, b: number) => {
    const key = Math.min(a, b) * count + Math.max(a, b)
    const prior = edgeVertices.get(key)
    if (prior !== undefined) return prior
    const ratio = clamp(field[a] / (field[a] - field[b]), 0.002, 0.998)
    const p = coordinates(a).lerp(coordinates(b), ratio).multiplyScalar(grid.step).add(grid.origin)
    const index = vertices.length / 3
    vertices.push(p.x, p.y, p.z)
    edgeVertices.set(key, index)
    return index
  }
  const a = new Vector3(), b = new Vector3(), c = new Vector3()
  const face = (i: number, j: number, k: number, outward: Vector3) => {
    a.fromArray(vertices, i * 3); b.fromArray(vertices, j * 3).sub(a); c.fromArray(vertices, k * 3).sub(a)
    if (b.cross(c).dot(outward) > 0) triangles.push(i, j, k)
    else triangles.push(i, k, j)
  }
  for (let z = 0; z < grid.nz - 1; z++) for (let y = 0; y < grid.ny - 1; y++) for (let x = 0; x < grid.nx - 1; x++) {
    const ids = corners.map(([dx, dy, dz]) => offset(grid, x + dx, y + dy, z + dz))
    if (ids.every(i => field[i] > 0) || ids.every(i => field[i] <= 0)) continue
    for (const tetra of tetrahedra) {
      const inside: number[] = [], outside: number[] = []
      for (const corner of tetra) {
        const id = ids[corner]
          ; (field[id] > 0 ? inside : outside).push(id)
      }
      if (!inside.length || !outside.length) continue
      const outward = coordinates(outside[0]).sub(coordinates(inside[0]))
      if (inside.length === 1) {
        const [i, j, k] = outside.map(id => crossing(inside[0], id))
        face(i, j, k, outward)
      } else if (outside.length === 1) {
        const [i, j, k] = inside.map(id => crossing(id, outside[0]))
        face(i, j, k, outward)
      } else {
        const [i, j] = outside.map(id => crossing(inside[0], id))
        const [k, l] = outside.map(id => crossing(inside[1], id))
        face(i, j, l, outward)
        face(i, l, k, outward)
      }
    }
  }
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new Float32BufferAttribute(vertices, 3))
  geometry.setIndex(triangles)
  geometry.computeVertexNormals()
  return geometry
}

function imageScore(view: HairObservation, point: Float64Array) {
  const [u, v, depth] = point
  const x = u * view.width - 0.5, y = v * view.height - 0.5
  if (depth <= 0 || x < 0 || y < 0 || x >= view.width - 1 || y >= view.height - 1) return undefined
  const ix = Math.floor(x), iy = Math.floor(y), i = iy * view.width + ix
  const tx = x - ix, ty = y - iy
  const d = (1 - ty) * ((1 - tx) * view.signed[i] + tx * view.signed[i + 1])
    + ty * ((1 - tx) * view.signed[i + view.width] + tx * view.signed[i + view.width + 1])
  const headDepth = view.headDepth[Math.round(y) * view.width + Math.round(x)]
  if (headDepth + 0.007 < depth && d < 1) return undefined
  return clamp((d + 2.2) * 0.42, -7, 7)
}

export async function fitHairVolume(
  scalp: Scalp, views: HairObservation[], fit: FlameFit, head: BufferGeometry, signal: AbortSignal,
) {
  const front = (views.find(view => view.index === 0) ?? views[0]).description
  const observedReach = Math.max(front.visibleLength, ...views.map(v => Math.min(v.description.visibleLength, front.visibleLength + 0.20)))
  const tied = observedReach < .25 && views.filter(v => v.index > 0 && v.description.napeOutsideHead >= .045).length === 2
  const wavy = views.filter(v => (v.description.outlineBend ?? 0) >= .030).length >= 2
  const style: HairStyle = tied ? 'tied' : observedReach < -.25 ? 'short'
    : observedReach < .61 ? 'medium' : wavy ? 'long-wavy' : 'long-straight'
  const ids = new Map(fit.sourceIndices.map((id, index) => [id, fit.landmarks[index]]))
  const chin = ids.get(152)?.[1] ?? scalp.center.y - 0.145
  const brow = ids.get(9)?.[1] ?? ((ids.get(70)?.[1] ?? 0.035) + (ids.get(300)?.[1] ?? 0.035)) / 2
  const faceHeight = scalp.crown - scalp.radii.y * 0.26 - chin
  const sideBias = front.sideFractions[1] - front.sideFractions[0]
  const reach = clamp(observedReach * faceHeight + 0.025, -0.01, 0.175)
  const prior = scalpPrior(scalp, style, reach, sideBias, front.hairlinePartProxy, chin, brow)
  const step = 0.0054
  const origin = prior.scalpMin.clone().addScalar(-step * 3)
  const extent = prior.scalpMax.clone().sub(origin).addScalar(step * 3)
  const grid = { origin, step, nx: Math.ceil(extent.x / step), ny: Math.ceil(extent.y / step), nz: Math.ceil(extent.z / step) }
  const solid = rasterSolid(grid, head.getAttribute('position') as BufferAttribute, head.getIndex()!.array)
  const clearance = skinClearance(grid, solid, head)
  const values = new Float32Array(dimensions(grid)).fill(-2)
  const projection = new Float64Array(3)
  for (let z = 1; z < grid.nz - 1; z++) {
    if (z % 8 === 0) {
      await new Promise<void>((resolve) => setTimeout(resolve, 0))
      signal.throwIfAborted()
    }
    const wz = origin.z + z * step
    for (let y = 1; y < grid.ny - 1; y++) for (let x = 1; x < grid.nx - 1; x++) {
      const i = offset(grid, x, y, z)
      const wx = origin.x + x * step, wy = origin.y + y * step
      const priorScore = prior.field(wx, wy, wz) / step
      // Anchor the cap to a narrow shell following the actual upper FLAME scalp.
      const rootShell = wy > scalp.crown - 0.045 && wz < scalp.center.z + 0.82 * scalp.radii.z && clearance[i] < 2.75
      if ((priorScore < -1.8 && !rootShell) || clearance[i] < 0.70) continue
      let score = 8, visible = 0, positive = 0, positiveFloor = 8
      for (const view of views) {
        view.camera.project(wx, wy, wz, projection)
        const evidence = imageScore(view, projection)
        if (evidence === undefined) continue
        visible++
        if (evidence > 0) {
          positive++
          positiveFloor = Math.min(positiveFloor, evidence)
        }
        score = Math.min(score, evidence)
      }
      if (!visible) score = wz < scalp.center.z && wy > prior.bottom + 0.025 ? 1.5 : -1.5
      else if (positive === 1 && visible === 1 && wy < chin && wz > scalp.center.z) score -= 1
      if (positive >= 2 && wy > scalp.crown - 0.042 && wz < scalp.center.z + 0.045) {
        const allowance = clamp((wy - scalp.crown + 0.042) / 0.035, 0, 1)
        score += allowance * Math.min(3.4, Math.max(0, positiveFloor * 0.65 - score))
      }
      const supportedRoot = rootShell && (positive >= 2 || (positive === 1 && visible === 1))
      const shape = supportedRoot ? Math.max(priorScore, 2.75 - clearance[i]) : priorScore
      const evidence = supportedRoot ? Math.max(score, 0.67 * positiveFloor) : score
      values[i] = clamp(Math.min(evidence, shape, clearance[i] - 0.95), -3, 3)
    }
  }
  const smooth = soften(grid, values, 3)
  for (let i = 0; i < smooth.length; i++) smooth[i] = Math.min(smooth[i], clearance[i] - 0.95)
  const occupied = keepScalpComponent(grid, smooth, scalp.crown)
  const geometry = extractSurface(grid, smooth)
  return {
    geometry, style, observedReach,
    voxelVolume: occupied * step ** 3, gridCells: values.length,
    scalarBytes: values.byteLength + smooth.byteLength + solid.byteLength + clearance.byteLength,
  }
}
