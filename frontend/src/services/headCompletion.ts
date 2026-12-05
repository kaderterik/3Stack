import { Float32BufferAttribute, MathUtils, Vector3, type BufferGeometry } from 'three'
import anatomy from '../assets/anatomy/posterior-head.json'

const template = Array.from({ length: anatomy.positions.length / 3 }, (_, index) => (
  new Vector3().fromArray(anatomy.positions, index * 3)
))

/** Find the directed outline so the new triangles face away from the enclosed volume. */
function faceOutline(indices: number[]) {
  const edges = new Map<string, [number, number]>()
  for (let i = 0; i < indices.length; i += 3) {
    const [a, b, c] = indices.slice(i, i + 3)
    for (const [start, end] of [[a, b], [b, c], [c, a]]) {
      const key = start < end ? `${start}:${end}` : `${end}:${start}`
      if (edges.has(key)) edges.delete(key)
      else edges.set(key, [start, end])
    }
  }
  const next = new Map(edges.values())
  const first = next.keys().next().value
  if (first === undefined) throw new Error('Yüzün dış kenarı bulunamadı.')
  const outline = [first]
  let vertex = next.get(first)
  while (vertex !== undefined && vertex !== first && outline.length < next.size) {
    outline.push(vertex)
    vertex = next.get(vertex)
  }
  if (vertex !== first || outline.length !== edges.size) throw new Error('Yüzün dış kenarı birleştirilemedi.')
  return outline
}

function startAt(vertices: number[], first: number) {
  const index = vertices.indexOf(first)
  return [...vertices.slice(index), ...vertices.slice(0, index)]
}

function measureLoop(points: Vector3[], center: Vector3, halfWidth: number, halfHeight: number) {
  const angle = (point: Vector3) => Math.atan2(-(point.x - center.x) / halfWidth, (point.y - center.y) / halfHeight)
  const start = angle(points[0])
  let previous = 0
  return points.map((point, index) => {
    if (index === 0) return 0
    const fraction = (angle(point) - start) / (2 * Math.PI)
    // Keep the original edge order even with a slightly noisy face outline.
    let wrapped = MathUtils.euclideanModulo(fraction, 1)
    if (wrapped > 0.75 && index < points.length / 4) wrapped -= 1
    if (wrapped < 0.25 && index > points.length * 0.75) wrapped += 1
    const upper = 1 - (points.length - index) * 0.00001
    const next = MathUtils.clamp(wrapped, previous + 0.00001, upper)
    previous = next
    return next
  })
}

const templateRim = startAt([...anatomy.rim].reverse(), anatomy.rim.reduce((peak, index) => (
  template[index].y > template[peak].y ? index : peak
)))
const templateLoop = templateRim.map((index) => template[index])
const templateProgress = measureLoop(templateLoop, new Vector3(), 0.415, 0.5)

function joinLoops(indices: number[], face: number[], faceProgress: number[], head: number[]) {
  let a = 0
  let b = 0
  while (a < face.length || b < head.length) {
    const nextA = a >= face.length ? Infinity : (faceProgress[a + 1] ?? 1)
    const nextB = b >= head.length ? Infinity : (templateProgress[b + 1] ?? 1)
    const faceFrom = face[a % face.length]
    const headFrom = head[b % head.length]
    if (nextA <= nextB) {
      a++
      indices.push(face[a % face.length], faceFrom, headFrom)
    } else {
      b++
      indices.push(faceFrom, headFrom, head[b % head.length])
    }
  }
}

function softenJoin(positions: number[], indices: number[], faceVertexCount: number, outline: number[]) {
  const neighbors = new Map<number, Set<number>>()
  for (let i = 0; i < indices.length; i += 3) {
    const [a, b, c] = indices.slice(i, i + 3)
    for (const [id, others] of [[a, [b, c]], [b, [a, c]], [c, [a, b]]] as const) {
      const set = neighbors.get(id) ?? new Set<number>()
      others.forEach((other) => set.add(other))
      neighbors.set(id, set)
    }
  }
  // Spread the transition into the nearby template rings while keeping the fitted face fixed.
  const weights = new Map<number, number>()
  let frontier = outline
  for (const weight of [0.54, 0.48, 0.31, 0.16]) {
    const ring: number[] = []
    for (const index of frontier) {
      for (const neighbor of neighbors.get(index) ?? []) {
        if (neighbor < faceVertexCount || weights.has(neighbor)) continue
        weights.set(neighbor, weight)
        ring.push(neighbor)
      }
    }
    frontier = ring
  }
  for (let iteration = 0; iteration < 5; iteration++) {
    const previous = positions.slice()
    for (const [vertex, weight] of weights) {
      const around = neighbors.get(vertex)!
      for (let axis = 0; axis < 3; axis++) {
        let mean = 0
        for (const other of around) mean += previous[other * 3 + axis]
        const coordinate = vertex * 3 + axis
        positions[coordinate] = MathUtils.lerp(previous[coordinate], mean / around.size, weight)
      }
    }
  }
}

export function completeHeadSurface(geometry: BufferGeometry) {
  const positions = Array.from(geometry.getAttribute('position').array)
  const indices = Array.from(geometry.getIndex()!.array)
  const outline = startAt(faceOutline(indices), 10)
  const faceNormals = geometry.getAttribute('normal')

  const forehead = new Vector3().fromArray(positions, 10 * 3)
  const chin = new Vector3().fromArray(positions, 152 * 3)
  const sideA = new Vector3().fromArray(positions, 234 * 3)
  const sideB = new Vector3().fromArray(positions, 454 * 3)
  const rimCenter = new Vector3((sideA.x + sideB.x) / 2, (forehead.y + chin.y) / 2, 0)
  const height = forehead.y - chin.y
  if (height <= 0.1) throw new Error('Kafa oranları çıkarılamadı.')
  const halfWidth = Math.max(Math.abs(sideA.x - sideB.x) / 2, height * 0.31)
  const rim = outline.map((index) => new Vector3().fromArray(positions, index * 3))
  const rimNormals = outline.map((index) => new Vector3().fromBufferAttribute(faceNormals, index))
  const faceProgress = measureLoop(rim, rimCenter, halfWidth, height / 2)
  const bridge = new Vector3().fromArray(positions, 168 * 3)
  const transformed = template.map(({ x, y, z }) => new Vector3(
    rimCenter.x + x * halfWidth / 0.415,
    rimCenter.y + y * height,
    bridge.z + z * height * 0.94,
  ))

  let faceEdge = 0
  const fittedRim = templateProgress.map((progress, index) => {
    while (faceEdge + 1 < rim.length && faceProgress[faceEdge + 1] <= progress) faceEdge++
    const next = (faceEdge + 1) % rim.length
    const end = faceProgress[faceEdge + 1] ?? 1
    const mix = (progress - faceProgress[faceEdge]) / (end - faceProgress[faceEdge])
    const point = rim[faceEdge].clone().lerp(rim[next], mix)
    const outward = new Vector3(point.x - rimCenter.x, point.y - rimCenter.y, 0).normalize()
    const normal = rimNormals[faceEdge].clone().lerp(rimNormals[next], mix).normalize()
    const tangent = outward.clone().addScaledVector(normal, -outward.dot(normal))
    // Match the tangent of the face mesh at the join.
    tangent.z = Math.min(-0.04, tangent.z)
    point.addScaledVector(tangent, height * 0.036)
    return {
      point,
      delta: point.clone().sub(transformed[templateRim[index]]),
    }
  })

  function addVertex(point: Vector3) {
    positions.push(point.x, point.y, point.z)
  }

  const origin = positions.length / 3
  const fixedRim = new Map(templateRim.map((index, i) => [index, fittedRim[i]]))
  const edgeVectors = templateLoop.map((point, index) => templateLoop[(index + 1) % templateLoop.length].clone().sub(point))
  const squaredLengths = edgeVectors.map((edge) => edge.lengthSq())
  const relative = new Vector3()
  const delta = new Vector3()
  for (const [index, base] of transformed.entries()) {
    const fixed = fixedRim.get(index)
    const point = template[index]
    if (fixed) {
      addVertex(fixed.point)
      continue
    }
    // Blend nearby rim offsets into the temple while retaining the ear folds and skull.
    let distanceSq = 0.31 ** 2
    let segmentIndex = -1
    let fraction = 0
    templateLoop.forEach((start, i) => {
      const edge = edgeVectors[i]
      relative.subVectors(point, start)
      const t = MathUtils.clamp(relative.dot(edge) / squaredLengths[i], 0, 1)
      const d = relative.addScaledVector(edge, -t).lengthSq()
      if (d < distanceSq) {
        distanceSq = d
        segmentIndex = i
        fraction = t
      }
    })
    if (segmentIndex < 0) {
      addVertex(base)
      continue
    }
    const start = fittedRim[segmentIndex]
    const end = fittedRim[(segmentIndex + 1) % fittedRim.length]
    const distance = Math.sqrt(distanceSq)
    delta.copy(start.delta).lerp(end.delta, fraction)
    addVertex(base.addScaledVector(delta, 1 - MathUtils.smoothstep(distance, 0, 0.31)))
  }
  joinLoops(indices, outline, faceProgress, templateRim.map((index) => index + origin))
  for (const index of anatomy.triangles) indices.push(index + origin)
  softenJoin(positions, indices, origin, outline)

  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3))
  geometry.setIndex(indices)
  // Resize the original normal attribute before computing along shared edges.
  geometry.deleteAttribute('normal')
  geometry.computeVertexNormals()
}
