import { Ray, Vector3 } from 'three'

type Coordinates = Float32Array | Float64Array

/** Validate deformations against the original winding and possible triangle collisions. */
export function createNoseMeshSafety(neutral: Coordinates, triangles: readonly number[], excursion: Coordinates, cellSize: number) {
  const faceCount = triangles.length / 3
  const deformed: number[] = []
  const swept = new Float64Array(faceCount * 6)
  const current = new Float64Array(swept.length)
  const normals = new Float64Array(faceCount * 3)
  const a = new Vector3()
  const b = new Vector3()
  const c = new Vector3()

  function faceBounds(positions: Coordinates, face: number, bounds: Float64Array, margins?: Coordinates) {
    for (let axis = 0; axis < 3; axis++) {
      let lo = Infinity, hi = -Infinity
      for (let corner = 0; corner < 3; corner++) {
        const i = triangles[face * 3 + corner] * 3 + axis
        const margin = margins?.[i] ?? 0
        lo = Math.min(lo, positions[i] - margin)
        hi = Math.max(hi, positions[i] + margin)
      }
      bounds[face * 6 + axis] = lo
      bounds[face * 6 + axis + 3] = hi
    }
  }

  function faceNormal(positions: Coordinates, face: number) {
    a.fromArray(positions, triangles[face * 3] * 3)
    b.fromArray(positions, triangles[face * 3 + 1] * 3).sub(a)
    c.fromArray(positions, triangles[face * 3 + 2] * 3).sub(a)
    return b.cross(c)
  }

  function overlaps(bounds: Float64Array, first: number, second: number) {
    for (let axis = 0; axis < 3; axis++) {
      if (bounds[first * 6 + axis] > bounds[second * 6 + axis + 3]
        || bounds[second * 6 + axis] > bounds[first * 6 + axis + 3]) return false
    }
    return true
  }

  for (let face = 0; face < faceCount; face++) {
    faceBounds(neutral, face, swept, excursion)
    faceBounds(neutral, face, current)
    const start = face * 3
    let moves = false
    for (let corner = 0; corner < 3; corner++) {
      const p = triangles[start + corner] * 3
      moves ||= excursion[p] > 0 || excursion[p + 1] > 0 || excursion[p + 2] > 0
    }
    if (moves) {
      deformed.push(face)
      faceNormal(neutral, face).toArray(normals, start)
    }
  }

  // The swept bounds include the sum of every slider's maximum movement.
  const bins = new Map<string, number[]>()
  function visitCells(face: number, visit: (key: string) => void) {
    const i = face * 6
    const from = [0, 1, 2].map((axis) => Math.floor(swept[i + axis] / cellSize))
    const to = [0, 1, 2].map((axis) => Math.floor(swept[i + axis + 3] / cellSize))
    for (let x = from[0]; x <= to[0]; x++) {
      for (let y = from[1]; y <= to[1]; y++) {
        for (let z = from[2]; z <= to[2]; z++) visit(x + ',' + y + ',' + z)
      }
    }
  }
  for (let face = 0; face < faceCount; face++) {
    visitCells(face, (key) => {
      const cell = bins.get(key)
      if (cell) cell.push(face)
      else bins.set(key, [face])
    })
  }

  const ray = new Ray()
  const hit = new Vector3()
  const shape = [new Vector3(), new Vector3(), new Vector3()]
  function crosses(positions: Coordinates, first: number, second: number) {
    for (let corner = 0; corner < 3; corner++) shape[corner].fromArray(positions, triangles[second * 3 + corner] * 3)
    for (let edge = 0; edge < 3; edge++) {
      ray.origin.fromArray(positions, triangles[first * 3 + edge] * 3)
      ray.direction.fromArray(positions, triangles[first * 3 + (edge + 1) % 3] * 3).sub(ray.origin)
      const length = ray.direction.length()
      if (length <= 1e-10) continue
      ray.direction.divideScalar(length)
      if (ray.intersectTriangle(shape[0], shape[1], shape[2], false, hit) && hit.distanceToSquared(ray.origin) <= length * length + 1e-14) return true
    }
    return false
  }

  function intersects(positions: Coordinates, first: number, second: number) {
    return crosses(positions, first, second) || crosses(positions, second, first)
  }

  const pairs: number[] = []
  const affected = new Set(deformed)
  for (const face of deformed) {
    const nearby = new Set<number>()
    visitCells(face, (key) => { for (const other of bins.get(key) ?? []) nearby.add(other) })
    const vertices = triangles.slice(face * 3, face * 3 + 3)
    for (const other of nearby) {
      if (other === face || (other < face && affected.has(other)) || !overlaps(swept, face, other)) continue
      if (triangles.slice(other * 3, other * 3 + 3).some((i) => vertices.includes(i))) continue
      if (overlaps(current, face, other) && intersects(neutral, face, other)) continue
      pairs.push(face, other)
    }
  }

  const reference = new Vector3()
  return (positions: Coordinates) => {
    for (const face of deformed) {
      const normal = faceNormal(positions, face)
      reference.fromArray(normals, face * 3)
      if (reference.lengthSq() > 1e-22 && normal.dot(reference) < .28 * reference.lengthSq()) return false
      faceBounds(positions, face, current)
    }
    for (let i = 0; i < pairs.length; i += 2) {
      const first = pairs[i], second = pairs[i + 1]
      if (overlaps(current, first, second) && intersects(positions, first, second)) return false
    }
    return true
  }
}
