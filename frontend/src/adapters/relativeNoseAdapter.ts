import { DynamicDrawUsage, Mesh, MathUtils, Vector3, type Object3D } from 'three'
import type { NoseParameters, RelativeNoseLandmarks } from '../types/simulation'
import { relativeNoseParameters } from '../utils/relativeNoseConfig'
import { createNoseMeshSafety } from '../utils/noseMeshSafety'

type Point = readonly [number, number, number]

function noseFields(positions: Float32Array, landmarks: RelativeNoseLandmarks, neighbors: Set<number>[]) {
  const { bridge, dorsum, tip, base, leftAla, rightAla } = landmarks
  const center = (leftAla[0] + rightAla[0]) * .5
  const length = bridge[1] - base[1]
  const width = Math.abs(rightAla[0] - leftAla[0])
  if (!(length > .016 && length < .13 && width > .006 && width < .12 && tip[2] > base[2])) return undefined
  const footprint = Math.max(.50 * length, .76 * width)
  const window = new Float32Array(positions.length / 3)
  const fields = relativeNoseParameters.map(() => new Float32Array(positions.length))
  const [noseLength, projection, rotation, height, noseWidth, alarWidth] = fields
  const smooth = MathUtils.smoothstep
  const pivotY = base[1] + .11 * length
  const pivotZ = base[2] - .06 * length

  for (let vertex = 0; vertex < window.length; vertex++) {
    const i = vertex * 3
    const [x, y, z] = positions.subarray(i, i + 3)
    const mid = MathUtils.lerp(center, bridge[0], smooth(y, base[1], bridge[1]))
    const support = (1 - smooth(Math.abs(x - mid), footprint * .69, footprint))
      * smooth(y, base[1] - .21 * length, base[1] - .03 * length)
      * (1 - smooth(y, bridge[1] + .025 * length, bridge[1] + .23 * length))
      * smooth(z, Math.min(leftAla[2], rightAla[2]) - .28 * length, Math.min(leftAla[2], rightAla[2]) - .06 * length)
    if (support <= 1e-6) continue
    window[vertex] = support
    const gaussian = (p: Point, wx: number, wy: number, wz: number) =>
      Math.exp(-.5 * (((x - p[0]) / (wx * length)) ** 2 + ((y - p[1]) / (wy * length)) ** 2 + ((z - p[2]) / (wz * length)) ** 2))
    const tipWeight = gaussian(tip, .25, .25, .32)
    const lower = Math.max(tipWeight, .82 * gaussian(base, .32, .24, .35))
    const ridge = gaussian(dorsum, .22, .34, .33)
    const wings = Math.max(gaussian(leftAla, .19, .20, .28), gaussian(rightAla, .19, .20, .28))
    // Each field is a signed delta from the patient's existing shape, including asymmetry.
    noseLength[i + 1] = -length * .12 * lower * support
    projection[i + 2] = length * .145 * tipWeight * support
    rotation[i + 1] = .27 * (z - pivotZ) * tipWeight * support
    rotation[i + 2] = -.27 * (y - pivotY) * tipWeight * support
    height[i + 2] = length * .116 * ridge * support
    noseWidth[i] = .29 * (x - mid) * (1 - .53 * lower) * support
    alarWidth[i] = .29 * (x - center) * wings * support
  }

  // Smooth deltas over a welded one-ring with fixed vertices on the support boundary.
  return fields.map((field) => {
    let current = field
    for (let pass = 0; pass < 2; pass++) {
      const next = current.slice()
      for (let v = 0; v < window.length; v++) {
        const ring = neighbors[v]
        if (!window[v] || !ring.size) continue
        for (let axis = 0; axis < 3; axis++) {
          let sum = 0
          for (const other of ring) sum += current[other * 3 + axis]
          const i = v * 3 + axis
          next[i] = MathUtils.lerp(current[i], sum / ring.size, .28 * window[v])
        }
      }
      current = next
    }
    return current
  })
}

/** Six procedural blend fields on a private geometry clone. UV split vertices share one displacement. */
export function createRelativeNoseAdapter(root: Object3D, landmarks: RelativeNoseLandmarks) {
  const candidates = root.getObjectsByProperty('name', 'Head')
  const mesh = candidates.length === 1 && candidates[0] instanceof Mesh ? candidates[0] : undefined
  const source = mesh?.geometry
  const position = source?.getAttribute('position')
  const normal = source?.getAttribute('normal')
  if (!mesh || !source || !position || !normal || !Object.values(landmarks).every((p) => p?.every(Number.isFinite))) return undefined
  const pointIds = new Uint32Array(position.count)
  const welded = new Map<string, number>()
  const unique: number[] = []
  for (let i = 0; i < position.count; i++) {
    const x = position.getX(i), y = position.getY(i), z = position.getZ(i)
    const key = x + ',' + y + ',' + z
    let id = welded.get(key)
    if (id === undefined) {
      id = unique.length / 3
      welded.set(key, id)
      unique.push(x, y, z)
    }
    pointIds[i] = id
  }
  const neutral = new Float32Array(unique)
  const index = source.getIndex()
  const triangles = Array.from({ length: index?.count ?? position.count }, (_, i) => pointIds[index ? index.getX(i) : i])
  if (triangles.length % 3 !== 0) return undefined
  const neighbors = Array.from({ length: unique.length / 3 }, () => new Set<number>())
  for (let i = 0; i < triangles.length; i += 3) {
    const [a, b, c] = triangles.slice(i, i + 3)
    neighbors[a].add(b).add(c)
    neighbors[b].add(a).add(c)
    neighbors[c].add(a).add(b)
  }
  const fittedFields = noseFields(neutral, landmarks, neighbors)
  if (!fittedFields) return undefined
  const fields = fittedFields
  const excursion = Float64Array.from(neutral, (_, i) => fields.reduce((sum, field) => sum + Math.abs(field[i]), 0))
  const moving = Array.from(neighbors.keys()).filter((i) => excursion[i * 3] || excursion[i * 3 + 1] || excursion[i * 3 + 2])
  if (moving.length < 12 || fields.some((field) => !field.some((value) => Math.abs(value) > 1e-6))) return undefined

  const isMoving = new Set(moving)
  const affectedTriangles: number[] = []
  const normalVertices = new Set<number>()
  for (let i = 0; i < triangles.length; i += 3) {
    const ids = triangles.slice(i, i + 3)
    if (!ids.some((v) => isMoving.has(v))) continue
    affectedTriangles.push(i)
    ids.forEach((v) => normalVertices.add(v))
  }
  const safe = createNoseMeshSafety(neutral, triangles, excursion, .013)
  const current = neutral.slice()
  // Fit each normalized interval to the patient's neutral mesh before combining the controls.
  // The envelopes above were built from the wider, unscaled fields.
  for (const field of fields) {
    let scale = 1
    while (scale >= .15) {
      const valid = [-1, -.5, .5, 1].every((sample) => {
        for (const v of moving) {
          for (let i = v * 3; i < v * 3 + 3; i++) current[i] = neutral[i] + scale * sample * field[i]
        }
        return safe(current)
      })
      if (valid) break
      scale *= .74
    }
    if (scale < .15) return undefined
    if (scale < 1) for (let i = 0; i < field.length; i++) field[i] *= scale
  }
  const startPositions = Float32Array.from({ length: position.count * 3 }, (_, i) => position.getComponent(Math.floor(i / 3), i % 3))
  const startNormals = Float32Array.from({ length: normal.count * 3 }, (_, i) => normal.getComponent(Math.floor(i / 3), i % 3))
  const geometry = source.clone()
  const livePosition = geometry.getAttribute('position').setUsage(DynamicDrawUsage)
  const liveNormal = geometry.getAttribute('normal').setUsage(DynamicDrawUsage)
  const positionRows = Array.from(pointIds.keys()).filter((i) => isMoving.has(pointIds[i]))
  const normalRows = Array.from(pointIds.keys()).filter((i) => normalVertices.has(pointIds[i]))
  const normalTotals = new Float64Array(neutral.length)
  const normalDelta = new Float64Array(neutral.length)
  const e0 = new Vector3()
  const e1 = new Vector3()
  const e2 = new Vector3()
  const vector = new Vector3()

  function triangleNormal(coords: Float32Array, triangle: number) {
    e0.fromArray(coords, triangles[triangle] * 3)
    e1.fromArray(coords, triangles[triangle + 1] * 3).sub(e0)
    e2.fromArray(coords, triangles[triangle + 2] * 3).sub(e0)
    return e1.cross(e2)
  }

  function accumulate(result: Float64Array, triangle: number, direction: Vector3) {
    for (let corner = 0; corner < 3; corner++) {
      const start = triangles[triangle + corner] * 3
      result[start] += direction.x
      result[start + 1] += direction.y
      result[start + 2] += direction.z
    }
  }

  const oldFaceNormals = new Float64Array(affectedTriangles.length * 3)
  for (let i = 0; i < triangles.length; i += 3) accumulate(normalTotals, i, triangleNormal(neutral, i))
  affectedTriangles.forEach((triangle, i) => triangleNormal(neutral, triangle).toArray(oldFaceNormals, i * 3))
  const strengths = Float64Array.from(normalVertices, (v) => vector.fromArray(normalTotals, v * 3).length())
  const normalWeight = new Map(Array.from(normalVertices, (v, i) => [v, strengths[i]]))
  const delta = new Float64Array(neutral.length)

  function apply(values: NoseParameters) {
    const weights = relativeNoseParameters.map((key) => Number.isFinite(values[key]) ? MathUtils.clamp(values[key], -1, 1) : 0)
    const original = weights.every((weight) => weight === 0)
    for (const v of moving) {
      for (let axis = 0; axis < 3; axis++) {
        const i = v * 3 + axis
        delta[i] = fields.reduce((sum, field, fieldIndex) => sum + weights[fieldIndex] * field[i], 0)
      }
    }
    let factor = original ? 0 : 1
    // Uniform backtracking keeps the relative blend deterministic in the live view and export.
    while (factor > 0) {
      for (const v of moving) for (let i = v * 3; i < v * 3 + 3; i++) current[i] = neutral[i] + factor * delta[i]
      if (safe(current)) break
      factor = factor > .20 ? factor * .74 : 0
    }
    if (!factor) {
      for (const row of positionRows) livePosition.setXYZ(row, startPositions[row * 3], startPositions[row * 3 + 1], startPositions[row * 3 + 2])
      for (const row of normalRows) liveNormal.setXYZ(row, startNormals[row * 3], startNormals[row * 3 + 1], startNormals[row * 3 + 2])
    } else {
      for (const row of positionRows) {
        const i = pointIds[row] * 3
        livePosition.setXYZ(row, current[i], current[i + 1], current[i + 2])
      }
      normalDelta.fill(0)
      affectedTriangles.forEach((triangle, i) => {
        const direction = triangleNormal(current, triangle).sub(vector.fromArray(oldFaceNormals, i * 3))
        accumulate(normalDelta, triangle, direction)
      })
      for (const row of normalRows) {
        const vertex = pointIds[row]
        const originalLength = normalWeight.get(vertex)!
        vector.fromArray(startNormals, row * 3).multiplyScalar(originalLength)
        e0.fromArray(normalDelta, vertex * 3)
        if (e0.lengthSq() && originalLength) vector.add(e0).normalize()
        else vector.fromArray(startNormals, row * 3)
        liveNormal.setXYZ(row, vector.x, vector.y, vector.z)
      }
    }
    livePosition.needsUpdate = true
    liveNormal.needsUpdate = true
    return original ? 1 : factor
  }

  // The viewport is framed from the neutral bounds. The compact nose motion remains inside
  // the head's conservative bounding sphere, including during individual and combined edits.
  geometry.computeBoundingSphere()
  if (geometry.boundingSphere) geometry.boundingSphere.radius += Math.max(...excursion) * Math.sqrt(3)

  return { mesh, source, geometry, apply, supported: [...relativeNoseParameters] }
}
