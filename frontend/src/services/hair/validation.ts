import { Box3, Ray, Vector3, type BufferGeometry } from 'three'
import { rasterDepth, type HairObservation } from './observations'

export function compareHairSilhouettes(geometry: BufferGeometry, views: HairObservation[]) {
  const positions = geometry.getAttribute('position')
  return views.map(view => {
    const points = Array.from({ length: positions.count }, (_, i) => {
      const projected = new Float64Array(3)
      view.camera.project(positions.getX(i), positions.getY(i), positions.getZ(i), projected)
      return projected
    })
    const depth = rasterDepth(points, geometry.getIndex()!.array, view.width, view.height)
    const visible = Uint8Array.from(depth, (d, i) => Number.isFinite(d) && d < view.headDepth[i] + 0.002 ? 1 : 0)
    let overlap = 0, estimated = 0, target = 0
    for (let i = 0; i < visible.length; i++) {
      overlap += visible[i] * view.hair[i]
      estimated += visible[i]
      target += view.hair[i]
    }
    return {
      width: view.width, height: view.height, visible, targetMask: view.hair,
      iou: overlap / Math.max(estimated + target - overlap, 1),
      precision: overlap / Math.max(estimated, 1),
      recall: overlap / Math.max(target, 1),
    }
  })
}

function triangles(geometry: BufferGeometry) {
  const index = geometry.getIndex()!.array
  const position = geometry.getAttribute('position')
  return Array.from({ length: index.length / 3 }, (_, i) => {
    const points = [0, 1, 2].map(n => new Vector3().fromBufferAttribute(position, index[i * 3 + n]))
    return { points, box: new Box3().setFromPoints(points) }
  })
}

export function checkHairGeometry(hair: BufferGeometry, head: BufferGeometry) {
  const edgeUse = new Map<number, number>()
  const index = hair.getIndex()!.array
  const vertices = hair.getAttribute('position').count
  for (let i = 0; i < index.length; i += 3) {
    for (let edge = 0; edge < 3; edge++) {
      const a = index[i + edge], b = index[i + (edge + 1) % 3]
      const key = Math.min(a, b) * vertices + Math.max(a, b)
      edgeUse.set(key, (edgeUse.get(key) ?? 0) + 1)
    }
  }
  const boundaryEdges = [...edgeUse.values()].filter(count => count === 1).length
  const nonManifoldEdges = [...edgeUse.values()].filter(count => count > 2).length
  const { intersectionPairs, triangles: crossing } = hairHeadCrossings(hair, head)
  return { vertices, triangles: index.length / 3, boundaryEdges, nonManifoldEdges, intersectingHairTriangles: crossing.length, intersectionPairs }
}

export function hairHeadCrossings(hair: BufferGeometry, head: BufferGeometry) {
  const faceA = triangles(hair), faceB = triangles(head)
  const size = 0.014
  const bins = new Map<string, number[]>()
  function cells(box: Box3, visit: (key: string) => void) {
    for (let z = Math.floor(box.min.z / size); z <= Math.floor(box.max.z / size); z++) {
      for (let y = Math.floor(box.min.y / size); y <= Math.floor(box.max.y / size); y++) {
        for (let x = Math.floor(box.min.x / size); x <= Math.floor(box.max.x / size); x++) visit(x + ',' + y + ',' + z)
      }
    }
  }
  for (const [i, face] of faceB.entries()) cells(face.box, key => {
    const bucket = bins.get(key)
    if (bucket) bucket.push(i)
    else bins.set(key, [i])
  })
  const ray = new Ray()
  const hit = new Vector3()
  const intersects = (a: Vector3[], b: Vector3[]) => a.some((p, i) => {
    ray.origin.copy(p)
    ray.direction.copy(a[(i + 1) % 3]).sub(p)
    const length = ray.direction.length()
    if (length < 1e-8) return false
    ray.direction.divideScalar(length)
    return ray.intersectTriangle(b[0], b[1], b[2], false, hit) !== null && hit.distanceToSquared(p) <= (length + 1e-7) ** 2
  })
  let intersectionPairs = 0
  const crossing: number[] = []
  for (const [triangle, face] of faceA.entries()) {
    const candidates = new Set<number>()
    cells(face.box, key => { for (const i of bins.get(key) ?? []) candidates.add(i) })
    let intersectsHead = false
    for (const index of candidates) {
      const skin = faceB[index]
      if (face.box.intersectsBox(skin.box) && (intersects(face.points, skin.points) || intersects(skin.points, face.points))) {
        intersectionPairs++
        intersectsHead = true
      }
    }
    if (intersectsHead) crossing.push(triangle)
  }
  return { intersectionPairs, triangles: crossing }
}
