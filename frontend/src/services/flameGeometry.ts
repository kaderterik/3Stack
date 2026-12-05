import { BufferGeometry, Float32BufferAttribute, Vector3 } from 'three'

export function makeFlameGeometry(vertices: Float32Array, triangles: Uint32Array) {
  const positions = Array.from(vertices)
  const indices = Array.from(triangles)
  const edges = new Map<number, [number, number]>()
  const count = vertices.length / 3
  for (let i = 0; i < indices.length; i += 3) {
    const [a, b, c] = indices.slice(i, i + 3)
    for (const [from, to] of [[a, b], [b, c], [c, a]]) {
      const key = Math.min(from, to) * count + Math.max(from, to)
      if (edges.has(key)) edges.delete(key)
      else edges.set(key, [from, to])
    }
  }

  // The official skin topology has two open loops, under the neck and inside the mouth.
  const boundary = new Map(edges.values())
  let mouthRange: readonly [number, number] | undefined
  const vertex = new Vector3()
  while (boundary.size) {
    const first = boundary.keys().next().value!
    const loop = [first]
    let next = boundary.get(first)
    boundary.delete(first)
    while (next !== undefined && next !== first) {
      loop.push(next)
      const following = boundary.get(next)
      boundary.delete(next)
      next = following
    }
    if (next !== first || loop.length < 3) continue

    const center = new Vector3()
    loop.forEach((index) => center.add(vertex.fromArray(vertices, index * 3)))
    center.divideScalar(loop.length)
    const mouth = center.z > 0.02 && center.y > -0.09
    const mouthStart = positions.length / 3
    if (mouth) {
      // Recess the closure behind the lips so the opening keeps its depth.
      for (const index of loop) {
        vertex.fromArray(vertices, index * 3).lerp(center, 0.28)
        positions.push(vertex.x, vertex.y, vertex.z - 0.009)
      }
      center.z -= 0.014
    }
    const cap = positions.length / 3
    if (mouth) mouthRange = [mouthStart, cap]
    positions.push(center.x, center.y, center.z)
    for (let i = 0; i < loop.length; i++) {
      const j = (i + 1) % loop.length
      if (mouth) {
        const inner = mouthStart + i
        const innerNext = mouthStart + j
        indices.push(loop[j], loop[i], inner, loop[j], inner, innerNext, innerNext, inner, cap)
      } else {
        indices.push(loop[j], loop[i], cap)
      }
    }
  }
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return { geometry, mouthRange }
}
