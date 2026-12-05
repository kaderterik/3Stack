import { BufferGeometry, Float32BufferAttribute, Vector3 } from 'three'
import canonicalFace from '../assets/mediapipe/canonical_face_model.obj?raw'
import type { FaceLandmark } from '../types/reconstruction'
import type { FacePhoto } from './facePhoto'

const triangles: number[] = []
for (const line of canonicalFace.split('\n')) {
  if (line.startsWith('f ')) {
    for (const corner of line.trim().split(/\s+/).slice(1)) {
      triangles.push(Number(corner.split('/')[0]) - 1)
    }
  }
}

function align({ points, canvas, rotation }: FacePhoto) {
  const aspect = canvas.height / canvas.width
  const estimate = points.map(({ x, y, z }) => new Vector3(x, -y * aspect, -z))
  const origin = estimate[168].clone()
  const height = estimate[10].distanceTo(estimate[152])
  const inverse = rotation.clone().invert()
  if (!Number.isFinite(height) || height < 0.01) throw new Error('Yüz geometrisi hizalanamadı.')
  return estimate.map((point) => point.sub(origin).applyQuaternion(inverse).divideScalar(height))
}

export function fitFaceMesh(photos: readonly FacePhoto[]) {
  const aligned = photos.map(align)
  const landmarks: FaceLandmark[] = aligned[0].map((front, index) => {
    const right = aligned[1][index]
    const left = aligned[2][index]
    return [
      front.x * 0.6 + (left.x + right.x) * 0.2,
      front.y * 0.6 + (left.y + right.y) * 0.2,
      front.z * 0.4 + (left.z + right.z) * 0.3,
    ]
  })

  const geometry = new BufferGeometry()
  geometry.setIndex(triangles)
  geometry.setAttribute('position', new Float32BufferAttribute(landmarks.flat(), 3))
  geometry.computeVertexNormals()
  return { geometry, landmarks }
}
