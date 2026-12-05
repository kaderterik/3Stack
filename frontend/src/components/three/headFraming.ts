import { Box3, Matrix4, Quaternion, Vector3, type Object3D } from 'three'
import type { ModelCoordinates } from '../../types/simulation'

function axis(value: ModelCoordinates['up']) {
  const vector = new Vector3()
  vector[value[1].toLowerCase() as 'x' | 'y' | 'z'] = value.startsWith('-') ? -1 : 1
  return vector
}

export function headOrientation(coordinates?: ModelCoordinates) {
  const result = new Quaternion()
  if (coordinates) {
    const up = axis(coordinates.up)
    const forward = axis(coordinates.forward)
    const right = new Vector3().crossVectors(up, forward)
    if (right.lengthSq() === 1) result.setFromRotationMatrix(new Matrix4().makeBasis(right, up, forward).invert())
  }
  return result
}

export function getHeadFrame(root: Object3D, height: number, coordinates?: ModelCoordinates) {
  const bounds = new Box3().setFromObject(root)
  const dimensions = bounds.getSize(new Vector3())
  const greatest = Math.max(dimensions.y, dimensions.x * 0.93, dimensions.z)
  if (bounds.isEmpty() || !Number.isFinite(greatest) || greatest <= 0) throw new Error('3D modelde görünür geometri bulunamadı.')

  const center = coordinates?.target
    ? new Vector3(...coordinates.target).applyQuaternion(root.quaternion)
    : bounds.getCenter(new Vector3())
  return { center: center.negate(), scale: height / greatest }
}
