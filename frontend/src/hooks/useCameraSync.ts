import { useThree } from '@react-three/fiber'
import { useEffect, useRef, type ElementRef } from 'react'
import type { OrbitControls } from '@react-three/drei'
import { PerspectiveCamera, Spherical, Vector3 } from 'three'
import type { CameraAngle } from '../types/simulation'
import { setViewAngle } from '../utils/cameraAngles'

export const comparisonFov = 34
const defaultDistance = 6.45
export const comparisonTarget = new Vector3(0, -0.16, 0)

export function positionComparisonCamera(camera: PerspectiveCamera, angle: CameraAngle, radius = defaultDistance, target = comparisonTarget) {
  camera.position.setFromSpherical(setViewAngle(new Spherical(radius), angle)).add(target)
  camera.lookAt(target)
}

export const comparisonInitialPosition = new Vector3()
  .setFromSpherical(setViewAngle(new Spherical(defaultDistance), 'rightOblique'))
  .add(comparisonTarget).toArray()

export type ComparisonCameraSelection = { angle: CameraAngle; revision: number }

/** One OrbitControls instance drives every scissor region and comparison mode. */
export function useCameraSync(selection: ComparisonCameraSelection) {
  const controls = useRef<ElementRef<typeof OrbitControls>>(null)
  const { camera, invalidate } = useThree()

  useEffect(() => {
    const orbit = controls.current
    if (!(camera instanceof PerspectiveCamera) || !orbit) return
    const radius = Math.max(orbit.minDistance, camera.position.distanceTo(orbit.target))
    positionComparisonCamera(camera, selection.angle, radius, orbit.target)
    orbit.update()
    invalidate()
  }, [camera, selection, invalidate])

  return controls
}
