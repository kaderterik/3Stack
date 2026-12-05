import { OrbitControls } from '@react-three/drei'
import { useEffect, type RefObject } from 'react'
import { Spherical } from 'three'
import type { ElementRef } from 'react'
import type { CameraCommand } from '../../types/simulation'
import { setViewAngle } from '../../utils/cameraAngles'

export type OrbitRef = RefObject<ElementRef<typeof OrbitControls> | null>

export function CameraController({ controls, command, studio = false }: {
  controls: OrbitRef
  command?: CameraCommand
  studio?: boolean
}) {
  useEffect(() => {
    const orbit = controls.current
    if (!orbit || !command) return

    if (command.action === 'reset') {
      orbit.reset()
      return
    }

    const spherical = new Spherical().setFromVector3(orbit.object.position.clone().sub(orbit.target))
    if (command.action === 'zoom') {
      spherical.radius = Math.max(orbit.minDistance, spherical.radius * 0.82)
    } else {
      setViewAngle(spherical, command.action)
    }
    orbit.object.position.setFromSpherical(spherical.makeSafe()).add(orbit.target)
    orbit.update()
  }, [command, controls])

  return <OrbitControls ref={controls} makeDefault={studio} enableDamping={!studio} enablePan={false} minDistance={2.5} maxDistance={studio ? 12 : 10} />
}
