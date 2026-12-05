import { MathUtils, Spherical } from 'three'
import type { CameraAngle } from '../types/simulation'

export const cameraViews: readonly { key: CameraAngle; label: string; angles: readonly [number, number] }[] = [
  { key: 'front', label: 'Ön', angles: [0, 0] },
  { key: 'rightOblique', label: 'Sağ Çapraz', angles: [-45, 0] },
  { key: 'leftOblique', label: 'Sol Çapraz', angles: [45, 0] },
  { key: 'rightProfile', label: 'Sağ Profil', angles: [-90, 0] },
  { key: 'leftProfile', label: 'Sol Profil', angles: [90, 0] },
  { key: 'underside', label: 'Alt', angles: [0, -48] },
]

export function setViewAngle(spherical: Spherical, angle: CameraAngle | 'rear') {
  const [azimuth, elevation] = angle === 'rear' ? [180, 0] : cameraViews.find((view) => view.key === angle)!.angles
  spherical.theta = MathUtils.degToRad(azimuth)
  spherical.phi = MathUtils.degToRad(90 - elevation)
  return spherical.makeSafe()
}
