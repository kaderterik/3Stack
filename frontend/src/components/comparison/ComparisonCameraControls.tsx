import type { CameraAngle } from '../../types/simulation'
import { cameraViews } from '../../utils/cameraAngles'

export function ComparisonCameraControls({ active, disabled, onAngle }: {
  active: CameraAngle | null
  disabled: boolean
  onAngle: (value: CameraAngle) => void
}) {
  return (
    <div className="compare-angles" role="group" aria-label="Kamera açıları">
      {cameraViews.map(({ key, label }) => (
        <button key={key} type="button" disabled={disabled} aria-pressed={key === active} onClick={() => onAngle(key)}>{label}</button>
      ))}
    </div>
  )
}
