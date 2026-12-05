import type { CameraCommand, SimulationSession } from '../../types/simulation'
import { QuickViewControls } from './QuickViewControls'
import { ReferencePhotos } from './ReferencePhotos'

export function PatientViewPanel({ session, onCamera, cameraReady }: {
  session: SimulationSession
  onCamera: (action: CameraCommand['action']) => void
  cameraReady: boolean
}) {
  return (
    <section className="panel studio-patient-panel" aria-labelledby="studio-patient">
      <h2 id="studio-patient" className="panel-title">Hasta &amp; Görünüm</h2>
      <div className="studio-patient-body">
        <ReferencePhotos session={session} />
        <QuickViewControls onCamera={onCamera} disabled={!cameraReady} />
      </div>
    </section>
  )
}
