import type { CameraAngle, CameraCommand } from '../../types/simulation'

const views: { id: CameraAngle | 'rear'; label: string }[] = [
  { id: 'front', label: 'Ön' },
  { id: 'rightOblique', label: 'Sağ Çapraz' },
  { id: 'leftOblique', label: 'Sol Çapraz' },
  { id: 'rightProfile', label: 'Sağ Profil' },
  { id: 'leftProfile', label: 'Sol Profil' },
  { id: 'rear', label: 'Arka' },
  { id: 'underside', label: 'Alt (Burun Ucu)' },
]

export function QuickViewControls({ onCamera, disabled }: {
  onCamera: (action: CameraCommand['action']) => void
  disabled: boolean
}) {
  return (
    <section className="studio-quick-views" aria-labelledby="studio-quick-views">
      <h3 id="studio-quick-views">Hızlı Bakış Açıları</h3>
      <div className="studio-view-buttons">
        {views.map(({ id, label }) => (
          <button type="button" className="studio-button studio-view-button" key={id} disabled={disabled} onClick={() => onCamera(id)}>
            {label}
          </button>
        ))}
        <button type="button" className="studio-button studio-view-button studio-camera-reset" disabled={disabled} onClick={() => onCamera('reset')}>
          Kamerayı Sıfırla
        </button>
      </div>
    </section>
  )
}
