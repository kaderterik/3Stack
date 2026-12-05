import { FingerprintPattern } from 'lucide-react'

export function TextureProgress({ value }: { value?: number }) {
  const percent = value === undefined ? undefined : Math.round(Math.max(0, Math.min(100, value)))

  return (
    <section className="rec-card rec-texture">
      <div className="rec-texture-heading">
        <h3><FingerprintPattern aria-hidden="true" /> Dokulama ve GLB Üretimi</h3>
        <span className="rec-texture-format">Doku Giydirme / .GLB Format</span>
        <span>{percent === undefined ? '—' : `%${percent}`}</span>
      </div>
      <div className="rec-texture-meter" role="progressbar" aria-label="Dokulama ilerlemesi" aria-valuenow={percent}>
        <div className="rec-texture-track">
          <div className="rec-texture-fill" style={{ width: `${percent ?? 0}%` }} />
        </div>
      </div>
    </section>
  )
}
