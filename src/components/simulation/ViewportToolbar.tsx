import { Image, Sun, ZoomIn } from 'lucide-react'
import type { ViewMode } from '../../types/simulation'

export function ViewportToolbar({ mode, lighting, onMode, onLight, onZoom, disabled }: {
  mode: ViewMode
  lighting: 'studio' | 'soft'
  onMode: (mode: ViewMode) => void
  onLight: () => void
  onZoom: () => void
  disabled: boolean
}) {
  return (
    <div className="studio-viewport-tools" role="group" aria-label="3D görünüm ayarları">
      <div className="studio-viewport-tool-row">
        <button type="button" className="studio-button" aria-pressed={lighting === 'soft'} title={lighting === 'studio' ? 'Yumuşak ışığa geç' : 'Stüdyo ışığına dön'} onClick={onLight} disabled={disabled}>
          <Sun size={17} aria-hidden="true" /> Işık
        </button>
        <button type="button" className="studio-button" onClick={onZoom} disabled={disabled}>
          <ZoomIn size={17} aria-hidden="true" /> Yakınlaş
        </button>
      </div>
      <label className="studio-button studio-mode-control">
        <Image size={17} aria-hidden="true" />
        <span>Görünüm Modu</span>
        <select aria-label="Görünüm Modu" value={mode} disabled={disabled} onChange={(event) => onMode(event.currentTarget.value as ViewMode)}>
          <option value="textured">Dokulu model</option>
          <option value="mesh">Mesh görünümü</option>
          <option value="wireframe">Wireframe görünümü</option>
        </select>
      </label>
    </div>
  )
}
