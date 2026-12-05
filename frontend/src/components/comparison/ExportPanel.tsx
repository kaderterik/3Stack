import { Download } from 'lucide-react'
import { useState } from 'react'
import type { ExportKind } from '../../types/export'

export function ExportPanel({ ready, hasEdited, busy, error, onExport }: {
  ready: boolean
  hasEdited: boolean
  busy?: ExportKind
  error?: string
  onExport: (kind: ExportKind) => void
}) {
  const [showFormats, setShowFormats] = useState(false)
  const disabled = !ready || Boolean(busy)
  const commands: { kind: 'original' | 'edited' | 'parameters'; label: string }[] = [
    { kind: 'original', label: 'Orijinal 3D Model (.GLB)' },
    { kind: 'edited', label: 'Düzenlenmiş 3D Model (.GLB)' },
    { kind: 'parameters', label: 'Parametre Verisi (.JSON)' },
  ]

  return (
    <section className="panel compare-export-panel" aria-labelledby="compare-export-title" aria-busy={Boolean(busy)}>
      <div className="panel-title compare-export-heading">
        <h2 id="compare-export-title">Dışa Aktar</h2>
        {busy && <p className="compare-export-status" role="status">Dosya hazırlanıyor…</p>}
      </div>
      <div className="compare-export-list" onKeyDown={(event) => { if (event.key === 'Escape') setShowFormats(false) }}>
        {commands.map(({ kind, label }) => (
          <button
            key={kind} type="button" className="compare-export-button"
            disabled={disabled || (kind === 'edited' && !hasEdited)}
            title={kind === 'edited' && !hasEdited ? 'Uygulanmış bir 3D düzenleme gerekiyor.' : undefined}
            onClick={() => onExport(kind)}
          >
            <span>{label}</span><Download size={20} aria-hidden="true" />
          </button>
        ))}
        <div className="compare-formats">
          <button
            type="button" className="compare-export-button" disabled={disabled}
            aria-expanded={showFormats && !disabled} onClick={() => setShowFormats(!showFormats)}
          >
            <span>6 Açı Karşılaştırma Paftası (.PNG / .PDF)</span><Download size={20} aria-hidden="true" />
          </button>
          {showFormats && !disabled && (
            <div role="group" aria-label="Pafta dosya biçimi" className="compare-format-options">
              {(['png', 'pdf'] as const).map((format) => (
                <button type="button" key={format} onClick={() => { setShowFormats(false); onExport(format) }}>
                  {format.toUpperCase()} indir
                </button>
              ))}
            </div>
          )}
        </div>
        {error && <p className="compare-export-status compare-export-error" role="alert">{error}</p>}
      </div>
    </section>
  )
}
