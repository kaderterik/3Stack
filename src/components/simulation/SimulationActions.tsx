import { ArrowRight } from 'lucide-react'

export function SimulationActions({ canUndo, changed, canCompare, onUndo, onReset, onCompare }: {
  canUndo: boolean
  changed: boolean
  canCompare: boolean
  onUndo: () => void
  onReset: () => void
  onCompare: () => void
}) {
  return (
    <div className="studio-actions">
      <button type="button" className="studio-button" disabled={!canUndo} onClick={onUndo}>Geri Al</button>
      <button type="button" className="studio-button studio-action-reset" disabled={!changed} onClick={onReset}>Sıfırla</button>
      <button type="button" className="studio-button studio-action-compare" disabled={!canCompare} onClick={onCompare}>
        Karşılaştırmaya Geç <ArrowRight size={19} aria-hidden="true" />
      </button>
    </div>
  )
}
