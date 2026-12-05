import type { ComparisonMode } from '../../types/comparison'
import { MeasurementToggle } from './MeasurementToggle'

const options: { mode: ComparisonMode; label: string }[] = [
  { mode: 'side', label: 'Yan Yana' },
  { mode: 'curtain', label: 'Perde' },
  { mode: 'overlay', label: 'Saydam Üst Üste' },
  { mode: 'difference', label: 'Fark Haritası' },
]

export function ComparisonToolbar({ selected, aligned, differenceAvailable, measureAvailable, showMeasurements, onMode, onToggle }: {
  selected: ComparisonMode
  aligned: boolean
  differenceAvailable: boolean
  measureAvailable: boolean
  showMeasurements: boolean
  onMode: (mode: ComparisonMode) => void
  onToggle: () => void
}) {
  return (
    <div className="compare-toolbar">
      <div className="compare-mode-buttons" role="group" aria-label="Karşılaştırma modu">
        {options.map(({ mode, label }) => {
          const unavailable = mode === 'difference' ? !differenceAvailable : mode !== 'side' && !aligned
          return (
            <button
              key={mode} type="button" aria-pressed={mode === selected} disabled={unavailable}
              title={unavailable ? mode === 'difference' ? 'Doğrulanmış yüzey farkı verisi gerekiyor.' : 'Doğrulanmış model hizalaması gerekiyor.' : undefined}
              onClick={() => onMode(mode)}
            >
              {label}
            </button>
          )
        })}
      </div>
      <MeasurementToggle checked={showMeasurements} available={measureAvailable} onToggle={onToggle} />
    </div>
  )
}
