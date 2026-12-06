import type { ComparisonMode } from '../../types/comparison'

export function ComparisonToolbar({ selected, aligned, onMode }: {
  selected: ComparisonMode
  aligned: boolean
  onMode: (mode: ComparisonMode) => void
}) {
  return (
    <div className="compare-toolbar">
      <div className="compare-mode-buttons" role="group" aria-label="Karşılaştırma modu">
        <button type="button" aria-pressed={selected === 'side'} onClick={() => onMode('side')}>Yan Yana</button>
        <button type="button" aria-pressed={selected === 'curtain'} disabled={!aligned}
          title={aligned ? undefined : 'Doğrulanmış model hizalaması gerekiyor.'} onClick={() => onMode('curtain')}>Perde</button>
      </div>
    </div>
  )
}
