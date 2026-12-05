import { RotateCcw, type LucideIcon } from 'lucide-react'
import { useId, useRef, type CSSProperties } from 'react'
import type { ParameterRange } from '../../types/simulation'

const rangeKeys = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown'])

export function NoseParameterSlider({ label, range, value, enabled, icon: Icon, onChange, onCommit, onReset }: {
  label: string
  range: ParameterRange
  value: number
  enabled: boolean
  icon: LucideIcon
  onChange: (value: number) => void
  onCommit: () => void
  onReset: () => void
}) {
  const id = useId()
  const editing = useRef(false)
  const percent = (value - range.min) / (range.max - range.min) * 100
  const name = range.unit ? `${label} (${range.unit})` : label
  const formatted = enabled ? `${value > 0 ? '+' : ''}${value}` : '—'

  function finish() {
    if (!editing.current) return
    editing.current = false
    onCommit()
  }

  return (
    <div className="studio-slider">
      <div className="studio-slider-heading">
        <Icon aria-hidden="true" size={20} strokeWidth={1.45} />
        <label htmlFor={id}>{name} <span aria-hidden="true">[{formatted}]</span></label>
        <button type="button" className="studio-icon-button" aria-label={`${label} sıfırla`} disabled={!enabled || value === 0} onClick={onReset}>
          <RotateCcw size={18} aria-hidden="true" />
        </button>
      </div>
      <div className="studio-slider-track-row">
        <input
          id={id}
          type="range"
          min={range.min}
          max={range.max}
          step={range.step}
          value={value}
          disabled={!enabled}
          aria-valuetext={`${formatted}${range.unit ? ` ${range.unit}` : ''}`}
          style={{ '--studio-slider-fill': `${percent}%` } as CSSProperties}
          onPointerDown={() => { editing.current = true }}
          onPointerUp={finish}
          onPointerCancel={finish}
          onLostPointerCapture={finish}
          onKeyDown={(event) => { if (rangeKeys.has(event.key)) editing.current = true }}
          onKeyUp={(event) => { if (rangeKeys.has(event.key)) finish() }}
          onBlur={finish}
          onChange={(event) => {
            onChange(event.currentTarget.valueAsNumber)
            if (!editing.current) onCommit()
          }}
        />
        <button type="button" className="studio-reset-text" aria-label={`${label} değerini sıfırla`} disabled={!enabled || value === 0} onClick={onReset}>
          Sıfırla
        </button>
      </div>
    </div>
  )
}
