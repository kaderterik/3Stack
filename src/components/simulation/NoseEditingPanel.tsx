import { ArrowLeftRight, ArrowUpDown, MoveHorizontal, MoveVertical, RotateCcw, RotateCw, Scaling, type LucideIcon } from 'lucide-react'
import type { NoseParameter, NoseParameters, ParameterRange, ParameterRanges } from '../../types/simulation'
import { NoseParameterSlider } from './NoseParameterSlider'

const controls: { key: NoseParameter; label: string; defaultRange: ParameterRange; icon: LucideIcon }[] = [
  { key: 'noseLength', label: 'Burun Uzunluğu', defaultRange: { min: -5, max: 5, step: 0.1 }, icon: MoveHorizontal },
  { key: 'tipProjection', label: 'Burun Ucu Projeksiyonu', defaultRange: { min: -5, max: 5, step: 0.1 }, icon: Scaling },
  { key: 'tipRotation', label: 'Burun Ucu Rotasyonu', defaultRange: { min: -15, max: 15, step: 1 }, icon: RotateCw },
  { key: 'bridgeHeight', label: 'Burun Köprüsü Yüksekliği', defaultRange: { min: -5, max: 5, step: 0.1 }, icon: ArrowUpDown },
  { key: 'noseWidth', label: 'Burun Genişliği', defaultRange: { min: -5, max: 5, step: 0.1 }, icon: ArrowLeftRight },
  { key: 'alarWidth', label: 'Burun Kanadı Genişliği', defaultRange: { min: -3, max: 3, step: 0.1 }, icon: MoveVertical },
]

export function validParameterRange(range?: ParameterRange): range is ParameterRange {
  return Boolean(range && Number.isFinite(range.min) && Number.isFinite(range.max)
    && Number.isFinite(range.step) && range.min <= 0 && range.max >= 0 && range.max > range.min
    && range.step > 0 && range.step <= range.max - range.min
    && Math.abs(Math.round(range.min / range.step) - range.min / range.step) < 1e-7)
}

type Props = {
  values: NoseParameters
  ranges?: ParameterRanges
  supported: readonly NoseParameter[]
  demo?: boolean
  changed: boolean
  note?: string
  error?: string
  onChange: (parameter: NoseParameter, value: number) => void
  onCommit: () => void
  onReset: (parameter?: NoseParameter) => void
}

export function NoseEditingPanel({ values, ranges, supported, demo, changed, note, error, onChange, onCommit, onReset }: Props) {
  return (
    <section className="panel studio-edit-panel" aria-labelledby="studio-edit-title">
      <h2 id="studio-edit-title" className="panel-title">
        Burun Düzenleme Araçları
        <button type="button" className="studio-icon-button" aria-label="Tüm burun ayarlarını sıfırla" disabled={!changed} onClick={() => onReset()}>
          <RotateCcw size={20} aria-hidden="true" />
        </button>
      </h2>
      <div className="studio-edit-body">
        {controls.map(({ key, label, defaultRange, icon }) => {
          const configured = ranges?.[key]
          const range = validParameterRange(configured) ? configured : defaultRange
          const enabled = Boolean(demo || (validParameterRange(configured) && supported.includes(key)))
          return <NoseParameterSlider
            key={key} label={label} range={range} value={values[key]} enabled={enabled} icon={icon}
            onChange={(value) => onChange(key, value)} onCommit={onCommit} onReset={() => onReset(key)}
          />
        })}
        {(note || error) && <p className="studio-edit-note" role={error ? 'alert' : undefined}>{error ?? note}</p>}
      </div>
    </section>
  )
}
