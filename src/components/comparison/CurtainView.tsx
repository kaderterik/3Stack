import { MoveHorizontal } from 'lucide-react'
import type { PointerEvent, RefObject } from 'react'

export function CurtainView({ value, onValue, viewport }: {
  value: number
  onValue: (value: number) => void
  viewport: RefObject<HTMLDivElement | null>
}) {
  const update = (event: PointerEvent<HTMLDivElement>) => {
    const bounds = viewport.current?.getBoundingClientRect()
    if (bounds) onValue(Math.round(Math.max(0, Math.min(100, (event.clientX - bounds.left) / bounds.width * 100))))
  }

  return (
    <div className="compare-split-line compare-curtain">
      <div
        tabIndex={0} role="slider" aria-label="Perde konumu"
        aria-valuemin={0} aria-valuemax={100} aria-valuenow={value} aria-valuetext={`Yüzde ${value}`}
        className="compare-curtain-handle"
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId)
          update(event)
        }}
        onPointerMove={(event) => {
          if (event.currentTarget.hasPointerCapture(event.pointerId)) update(event)
        }}
        onKeyDown={(event) => {
          const next = event.key === 'Home' ? 0 : event.key === 'End' ? 100
            : event.key === 'ArrowLeft' || event.key === 'ArrowDown' ? Math.max(0, value - 2)
            : event.key === 'ArrowRight' || event.key === 'ArrowUp' ? Math.min(100, value + 2) : undefined
          if (next !== undefined) {
            event.preventDefault()
            onValue(next)
          }
        }}
      >
        <MoveHorizontal size={21} aria-hidden="true" />
      </div>
    </div>
  )
}
