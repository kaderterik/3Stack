export function MeasurementToggle({ checked, available, onToggle }: {
  checked: boolean
  available: boolean
  onToggle: () => void
}) {
  return (
    <button
      type="button" role="switch" aria-checked={checked} disabled={!available}
      className="compare-measure"
      title={available ? undefined : 'Doğrulanmış landmark ve ölçek bilgisi gerekiyor.'}
      onClick={onToggle}
    >
      Ölçüm Çizgileri <span aria-hidden="true" className="compare-switch" />
    </button>
  )
}
