export function DifferenceMapView({ range, scale }: { range: number; scale?: number }) {
  const amount = new Intl.NumberFormat('tr-TR', { maximumFractionDigits: 4 }).format(range * (scale ?? 1))
  return (
    <div className="compare-difference-legend" aria-label="İşaretli yüzey farkı ölçeği">
      <span>{range > 0 ? `−${amount}` : '0'}</span>
      <span className="compare-difference-gradient" aria-hidden="true" />
      <span>{range > 0 ? `+${amount}` : '0'} {scale ? 'mm' : 'model birimi'}</span>
    </div>
  )
}
