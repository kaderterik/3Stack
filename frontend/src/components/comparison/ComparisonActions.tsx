import { ArrowLeft } from 'lucide-react'
import { Link } from 'react-router-dom'

export function ComparisonActions({ simulationTo, canZip, hasEdited, onZip }: {
  simulationTo: string
  canZip: boolean
  hasEdited: boolean
  onZip: () => void
}) {
  return (
    <div className="compare-actions">
      <Link to={simulationTo} className="compare-back"><ArrowLeft size={17} aria-hidden="true" /> Düzenlemeye Dön</Link>
      <button
        type="button" className="compare-zip" disabled={!canZip}
        title={hasEdited ? undefined : 'ZIP için tamamlanmış bir düzenlenmiş model gerekiyor.'}
        onClick={onZip}
      >
        Tümünü İndir (.ZIP)
      </button>
    </div>
  )
}
