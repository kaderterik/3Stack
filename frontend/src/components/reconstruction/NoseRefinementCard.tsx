import { Crosshair, Hourglass, ScanFace } from 'lucide-react'
import type { StageStatus } from '../../types/reconstruction'

const emptyStatus: Record<StageStatus, string> = {
  pending: 'Geometri bekleniyor',
  processing: 'Geometri işleniyor',
  completed: 'Önizleme bekleniyor',
  failed: 'İyileştirme başarısız',
}

export function NoseRefinementCard({ image, highlight = false, status = 'pending' }: {
  image?: string
  highlight?: boolean
  status?: StageStatus
}) {
  const Icon = highlight ? ScanFace : Hourglass
  return (
    <section className={`rec-card rec-nose-card${highlight ? ' rec-nose-card--highlight' : ''}`}>
      <h3 className="rec-card-title">
        <Icon aria-hidden="true" />
        <span className="label-full">Burun Bölgesi İyileştirme{!highlight && ' (F4)'}</span>
        <span className="label-compact" aria-hidden="true">{highlight ? 'Burun İyileştirme' : 'Burun Geometrisi (F4)'}</span>
      </h3>
      <div className="rec-nose-art">
        {image ? (
          <>
            <img src={image} alt={highlight ? 'Burun geometrisi yakın plan ölçüm görünümü' : 'Gri tonlarda burun geometrisi'} />
            {highlight && (
              <div className="rec-nose-markup" aria-hidden="true">
                <span className="rec-nose-measurement" />
                <Crosshair className="rec-crosshair rec-crosshair--large" />
                <Crosshair className="rec-crosshair rec-crosshair--small" />
                <span className="rec-nose-caption">Dorsal &amp; Tip Deformasyon</span>
                <span className="rec-nose-caption rec-nose-caption--short">Dorsal &amp; Tip Def</span>
              </div>
            )}
          </>
        ) : <span className="rec-stage-empty">{emptyStatus[status]}</span>}
      </div>
    </section>
  )
}
