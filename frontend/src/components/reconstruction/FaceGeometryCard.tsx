import { ArrowLeftRight, Hourglass, ScanFace } from 'lucide-react'
import type { StageStatus } from '../../types/reconstruction'

const statusText: Record<StageStatus, string> = {
  pending: 'Bekleniyor',
  processing: 'Hizalanıyor',
  completed: 'Hizalama tamamlandı',
  failed: 'Hizalama başarısız',
}

export function FaceGeometryCard({ image, status = 'pending', matched }: {
  image?: string
  status?: StageStatus
  matched?: number
}) {
  return (
    <section className="rec-card rec-face-card">
      <h3 className="rec-card-title">
        <Hourglass aria-hidden="true" />
        <span className="label-full">Yüz Geometrisi &amp; Noktaları (F2-F3)</span>
        <span className="label-compact" aria-hidden="true">Yüz Geometrisi (F2-F3)</span>
      </h3>
      <div className="rec-face-body">
        <div className="rec-face-art">
          {image ? (
            <>
              <img src={image} alt="Hizalama için iki yüz geometrisi önizlemesi" />
              <ArrowLeftRight className="rec-alignment-arrow" aria-hidden="true" />
            </>
          ) : <ScanFace className="rec-art-placeholder" aria-hidden="true" />}
        </div>
        <div className="rec-face-result">
          <p>MediaPipe &amp; FLAME 2023<br />{statusText[status]}</p>
          {matched !== undefined && <p className="rec-landmark-count">{matched} Nokta Eşleştirildi</p>}
        </div>
      </div>
    </section>
  )
}
