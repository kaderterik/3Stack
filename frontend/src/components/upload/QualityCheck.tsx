import { Check, Circle, Clock3, ExclamationMark } from 'lucide-react'
import type { QualityCriterion, QualityReport } from '../../types/photo'

const checks: { id: QualityCriterion; label: string; shortLabel: string; success: string }[] = [
  { id: 'angle', label: 'Açı kontrolü', shortLabel: 'Açı', success: 'Açı Uygun' },
  { id: 'face', label: 'Yüz tespiti', shortLabel: 'Yüz tespiti', success: 'Yüz Tespit Edildi' },
  { id: 'resolutionAndLight', label: 'Çözünürlük ve ışık kontrolü', shortLabel: 'Çözünürlük / ışık', success: 'Çözünürlük/Işık Yeterli' },
  { id: 'blurAndLight', label: 'Bulanıklık ve ışık kontrolü', shortLabel: 'Bulanıklık / ışık', success: 'Bulanıklık ve ışık uygun' },
]

const failureLabels: Record<QualityCriterion, string> = {
  angle: 'Açı uygun değil',
  face: 'Yüz tespit edilemedi',
  resolutionAndLight: 'Çözünürlük veya ışık yetersiz',
  blurAndLight: 'Bulanıklık veya ışık sorunu',
}

const localChecks = [
  ...checks.slice(0, 2),
  { id: 'resolutionAndLight', label: 'Yüz boyutu kontrolü', shortLabel: 'Yüz boyutu', success: 'Yüz Boyutu Yeterli' } as const,
]

export function QualityCheck({ report, analyzing, local }: { report?: QualityReport; analyzing: boolean; local?: boolean }) {
  return (
    <section className="quality" aria-label="Canlı Kalite Kontrol" aria-live="polite">
      <h4>Canlı Kalite Kontrol</h4>
      <ul className="quality-list">
        {(local ? localChecks : checks).map(({ id, label, shortLabel, success }) => {
          const result = report?.[id]
          const status = analyzing ? 'analyzing' : result?.status ?? 'waiting'
          const Icon = { success: Check, failure: ExclamationMark, waiting: Circle, analyzing: Clock3 }[status]
          const text = status === 'success' ? success : label
          const failure = result?.status === 'failure' && !analyzing ? result.message ?? failureLabels[id] : null
          return (
            <li key={id} className={`quality-row quality-row--${status}`}>
              <span className="quality-icon" aria-hidden="true"><Icon size={status === 'waiting' ? 15 : 16} strokeWidth={3} /></span>
              {failure ? <span>{failure}</span> : (
                <>
                  <span className="label-full">{text}</span>
                  <span className="label-compact" aria-hidden="true">{shortLabel}</span>
                </>
              )}
              {status === 'waiting' && <span className="sr-only">, bekleniyor</span>}
              {status === 'analyzing' && <span className="sr-only">, analiz ediliyor</span>}
            </li>
          )
        })}
      </ul>
    </section>
  )
}
