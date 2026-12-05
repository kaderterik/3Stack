import { useEffect, useState } from 'react'
import type { PhotoApi } from '../../services/api'
import type { flameAvailability } from '../../services/flameClient'
import type { AnalysisStatus } from '../../types/photo'

export type FlameStatus = 'checking' | Awaited<ReturnType<typeof flameAvailability>>

const flameLabels: Record<FlameStatus, string> = {
  checking: 'Yerel FLAME servisi kontrol ediliyor…',
  ready: 'Yerel FLAME servisi hazır.',
  missing: 'FLAME model paketi henüz kurulmamış.',
  unavailable: 'Yerel FLAME servisine bağlanılamadı.',
}

const statusLabels: Record<AnalysisStatus, string> = {
  waiting: 'Bağlantı Bekleniyor',
  active: 'Aktif',
  unavailable: 'Bağlantı Kurulamadı',
}

export function SystemInfo({ api, demo, flame }: { api: PhotoApi; demo: boolean; flame?: FlameStatus }) {
  const [status, setStatus] = useState<AnalysisStatus>('waiting')
  const local = flame !== undefined

  useEffect(() => {
    if (demo || local) return
    const controller = new AbortController()
    api.getAnalysisStatus(controller.signal)
      .then((result) => { if (!controller.signal.aborted) setStatus(result) })
      .catch(() => { if (!controller.signal.aborted) setStatus('unavailable') })
    return () => controller.abort()
  }, [api, demo, local])

  return (
    <section className="panel" aria-labelledby="system-title">
      <h2 id="system-title" className="panel-title">3D Rekonstrüksiyon Sistemi</h2>
      <div className="system-body">
        {local ? (
          <>
            <p><strong>MediaPipe</strong> yüz noktalarını çıkarır. <strong>FLAME 2023 Open</strong> bu noktaları kullanarak üç açıdan ortak 3D kafa geometrisini oluşturur.</p>
            <p role="status">{flameLabels[flame]}</p>
          </>
        ) : (
          <p aria-live="polite">Analiz Servisi: {demo ? 'Demo' : statusLabels[status]}</p>
        )}
        <p>Dosya Formatları: {local ? 'JPG, PNG' : 'JPG, PNG, MP4'} (Maks. 50 MB)</p>
        {local && <p>Fotoğraflar bu cihazda işlenir.</p>}
      </div>
    </section>
  )
}
