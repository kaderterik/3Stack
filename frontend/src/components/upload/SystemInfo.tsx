import { useEffect, useState } from 'react'
import type { PhotoApi } from '../../services/api'
import type { AnalysisStatus } from '../../types/photo'

const statusLabels: Record<AnalysisStatus, string> = {
  waiting: 'Bağlantı Bekleniyor',
  active: 'Aktif',
  unavailable: 'Bağlantı Kurulamadı',
}

export function SystemInfo({ api, demo, local }: { api: PhotoApi; demo: boolean; local?: boolean }) {
  const [status, setStatus] = useState<AnalysisStatus>('waiting')

  useEffect(() => {
    if (demo) return
    const controller = new AbortController()
    api.getAnalysisStatus(controller.signal)
      .then((result) => { if (!controller.signal.aborted) setStatus(result) })
      .catch(() => { if (!controller.signal.aborted) setStatus('unavailable') })
    return () => controller.abort()
  }, [api, demo])

  return (
    <section className="panel" aria-labelledby="system-title">
      <h2 id="system-title" className="panel-title">Sistem Bilgileri</h2>
      <div className="system-body">
        <p>Dosya Formatları: {local && !demo ? 'JPG, PNG' : 'JPG, PNG, MP4'} (Maks. 50MB)</p>
        <p aria-live="polite">
          Analiz Servisi: {demo ? 'Demo' : local ? 'Tarayıcıda (MediaPipe)' : statusLabels[status]}
        </p>
        {local && !demo && <p>Fotoğraflar bu cihazda işlenir.</p>}
      </div>
    </section>
  )
}
