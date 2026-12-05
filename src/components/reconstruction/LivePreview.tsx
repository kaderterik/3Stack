import { Box, LoaderCircle } from 'lucide-react'
import { lazy, Suspense, useCallback, useState } from 'react'
import type { HeadModel, ReconstructionStatus } from '../../types/reconstruction'

const HeadModelViewer = lazy(() => import('../three/HeadModelViewer'))

const previewCaption: Record<ReconstructionStatus, string> = {
  idle: 'Model oluşturma servisi bağlantı bekliyor.',
  queued: 'Model oluşturma isteği sırada.',
  processing: '3D Mesh ve Geometri İnşa Ediliyor...',
  completed: '3D model hazır.',
  failed: '3D model oluşturulamadı.',
}

type PreviewProps = {
  model?: HeadModel
  status: ReconstructionStatus
  onModelLoaded: (url: string | null) => void
}

export function LivePreview({ model, status, onModelLoaded }: PreviewProps) {
  const [load, setLoad] = useState<{ url: string; status: 'loaded' | 'error' }>()
  const url = model?.url
  const current = load?.url === url ? load?.status : undefined
  const onReady = useCallback(() => {
    if (!url) return
    setLoad({ url, status: 'loaded' })
    onModelLoaded(url)
  }, [onModelLoaded, url])
  const onError = useCallback(() => {
    if (!url) return
    setLoad({ url, status: 'error' })
    onModelLoaded(null)
  }, [onModelLoaded, url])

  return (
    <section className="panel rec-preview-panel" aria-labelledby="rec-preview-title">
      <h2 className="panel-title" id="rec-preview-title">Canlı Önizleme</h2>
      <div className="rec-preview-body">
        <h3>3D Rekonstrüksiyon Önizleme</h3>
        <div className="rec-viewport">
          {model && current !== 'error' && (
            <Suspense fallback={null}>
              <HeadModelViewer key={url} model={model} onReady={onReady} onError={onError} />
            </Suspense>
          )}
          {current !== 'loaded' && (
            <div className="rec-viewer-message" role={current === 'error' ? 'alert' : 'status'}>
              {model && current !== 'error' ? <LoaderCircle aria-hidden="true" /> : <Box aria-hidden="true" />}
              <span>{current === 'error' ? '3D model görüntülenemedi.' : model ? '3D model yükleniyor…' : '3D model çıktısı bekleniyor.'}</span>
            </div>
          )}
          <span className="rec-resolution">Çözünürlük: {model?.resolution ?? '—'}</span>
          <p className="rec-preview-caption">{previewCaption[status]}</p>
        </div>
      </div>
    </section>
  )
}
