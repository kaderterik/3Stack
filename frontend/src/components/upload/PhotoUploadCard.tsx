import { useEffect, useId, useState } from 'react'
import type { MediaUpload } from '../../hooks/usePhotoUpload'
import type { PhotoApi } from '../../services/api'
import { demoQualityReport } from '../../services/photoService'
import type { QualityReport, RequiredView } from '../../types/photo'
import { FileDropzone } from './FileDropzone'
import { QualityCheck } from './QualityCheck'

type Props = {
  view: RequiredView
  title: string
  guide: string
  upload: MediaUpload
  demo: boolean
  local?: boolean
  analyzePhoto?: PhotoApi['analyzePhoto']
}

type Analysis = { file: File; report?: QualityReport; error?: string }

export function PhotoUploadCard({ view, title, guide, upload, demo, local, analyzePhoto }: Props) {
  const titleId = useId()
  const [analysis, setAnalysis] = useState<Analysis>()
  const { file, previewUrl } = upload
  const currentAnalysis = analysis?.file === file ? analysis : undefined

  useEffect(() => {
    if (demo || !file || !analyzePhoto) return
    const controller = new AbortController()
    analyzePhoto(file, view, controller.signal)
      .then((report) => {
        if (!controller.signal.aborted) setAnalysis({ file, report })
      })
      .catch(() => {
        if (!controller.signal.aborted) setAnalysis({ file, error: 'Fotoğraf analizi tamamlanamadı.' })
      })
    return () => controller.abort()
  }, [analyzePhoto, demo, file, view])

  return (
    <article className="photo-card" aria-labelledby={titleId}>
      <h3 id={titleId}>{title}</h3>
      <div className="photo-visual">
        <img
          className={previewUrl ? 'photo-preview' : undefined}
          src={previewUrl ?? guide}
          alt={previewUrl ? `${title} fotoğraf önizlemesi` : `${title} için yüz kılavuzu`}
        />
      </div>
      <FileDropzone label={title} variant="required" upload={upload} />
      <QualityCheck
        report={demo ? demoQualityReport(view) : currentAnalysis?.report}
        analyzing={!demo && Boolean(file && analyzePhoto && !currentAnalysis)}
        local={local && !demo}
      />
      {!demo && currentAnalysis?.error && <p className="upload-error" role="status">{currentAnalysis.error}</p>}
    </article>
  )
}
