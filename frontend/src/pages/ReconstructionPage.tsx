import { ArrowRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { Header } from '../components/layout/Header'
import { LivePreview } from '../components/reconstruction/LivePreview'
import { usePatientSession } from '../context/PatientSessionContext'
import { isReconstructionDemoEnabled, reconstructionDemo } from '../mocks/reconstructionMock'
import type { HeadModel } from '../types/reconstruction'
import '../styles/reconstruction.css'

type Props = {
  onContinue?: (model: HeadModel) => void
}

export default function ReconstructionPage({ onContinue }: Props) {
  const [params] = useSearchParams()
  const navigate = useNavigate()
  const demo = params.get('demo') === '1' && isReconstructionDemoEnabled()
  const { reconstruction, reconstructionJob, beginSimulation } = usePatientSession()
  const job = demo ? reconstructionDemo : reconstructionJob
  const model = job.model ?? job.intermediateModel
  const [loadedUrl, setLoadedUrl] = useState<string | null>(null)
  const ready = job.status === 'completed' && job.model?.url === loadedUrl
  const inProgress = job.status === 'processing' || job.status === 'queued'
  const canOpen = demo || Boolean(reconstruction)
  const completedMessage = job.model?.engine === 'flame'
    ? 'FLAME kafa modeli hazır. Görünmeyen bölgeler model tarafından tahmin edildi.'
    : job.model?.coverage === 'estimated-head'
      ? '360° kafa ve boyun modeli hazır. Görünmeyen bölgeler yüz oranlarına göre tamamlandı.'
      : '3D yüz modeli hazır.'

  useEffect(() => {
    if (!canOpen) return
    const previousTitle = document.title
    document.title = '3D Model Oluşturma | Rhinoplasty Simulation Platform'
    return () => { document.title = previousTitle }
  }, [canOpen])

  if (!canOpen) return <Navigate to="/" replace />

  return (
    <>
      <Header currentStep={2} uploadTo={demo ? '/?demo=1' : '/'} />
      <main className="page reconstruction-page">
        <div className="page-heading flex flex-wrap items-center">
          <h1>{inProgress ? '3D Model Oluşturuluyor' : job.status === 'completed' ? '3D Model Hazır' : '3D Model Oluşturma'}</h1>
          <span className="patient-label">Yeni Hasta Kaydı</span>
          {demo && (
            <a className="rec-demo-label" href={`${import.meta.env.BASE_URL}demo-head/ATTRIBUTION.txt`} target="_blank" rel="noreferrer" title="Demo taraması ve lisansı">Demo</a>
          )}
        </div>
        <p className="page-description" role={job.status === 'failed' ? 'alert' : undefined}>
          {inProgress && '3D model oluşturuluyor…'}
          {job.status === 'completed' && completedMessage}
          {!inProgress && job.status !== 'completed' && (job.error ?? 'Model oluşturma işlemi bekleniyor.')}
        </p>

        <LivePreview model={model} status={job.status} onModelLoaded={setLoadedUrl} />
        <div className="rec-actions">
          <p>Simülasyon ameliyat sonucunu garanti etmez.</p>
          <button className="model-button rec-continue" type="button" disabled={!ready} onClick={() => {
            if (!ready || !job.model) return
            beginSimulation(job.model)
            onContinue?.(job.model)
            navigate('/simulation')
          }}>
            Burun Simülasyonuna Başla <ArrowRight size={19} aria-hidden="true" />
          </button>
        </div>
      </main>
    </>
  )
}
