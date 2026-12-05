import { ArrowRight } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { Header } from '../components/layout/Header'
import { AnalysisPanel } from '../components/reconstruction/AnalysisPanel'
import { LivePreview } from '../components/reconstruction/LivePreview'
import { usePatientSession } from '../context/PatientSessionContext'
import { useReconstruction } from '../hooks/useReconstruction'
import { isReconstructionDemoEnabled, reconstructionDemo } from '../mocks/reconstructionMock'
import type { ReconstructionService } from '../services/reconstructionService'
import type { HeadModel } from '../types/reconstruction'
import '../styles/reconstruction.css'

type Props = {
  service?: ReconstructionService
  onContinue?: (model: HeadModel) => void
}

export default function ReconstructionPage({ service, onContinue }: Props) {
  const [params] = useSearchParams()
  const navigate = useNavigate()
  const demo = params.get('demo') === '1' && isReconstructionDemoEnabled()
  const { reconstruction, beginSimulation } = usePatientSession()
  const realJob = useReconstruction(demo ? null : reconstruction, service)
  const job = demo ? reconstructionDemo : realJob
  const model = job.model ?? job.intermediateModel
  const [loadedUrl, setLoadedUrl] = useState<string | null>(null)
  const ready = job.status === 'completed' && job.model?.url === loadedUrl
  const inProgress = job.status === 'processing' || job.status === 'queued'
  const canOpen = demo || Boolean(reconstruction)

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
        <p className="page-description">
          {inProgress ? 'Yapay zekâ 3D yüz modelleme işlemi devam ediyor...' : job.status === 'completed' ? '3D yüz modelleme işlemi tamamlandı.' : job.error ?? 'Yapay zekâ 3D yüz modelleme servisi bağlantı bekliyor.'}
        </p>

        <div className="rec-layout">
          <AnalysisPanel job={job} demo={demo} />
          <div className="rec-right">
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
          </div>
        </div>
      </main>
    </>
  )
}
