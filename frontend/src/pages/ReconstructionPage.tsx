import { ArrowRight, Timer } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { Header } from '../components/layout/Header'
import { LivePreview } from '../components/reconstruction/LivePreview'
import { PersonalNoseEditor } from '../components/reconstruction/PersonalNoseEditor'
import { usePatientSession } from '../context/PatientSessionContext'
import { isReconstructionDemoEnabled, reconstructionDemo } from '../mocks/reconstructionMock'
import { angleLabels } from '../services/facePhoto'
import type { HeadModel, ReconstructionJob } from '../types/reconstruction'
import '../styles/reconstruction.css'

type Props = {
  onContinue?: (model: HeadModel) => void
}

function ReconstructionTimer({ status, startedAt, elapsedSeconds }: Pick<ReconstructionJob, 'status' | 'startedAt' | 'elapsedSeconds'>) {
  const running = status === 'queued' || status === 'processing'
  const [now, setNow] = useState(() => performance.now())

  useEffect(() => {
    if (!running || startedAt === undefined) return
    const tick = () => setNow(performance.now())
    tick()
    const interval = window.setInterval(tick, 1000)
    return () => window.clearInterval(interval)
  }, [running, startedAt])

  const seconds = Math.floor(Math.max(0, running ? (now - (startedAt ?? now)) / 1000 : elapsedSeconds ?? 0))
  return (
    <div className="rec-timer">
      <Timer size={16} aria-hidden="true" />
      <span>{status === 'completed' ? 'Toplam süre' : 'Geçen süre'}</span>
      <time dateTime={`PT${seconds}S`}>{seconds} sn</time>
    </div>
  )
}

export default function ReconstructionPage({ onContinue }: Props) {
  const [params] = useSearchParams()
  const navigate = useNavigate()
  const demo = params.get('demo') === '1' && isReconstructionDemoEnabled()
  const { reconstruction, reconstructionJob, beginSimulation, personalHead, savePersonalHead } = usePatientSession()
  const job = demo ? reconstructionDemo : reconstructionJob
  const original = (!demo ? personalHead?.model : undefined) ?? job.model
  const model = original ?? job.intermediateModel
  const [loadedUrl, setLoadedUrl] = useState<string | null>(null)
  const [savingPersonalHead, setSavingPersonalHead] = useState(false)
  const needsReview = !demo && job.flameDraft?.fit.editing?.requiresReview === true && !personalHead
  const ready = job.status === 'completed' && original?.url === loadedUrl && !savingPersonalHead && !needsReview
  const inProgress = job.status === 'processing' || job.status === 'queued'
  const canOpen = demo || Boolean(reconstruction)
  const hairMessage = original?.hairStatus === 'estimated'
    ? ' Arka saç hacmi fotoğraflardan yaklaşık tamamlandı.'
    : original?.hairStatus === 'no-reliable-visible-hair'
      ? ' Fotoğraflarda güvenilir saç alanı bulunamadı.'
      : original?.hairStatus ? ' Saç geometrisi eklenemedi.' : ''
  const completedMessage = original?.engine === 'flame'
    ? 'FLAME kafa modeli hazır. Görünmeyen bölgeler model tarafından tahmin edildi.' + hairMessage
    : original?.coverage === 'estimated-head'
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
          {!demo && (inProgress || job.elapsedSeconds !== undefined) && (
            <ReconstructionTimer key={reconstruction?.id} status={job.status} startedAt={job.startedAt} elapsedSeconds={job.elapsedSeconds} />
          )}
          {demo && (
            <a className="rec-demo-label" href={`${import.meta.env.BASE_URL}demo-head/ATTRIBUTION.txt`} target="_blank" rel="noreferrer" title="Demo taraması ve lisansı">Demo</a>
          )}
        </div>
        <p className="page-description" role={job.status === 'failed' ? 'alert' : undefined}>
          {inProgress && '3D model oluşturuluyor…'}
          {job.status === 'completed' && (needsReview
            ? 'Burun eşleşmesi kalite sınırını aştı. Simülasyondan önce başlangıç burnunu inceleyip düzeltin.'
            : completedMessage)}
          {!inProgress && job.status !== 'completed' && (job.error ?? 'Model oluşturma işlemi bekleniyor.')}
        </p>

        {job.usedProfiles && job.usedProfiles.length > 0 && (
          <p className="page-description" role="status">{job.usedProfiles.map(view => angleLabels[view]).join(' ve ')} modele dahil edildi.</p>
        )}
        {job.profileWarnings?.map((warning) => <p className="page-description" role="status" key={warning}>{warning}</p>)}
        <LivePreview model={model} status={job.status} onModelLoaded={setLoadedUrl} />
        {!demo && job.status === 'completed' && job.flameDraft && (
          <PersonalNoseEditor key={job.jobId} draft={job.flameDraft} saved={personalHead?.values}
            onSave={savePersonalHead} onBusy={setSavingPersonalHead} />
        )}
        <div className="rec-actions">
          <p>Simülasyon ameliyat sonucunu garanti etmez.</p>
          <button className="model-button rec-continue" type="button" disabled={!ready} onClick={() => {
            if (!ready || !original) return
            beginSimulation(original)
            onContinue?.(original)
            navigate('/simulation')
          }}>
            Burun Simülasyonuna Başla <ArrowRight size={19} aria-hidden="true" />
          </button>
        </div>
      </main>
    </>
  )
}
