import { useEffect, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import frontGuide from '../assets/face-front.svg'
import leftGuide from '../assets/face-left-45.svg'
import rightGuide from '../assets/face-right-45.svg'
import { Header } from '../components/layout/Header'
import { OptionalUploads } from '../components/upload/OptionalUploads'
import { PhotoUploadCard } from '../components/upload/PhotoUploadCard'
import { SystemInfo } from '../components/upload/SystemInfo'
import { usePatientSession } from '../context/PatientSessionContext'
import { isReconstructionDemoEnabled } from '../mocks/reconstructionMock'
import { photoApi, type PhotoApi } from '../services/api'
import { flameAvailability } from '../services/flameClient'
import type { ReconstructionEngine } from '../types/reconstruction'

export function PhotoUploadPage({ api = photoApi, local = false }: { api?: PhotoApi; local?: boolean }) {
  const [params] = useSearchParams()
  const navigate = useNavigate()
  const demo = params.get('demo') === '1' && isReconstructionDemoEnabled()
  const chooseEngine = local && !demo
  const [engine, setEngine] = useState<ReconstructionEngine>('flame')
  const [flame, setFlame] = useState<'checking' | 'ready' | 'missing' | 'unavailable'>('checking')
  const { front, rightOblique, leftOblique, rightProfile, leftProfile, video, beginReconstruction } = usePatientSession()
  const useFlame = chooseEngine && engine === 'flame'
  const canCreateModel = (!useFlame || flame === 'ready')
    && [front, rightOblique, leftOblique].every(({ file, validating, error }) => file && !validating && !error)

  useEffect(() => {
    if (!chooseEngine) return
    const controller = new AbortController()
    flameAvailability(controller.signal).then((status) => {
      if (!controller.signal.aborted) setFlame(status)
    }).catch(() => {
      if (!controller.signal.aborted) setFlame('unavailable')
    })
    return () => controller.abort()
  }, [chooseEngine])

  function handleCreateModel() {
    if (!canCreateModel || !front.file || !rightOblique.file || !leftOblique.file) return
    if (demo) {
      navigate('/reconstruction?demo=1')
      return
    }
    beginReconstruction({
      photos: { front: front.file, rightOblique: rightOblique.file, leftOblique: leftOblique.file },
      optional: { rightProfile: rightProfile.file, leftProfile: leftProfile.file, video: video.file },
    }, chooseEngine ? engine : undefined)
    navigate('/reconstruction')
  }

  return (
    <>
      <Header />
      <main className="page">
        <div className="page-heading flex flex-wrap items-center">
          <h1>Fotoğraf Yükleme ve Ön Kontrol</h1>
          <span className="patient-label">Yeni Hasta Kaydı</span>
        </div>
        <p className="page-description">
          <span className="description-full">3D kafa modelinizin en gerçekçi şekilde oluşturulabilmesi için lütfen aşağıdaki açılardan üç adet net fotoğraf yükleyin. (Simülasyon ameliyat sonucunu garanti etmez.)</span>
          <span className="description-compact" aria-hidden="true">Önden ve iki çapraz açıdan üç net fotoğraf yükleyin. Simülasyon ameliyat sonucunu garanti etmez.</span>
        </p>

        <div className="upload-layout grid">
          <section aria-labelledby="required-title" className="required-panel">
            <h2 id="required-title" className="panel-title">Zorunlu Görünümler</h2>
            <div className="required-grid grid">
              <PhotoUploadCard view="front" title="Ön Görünüm (0°)" guide={frontGuide} upload={front} demo={demo} local={local} analyzePhoto={api.analyzePhoto} />
              <PhotoUploadCard view="rightOblique" title="Sağ Çapraz Görünüm (45°)" guide={rightGuide} upload={rightOblique} demo={demo} local={local} analyzePhoto={api.analyzePhoto} />
              <PhotoUploadCard view="leftOblique" title="Sol Çapraz Görünüm (45°)" guide={leftGuide} upload={leftOblique} demo={demo} local={local} analyzePhoto={api.analyzePhoto} />
            </div>
          </section>

          <aside className="side-panel flex min-w-0 flex-col">
            {(!local || demo) && <OptionalUploads rightProfile={rightProfile} leftProfile={leftProfile} video={video} />}
            {chooseEngine && (
              <section className="panel" aria-labelledby="model-engine-label">
                <h2 id="model-engine-label" className="panel-title">Geometri Modeli</h2>
                <div className="system-body">
                  <select
                    className="engine-select"
                    aria-labelledby="model-engine-label"
                    value={engine}
                    onChange={(event) => setEngine(event.target.value === 'basic' ? 'basic' : 'flame')}
                  >
                    <option value="flame">FLAME 2023 Open</option>
                    <option value="basic">Temel 360°</option>
                  </select>
                  {useFlame && <p role="status">
                    {flame === 'checking' && 'FLAME servisi kontrol ediliyor…'}
                    {flame === 'ready' && 'FLAME 2023 Open · PyTorch hazır.'}
                    {flame === 'missing' && 'FLAME model paketi henüz kurulmamış.'}
                    {flame === 'unavailable' && 'Yerel PyTorch FLAME servisine bağlanılamadı.'}
                  </p>}
                </div>
              </section>
            )}
            <SystemInfo api={api} demo={demo} local={local} />
            <div className="model-action">
              <button
                className="model-button"
                type="button"
                disabled={!canCreateModel}
                onClick={handleCreateModel}
              >
                3D Model Oluştur
              </button>
            </div>
          </aside>
        </div>
      </main>
    </>
  )
}
