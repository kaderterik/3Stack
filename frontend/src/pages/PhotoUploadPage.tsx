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

export function PhotoUploadPage({ api = photoApi }: { api?: PhotoApi }) {
  const [params] = useSearchParams()
  const navigate = useNavigate()
  const demo = params.get('demo') === '1'
  const { front, rightOblique, leftOblique, rightProfile, leftProfile, video, beginReconstruction } = usePatientSession()
  const canCreateModel = [front, rightOblique, leftOblique].every(({ file, validating }) => file && !validating)

  function handleCreateModel() {
    if (!canCreateModel || !front.file || !rightOblique.file || !leftOblique.file) return
    beginReconstruction({
      photos: { front: front.file, rightOblique: rightOblique.file, leftOblique: leftOblique.file },
      optional: { rightProfile: rightProfile.file, leftProfile: leftProfile.file, video: video.file },
    })
    navigate(demo && isReconstructionDemoEnabled() ? '/reconstruction?demo=1' : '/reconstruction')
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
              <PhotoUploadCard view="front" title="Ön Görünüm (0°)" guide={frontGuide} upload={front} demo={demo} analyzePhoto={api.analyzePhoto} />
              <PhotoUploadCard view="rightOblique" title="Sağ Çapraz Görünüm (45°)" guide={rightGuide} upload={rightOblique} demo={demo} analyzePhoto={api.analyzePhoto} />
              <PhotoUploadCard view="leftOblique" title="Sol Çapraz Görünüm (45°)" guide={leftGuide} upload={leftOblique} demo={demo} analyzePhoto={api.analyzePhoto} />
            </div>
          </section>

          <aside className="side-panel flex min-w-0 flex-col">
            <OptionalUploads rightProfile={rightProfile} leftProfile={leftProfile} video={video} />
            <SystemInfo api={api} demo={demo} />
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
