import type { MediaUpload } from '../../hooks/usePhotoUpload'
import { FileDropzone } from './FileDropzone'

type Props = { rightProfile: MediaUpload; leftProfile: MediaUpload; video?: MediaUpload }

const rightTitle = 'Sağ Profil (90°)'
const leftTitle = 'Sol Profil (90°)'
const videoTitle = 'Görüntülü Baş Döndürme Videosu (5-10 sn)'

export function OptionalUploads({ rightProfile, leftProfile, video }: Props) {
  return (
    <section className="panel" aria-labelledby="optional-title">
      <h2 id="optional-title" className="panel-title">İsteğe Bağlı Veriler</h2>
      <div className="optional-body">
        <div className="optional-profiles grid grid-cols-2">
          <div className="min-w-0">
            <h3>{rightTitle}</h3>
            <FileDropzone variant="profile" label={rightTitle} upload={rightProfile} />
          </div>
          <div className="min-w-0">
            <h3>{leftTitle}</h3>
            <FileDropzone variant="profile" label={leftTitle} upload={leftProfile} />
          </div>
        </div>
        {video && <div className="optional-video">
          <h3>
            <span className="label-full">{videoTitle}</span>
            <span className="label-compact" aria-hidden="true">Baş Döndürme (5-10 sn)</span>
          </h3>
          <FileDropzone variant="video" label={videoTitle} upload={video} />
        </div>}
      </div>
    </section>
  )
}
