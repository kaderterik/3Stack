import { Check, Image } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { PhotoView } from '../../types/photo'
import type { SimulationSession } from '../../types/simulation'

const angles: readonly { key: PhotoView; label: string; image?: string }[] = [
  { key: 'front', label: 'Ön (0°)', image: 'studio-front.webp' },
  { key: 'rightOblique', label: 'Sağ (45°)', image: 'studio-right.webp' },
  { key: 'leftOblique', label: 'Sol (45°)', image: 'studio-left.webp' },
  { key: 'rightProfile', label: 'Sağ (90°)' },
  { key: 'leftProfile', label: 'Sol (90°)' },
]
const demoAsset = `${import.meta.env.BASE_URL}demo-head/`

export function ReferencePhotos({ session }: { session: SimulationSession }) {
  const { photos, demo, originalModel } = session
  const [previews, setPreviews] = useState<{ files: typeof photos; urls: Partial<Record<PhotoView, string>> }>()

  useEffect(() => {
    const urls: Partial<Record<PhotoView, string>> = {}
    for (const { key } of angles) {
      const file = photos[key]
      if (file) urls[key] = URL.createObjectURL(file)
    }
    setPreviews({ files: photos, urls })
    return () => Object.values(urls).forEach((url) => URL.revokeObjectURL(url))
  }, [photos])

  const underside = demo ? demoAsset + 'studio-underside.webp' : originalModel.simulation?.undersideImage

  return (
    <section className="studio-references" aria-labelledby="studio-references">
      <h3 id="studio-references">Referans Fotoğraflar</h3>
      <div className="studio-photo-grid">
        {angles.map(({ key, label, image }) => {
          if (!image && (demo || !photos[key])) return null
          const src = demo && image ? demoAsset + image : previews?.files === photos ? previews.urls[key] : undefined
          return (
            <figure key={key}>
              <div className="studio-photo">
                {src ? <img src={src} alt={`${demo ? 'Test taraması' : 'Oturum fotoğrafı'} · ${label}`} />
                  : <Image size={18} aria-label="Fotoğraf bekleniyor" />}
                {src && !demo && photos[key] && (
                  <span className="studio-photo-check" role="img" aria-label="Dosya doğrulandı"><Check size={12} strokeWidth={3} /></span>
                )}
              </div>
              <figcaption>{label}</figcaption>
            </figure>
          )
        })}
        <div className="studio-photo studio-photo--underside">
          {underside ? <img src={underside} alt={demo ? 'Test taraması · Alt görünüm' : 'Alt görünüm'} />
            : <span>Alt görünüm bekleniyor</span>}
        </div>
      </div>
    </section>
  )
}
