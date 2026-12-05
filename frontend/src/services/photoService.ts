import type { MediaKind, QualityReport, RequiredView } from '../types/photo'

export const MAX_FILE_SIZE = 50 * 1024 * 1024

const fileFormats = {
  photo: { accept: '.jpg,.jpeg,.png,image/jpeg,image/png', extension: /\.(jpe?g|png)$/i, mime: /^image\/(jpeg|png)$/i },
  video: { accept: '.mp4,video/mp4', extension: /\.mp4$/i, mime: /^video\/mp4$/i },
}

export function acceptedFormats(kind: MediaKind) {
  return fileFormats[kind].accept
}

export async function validateMedia(file: File, kind: MediaKind): Promise<string | null> {
  const { extension, mime } = fileFormats[kind]
  const explicitMime = file.type && file.type !== 'application/octet-stream'
  if (!extension.test(file.name) || (explicitMime && !mime.test(file.type))) {
    return kind === 'photo' ? 'JPG, JPEG veya PNG dosyası seçin.' : 'MP4 dosyası seçin.'
  }

  if (file.size > MAX_FILE_SIZE) return 'Dosya boyutu en fazla 50 MB olabilir.'

  const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer())
  if (kind === 'video') {
    const hasMp4Header = bytes.length === 12 && String.fromCharCode(...bytes.subarray(4, 8)) === 'ftyp'
    return hasMp4Header ? null : 'MP4 dosyası okunamadı.'
  }

  const isPng = /\.png$/i.test(file.name)
  const signature = isPng ? [137, 80, 78, 71, 13, 10, 26, 10] : [255, 216, 255]
  if (!signature.every((byte, index) => bytes[index] === byte)) return 'Fotoğraf dosyası okunamadı.'

  try {
    const image = await createImageBitmap(file)
    image.close()
    return null
  } catch {
    return 'Fotoğraf dosyası okunamadı.'
  }
}

export function demoQualityReport(view: RequiredView): QualityReport {
  return {
    angle: { status: 'success' },
    face: { status: 'success' },
    resolutionAndLight: { status: 'success' },
    blurAndLight: { status: 'failure', message: view === 'front' ? 'Bulanık fotoğraf' : 'Yetersiz ışık' },
  }
}
