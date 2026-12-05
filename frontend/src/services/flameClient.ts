import type { FaceLandmark } from '../types/reconstruction'
import type { FacePhoto } from './facePhoto'

const api = '/api/reconstruction/flame'
export type FlameFit = {
  positions: FaceLandmark[]
  triangles: number[]
  landmarks: FaceLandmark[]
  sourceIndices: number[]
  /** Per image, normalized top-left UV and positive camera depth for each FLAME vertex. */
  views: FaceLandmark[][]
  /** Normalized projection of the 105 official correspondence anchors, in sourceIndices order. */
  anchorUV: [number, number][][]
  metrics: {
    initial: { normalizedRms: number; noseRms: number; perView: number[] }
    cameraOnly: { normalizedRms: number; noseRms: number; perView: number[] }
    optimized: { normalizedRms: number; noseRms: number; perView: number[] }
    shapeL2: number
    expressionL2: number[]
    focal: number[]
  }
}

export async function flameAvailability(signal: AbortSignal) {
  const response = await fetch(api + '/health', { signal, cache: 'no-store' })
  const json = response.headers.get('content-type')?.includes('application/json')
  if (response.status === 503 && json) return 'missing'
  if (response.ok && json && (await response.json()).optimizer === 'pytorch') return 'ready'
  return 'unavailable'
}

function triples(value: unknown, expected: number): value is FaceLandmark[] {
  return Array.isArray(value) && value.length === expected
    && value.every((row) => Array.isArray(row) && row.length === 3 && row.every(Number.isFinite))
}

export async function fitFlameOnBackend(photos: readonly FacePhoto[], signal: AbortSignal) {
  const views = photos.map(({ points, rotation, canvas }) => ({
    width: canvas.width,
    height: canvas.height,
    landmarks: points.map(({ x, y }) => [x, y]),
    rotation: rotation.toArray(),
  }))
  const response = await fetch(api + '/fit', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ views }), signal,
  })
  if (!response.headers.get('content-type')?.includes('application/json')) {
    throw new Error('PyTorch FLAME servisine bağlanılamadı.')
  }
  const fit = await response.json() as FlameFit & { detail?: unknown }
  if (!response.ok) throw new Error(typeof fit.detail === 'string' ? fit.detail : 'FLAME fotoğraf verileri geçersiz.')
  if (!triples(fit.positions, 5023) || !triples(fit.landmarks, 118)
    || !Array.isArray(fit.triangles) || fit.triangles.length !== 9976 * 3
    || fit.triangles.some((index) => !Number.isInteger(index) || index < 0 || index >= 5023)
    || !Array.isArray(fit.sourceIndices) || fit.sourceIndices.length !== fit.landmarks.length
    || fit.sourceIndices.some((index) => !Number.isInteger(index) || index < 0 || index >= 468)
    || !Array.isArray(fit.views) || fit.views.length !== photos.length || fit.views.some((view) => !triples(view, 5023))
    || fit.views.some((view) => view.some(([, , depth]) => depth <= 0))
    || !Array.isArray(fit.anchorUV) || fit.anchorUV.length !== photos.length
    || fit.anchorUV.some((view) => !Array.isArray(view) || view.length !== 105
      || view.some((point) => !Array.isArray(point) || point.length !== 2 || !point.every(Number.isFinite)))
    || !fit.metrics || !Array.isArray(fit.metrics.focal) || fit.metrics.focal.length !== photos.length
    || fit.metrics.focal.some((value) => !Number.isFinite(value) || value <= 0)) {
    throw new Error('FLAME servisi eksik geometri veya kamera verisi döndürdü.')
  }
  return fit
}
