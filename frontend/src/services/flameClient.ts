import type { FaceLandmark } from '../types/reconstruction'
import type { FacePhoto } from './facePhoto'

const api = '/api/reconstruction/flame'
type FitQuality = {
  rms: number
  perView: number[]
  faceRms: number
  facePerView: number[]
  noseRms: number
  nosePerView: number[]
  noseRegions: { bridge: number; dorsum: number; tip: number; alae: number }
  noseSourceIndices: number[]
  noseVisibility: boolean[][]
  limits: { overall: number; nose: number; view: number; view_nose: number }
  noseWeight: number
}

export type FlameFit = {
  positions: FaceLandmark[]
  triangles: number[]
  landmarks: FaceLandmark[]
  sourceIndices: number[]
  /** Per image, normalized top-left UV and positive camera depth for each FLAME vertex. */
  views: FaceLandmark[][]
  /** Normalized projection of the 105 official correspondence anchors, in sourceIndices order. */
  anchorUV: [number, number][][]
  editing?: {
    rotations: [FaceLandmark, FaceLandmark, FaceLandmark][]
    /** Per image: camera-space X/Y shift and positive camera distance. */
    cameraOffsets?: FaceLandmark[]
    anchorVertices: FaceLandmark[]
    anchorWeights: FaceLandmark[]
    requiresReview?: boolean
  }
  metrics: {
    initial: { normalizedRms: number; noseRms: number; perView: number[] }
    cameraOnly: { normalizedRms: number; noseRms: number; perView: number[] }
    optimized: { normalizedRms: number; noseRms: number; perView: number[] }
    quality: FitQuality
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

function responseError(detail: unknown) {
  if (typeof detail === 'string') return detail
  if (detail && typeof detail === 'object' && 'message' in detail && typeof detail.message === 'string') {
    return detail.message
  }
  return 'FLAME fotoğraf verileri geçersiz. Ön ve iki çapraz fotoğrafı yeniden yükleyin.'
}

export class FlameFitInputError extends Error {
  constructor(message: string, readonly detail: unknown) {
    super(message)
  }

  get canRetryWithFewerProfiles() {
    const detail = this.detail
    return !detail || typeof detail !== 'object' || !('code' in detail) || detail.code !== 'photo_angles'
  }
}

function qualityAccepted(quality: FitQuality | undefined, views: number) {
  if (!quality?.limits) return false
  const belowLimit = (value: number, limit: number) =>
    Number.isFinite(value) && value >= 0 && Number.isFinite(limit) && limit > 0 && limit < 1 && value <= limit
  const acceptedViews = (values: number[], limit: number) => Array.isArray(values)
    && values.length === views && values.every((value) => belowLimit(value, limit))
  const { limits } = quality
  return belowLimit(quality.rms, limits.overall) && belowLimit(quality.noseRms, limits.nose)
    && acceptedViews(quality.perView, limits.view) && acceptedViews(quality.nosePerView, limits.view_nose)
}

export async function fitFlameOnBackend(photos: readonly FacePhoto[], signal: AbortSignal) {
  const views = photos.map(({ points, rotation, canvas }) => ({
    width: canvas.width,
    height: canvas.height,
    landmarks: points.map(({ x, y }) => [x, y]),
    rotation: rotation.toArray(),
  }))
  const response = await fetch(api + '/fit', {
    method: 'POST', headers: { 'Content-Type': 'application/json', 'X-FLAME-Nose-Review': '1' },
    body: JSON.stringify({ views }), signal,
  })
  if (!response.headers.get('content-type')?.includes('application/json')) {
    throw new Error('PyTorch FLAME servisine bağlanılamadı.')
  }
  const fit = await response.json() as FlameFit & { detail?: unknown }
  if (response.status === 422) throw new FlameFitInputError(responseError(fit.detail), fit.detail)
  if (!response.ok) throw new Error(responseError(fit.detail))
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
  const quality = fit.metrics.quality
  const reviewable = hasEditingGeometry(fit) && fit.editing.requiresReview === true
    && quality?.limits && Number.isFinite(quality.faceRms) && quality.faceRms <= quality.limits.overall
    && quality.facePerView?.length === 3
    && quality.facePerView.every((value) => Number.isFinite(value) && value <= quality.limits.view)
  if (!qualityAccepted(quality, 3) && !reviewable) {
    throw new Error('FLAME burun ve görünüm kalite kontrolü doğrulanamadı. Yerel FLAME servisini kontrol edin.')
  }
  return fit
}

export function hasEditingGeometry(fit: FlameFit): fit is FlameFit & { editing: NonNullable<FlameFit['editing']> } {
  const editing = fit.editing
  return Boolean(editing && Array.isArray(editing.rotations) && editing.rotations.length === fit.views.length
    && editing.rotations.every((rotation) => triples(rotation, 3))
    && (!editing.cameraOffsets || (triples(editing.cameraOffsets, fit.views.length)
      && editing.cameraOffsets.every(([, , distance]) => distance > 0)))
    && triples(editing.anchorVertices, fit.landmarks.length)
    && editing.anchorVertices.every((row) => row.every((index) => Number.isInteger(index) && index >= 0 && index < fit.positions.length))
    && triples(editing.anchorWeights, fit.landmarks.length)
    && editing.anchorWeights.every((row) => row.every((weight) => weight >= -1e-6) && Math.abs(row[0] + row[1] + row[2] - 1) < .001))
}
