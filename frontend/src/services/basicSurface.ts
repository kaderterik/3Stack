import { fitFaceMesh } from './faceMesh'
import type { FacePhoto } from './facePhoto'
import { colorHead } from './headMaterials'

/** Builds the MakeHuman-based reference geometry for offline comparisons. */
export async function buildBasicSurface(photos: readonly FacePhoto[], signal: AbortSignal) {
  const { completeHeadSurface } = await import('./headCompletion')
  signal.throwIfAborted()
  const { geometry, landmarks } = fitFaceMesh(photos)
  try {
    completeHeadSurface(geometry)
    const indices = landmarks.map((_, index) => index)
    colorHead(geometry, landmarks, indices, photos[0], false)
    return { geometry, landmarks }
  } catch (error) {
    geometry.dispose()
    throw error
  }
}
