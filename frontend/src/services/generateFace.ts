import { Mesh, MeshStandardMaterial, Scene, type CanvasTexture } from 'three'
import type { ReconstructionJob, ReconstructionRequest, ServerReconstructionJob } from '../types/reconstruction'
import { serializeModel } from '../utils/glbExporter'
import { fitFaceMesh } from './faceMesh'
import { requiredViews, requireFacePhoto, type FacePhoto } from './facePhoto'
import { colorHead } from './headMaterials'
import { makeFlameGeometry } from './flameGeometry'
import { fitFlameOnBackend, type FlameFit } from './flameClient'

async function buildBasicSurface(photos: readonly FacePhoto[], signal: AbortSignal) {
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

async function buildFlameHead(fit: FlameFit, photos: readonly FacePhoto[], signal: AbortSignal) {
  const { bakeFlameTexture } = await import('./flameTexture')
  const { positions, landmarks, sourceIndices, triangles } = fit
  const { geometry, mouthRange } = makeFlameGeometry(new Float32Array(positions.flat()), new Uint32Array(triangles))
  try {
    colorHead(geometry, landmarks, sourceIndices, photos[0], true, mouthRange)
    return { ...await bakeFlameTexture(geometry, fit, photos, signal), landmarks }
  } finally {
    geometry.dispose()
  }
}

export async function generateFace(
  { id, input, engine = 'basic' }: ReconstructionRequest,
  signal: AbortSignal,
  onProgress?: (job: ReconstructionJob) => void,
): Promise<ServerReconstructionJob> {
  const start = performance.now()
  const elapsed = () => (performance.now() - start) / 1000
  const job = {
    jobId: id,
    method: 'local',
    engine,
    serviceStatus: 'active',
    device: { name: 'Bu tarayıcı', cpu: 'Yerel işlemci' },
  } as const

  async function update(progress: number, fields: Partial<ReconstructionJob>) {
    signal.throwIfAborted()
    onProgress?.({ ...job, status: 'processing', progress, elapsedSeconds: elapsed(), ...fields })
    await new Promise<void>((resolve) => setTimeout(resolve, 0))
    signal.throwIfAborted()
  }

  const photos: FacePhoto[] = []
  try {
    await update(5, { activeStage: 'face', faceStatus: 'processing' })
    for (const view of requiredViews) {
      photos.push(await requireFacePhoto(input.photos[view], view, signal))
      await update(5 + photos.length * 20, { activeStage: 'face', faceStatus: 'processing' })
    }
    if (Math.sign(photos[1].yaw) === Math.sign(photos[2].yaw)) {
      throw new Error('Çapraz fotoğraflar yüzün karşılıklı iki tarafından çekilmeli.')
    }
  } catch (error) {
    signal.throwIfAborted()
    return {
      ...job,
      status: 'failed',
      faceStatus: 'failed',
      elapsedSeconds: elapsed(),
      error: error instanceof Error ? error.message : 'Fotoğraflar analiz edilemedi.',
    }
  }

  await update(68, { activeStage: 'face', faceStatus: 'processing' })
  const fit = engine === 'flame' ? await fitFlameOnBackend(photos, signal) : undefined
  if (fit) await update(80, { activeStage: 'texture', faceStatus: 'completed', matchedLandmarks: fit.landmarks.length })
  const result = fit
    ? await buildFlameHead(fit, photos, signal)
    : await buildBasicSurface(photos, signal)
  const { geometry, landmarks } = result
  const texture = 'texture' in result ? result.texture as CanvasTexture : undefined
  const material = new MeshStandardMaterial({ map: texture, vertexColors: !texture, roughness: 0.80 })
  try {
    await update(90, { faceStatus: 'completed', matchedLandmarks: landmarks.length })
    const mesh = new Mesh(geometry, material)
    mesh.name = 'Head'
    if (engine === 'flame') {
      mesh.userData = {
        source: 'FLAME 2023 Open, Max Planck Institute for Intelligent Systems',
        license: 'https://flame.is.tue.mpg.de/modellicense.html',
        adaptation: 'Shared head shape fitted by PyTorch with per-image expression and perspective cameras, textured by 3Stack',
        reconstruction: fit?.metrics,
      }
    } else {
      mesh.userData = {
        source: 'Head, ears, neck and shoulders adapted from the MakeHuman v1.3.0 base mesh',
        license: 'CC0-1.0',
      }
    }
    const scene = new Scene()
    scene.add(mesh)
    const blob = await serializeModel(scene)
    signal.throwIfAborted()
    const url = URL.createObjectURL(blob)
    signal.addEventListener('abort', () => URL.revokeObjectURL(url), { once: true })
    return {
      ...job,
      status: 'completed',
      progress: 100,
      elapsedSeconds: elapsed(),
      matchedLandmarks: landmarks.length,
      faceStatus: 'completed',
      model: {
        url,
        landmarks,
        coverage: 'estimated-head',
        engine,
        resolution: engine === 'flame' ? 'FLAME 2023 Open · 3072 px UV' : 'Temel 360° · 3D geometri',
        simulation: { modelId: id, coordinates: { up: '+Y', forward: '+Z' } },
      },
    }
  } finally {
    material.dispose()
    texture?.dispose()
    geometry.dispose()
  }
}
