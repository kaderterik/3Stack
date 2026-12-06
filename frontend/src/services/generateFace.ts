import { Mesh, MeshStandardMaterial, Scene } from 'three'
import type { HeadModel, ReconstructionJob, ReconstructionRequest, ServerReconstructionJob } from '../types/reconstruction'
import { serializeModel } from '../utils/glbExporter'
import { relativeNoseConfig } from '../utils/relativeNoseConfig'
import { angleLabels, profileViews, requiredViews, requireFacePhoto, type FacePhoto } from './facePhoto'
import { makeFlameGeometry } from './flameGeometry'
import { FlameFitInputError, fitFlameOnBackend, hasEditingGeometry, type FlameFit } from './flameClient'

export async function generateFace(
  { id, input }: ReconstructionRequest,
  signal: AbortSignal,
  onProgress?: (job: ReconstructionJob) => void,
): Promise<ServerReconstructionJob> {
  const start = performance.now()
  const elapsed = () => (performance.now() - start) / 1000
  const job = {
    jobId: id,
    method: 'local',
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

  const profileWarnings: string[] = []
  const profiles: FacePhoto[] = []
  for (const [index, view] of profileViews.entries()) {
    const file = input.optional[view]
    if (!file) continue
    try {
      const profile = await requireFacePhoto(file, view, signal)
      if (Math.sign(profile.yaw) !== Math.sign(photos[index + 1].yaw)) {
        throw new Error(`${index === 0 ? 'Sağ' : 'Sol'} Profil (90°): Fotoğraf aynı taraftaki 45° çekimle uyuşmuyor.`)
      }
      profiles.push(profile)
    } catch (error) {
      signal.throwIfAborted()
      profileWarnings.push(error instanceof Error ? error.message : 'Profil fotoğrafı okunamadı.')
    }
  }

  await update(68, { activeStage: 'face', faceStatus: 'processing' })
  const { fit, acceptedProfiles } = await fitWithProfiles(photos, profiles, signal)
  const accepted = [...photos, ...acceptedProfiles]
  const usedProfiles = profileViews.filter(view => acceptedProfiles.some(photo => photo.view === view))
  for (const view of profileViews) {
    if (!profiles.some(photo => photo.view === view) || usedProfiles.includes(view)) continue
    profileWarnings.push(`${angleLabels[view]} ortak modele güvenilir biçimde hizalanamadı ve modelde kullanılmadı.`)
  }
  await update(80, { activeStage: 'texture', faceStatus: 'completed', matchedLandmarks: fit.landmarks.length })
  const model = await exportFlameHead(fit, accepted, id, signal)
  signal.addEventListener('abort', () => URL.revokeObjectURL(model.url), { once: true })
  return {
    ...job,
    status: 'completed',
    progress: 100,
    elapsedSeconds: elapsed(),
    matchedLandmarks: fit.landmarks.length,
    faceStatus: 'completed',
    model,
    usedProfiles,
    profileWarnings,
    flameDraft: hasEditingGeometry(fit) ? { fit, photos: accepted } : undefined,
  }
}

async function fitWithProfiles(core: readonly FacePhoto[], profiles: readonly FacePhoto[], signal: AbortSignal) {
  const candidates = profiles.length === 2 ? [profiles, [profiles[0]], [profiles[1]]] : profiles.length ? [profiles] : []
  for (const acceptedProfiles of candidates) {
    signal.throwIfAborted()
    try {
      const fit = await fitFlameOnBackend([...core, ...acceptedProfiles], signal)
      return { fit, acceptedProfiles }
    } catch (error) {
      if (!(error instanceof FlameFitInputError) || !error.canRetryWithFewerProfiles) throw error
    }
  }
  return { fit: await fitFlameOnBackend(core, signal), acceptedProfiles: [] }
}

export async function exportFlameHead(fit: FlameFit, photos: readonly FacePhoto[], id: string, signal: AbortSignal, personalCorrection = false): Promise<HeadModel> {
  const { bakeFlameTexture } = await import('./flameTexture')
  const { positions, landmarks, triangles } = fit
  const base = makeFlameGeometry(new Float32Array(positions.flat()), new Uint32Array(triangles))
  let surface: Awaited<ReturnType<typeof bakeFlameTexture>> | undefined
  let material: MeshStandardMaterial | undefined
  let disposeHair: (() => void) | undefined
  try {
    surface = await bakeFlameTexture(base.geometry, base.mouthRange, fit, photos, signal)
    const { geometry, texture, textureCoverage } = surface
    material = new MeshStandardMaterial({ map: texture, roughness: 0.80 })
    const mesh = new Mesh(geometry, material)
    mesh.name = 'Head'
    mesh.userData = {
      source: 'FLAME 2023 Open, Max Planck Institute for Intelligent Systems',
      license: 'https://flame.is.tue.mpg.de/modellicense.html',
      adaptation: 'Shared head shape fitted by PyTorch with per-image expression and perspective cameras, textured by 3Stack',
      personalNoseCorrection: personalCorrection,
      reconstruction: fit.metrics,
      sourceViews: photos.map(photo => photo.view),
      textureCoverage,
    }
    const scene = new Scene()
    scene.add(mesh)
    let hairStatus: HeadModel['hairStatus']
    if (import.meta.env.VITE_EXPERIMENTAL_HAIR_PRESETS === 'true') {
      try {
        const { addPresetHair } = await import('./hair/presets')
        const hair = await addPresetHair(scene, fit, base.geometry, photos, signal)
        hairStatus = hair.status
        disposeHair = hair.dispose
      } catch {
        signal.throwIfAborted()
        hairStatus = 'estimation-failed'
      }
      mesh.userData.hairStatus = hairStatus
    }
    const blob = await serializeModel(scene)
    signal.throwIfAborted()
    const url = URL.createObjectURL(blob)
    return {
      url,
      landmarks,
      coverage: 'estimated-head',
      hairStatus,
      engine: 'flame',
      resolution: 'FLAME 2023 Open · 3072 px UV',
      simulation: { modelId: id, coordinates: { up: '+Y', forward: '+Z' }, deformation: relativeNoseConfig(landmarks, fit.sourceIndices) },
    }
  } finally {
    disposeHair?.()
    material?.dispose()
    surface?.texture.dispose()
    surface?.geometry.dispose()
    base.geometry.dispose()
  }
}
