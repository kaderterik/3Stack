import { CanvasTexture, Color, Float32BufferAttribute, Mesh, MeshStandardMaterial, RepeatWrapping, SRGBColorSpace, Vector2, type BufferGeometry } from 'three'
import type { FacePhoto } from '../facePhoto'
import type { FlameFit } from '../flameClient'
import { observeHair } from './observations'
import { fitHairVolume } from './volume'
import { checkHairGeometry, compareHairSilhouettes } from './validation'

export const hairMeshName = 'AvatarHair'

function hairMaterial(geometry: BufferGeometry, observations: Awaited<ReturnType<typeof observeHair>>, part: number | null) {
  const colors = observations.observations.flatMap(view => view.description.color ? [view.description.color] : [])
  if (!colors.length) throw new Error('Saç için güvenilir renk örneği bulunamadı.')
  const median = Array.from({ length: 3 }, (_, i) => colors.map(rgb => rgb[i]).sort((a, b) => a - b)[Math.floor(colors.length / 2)])
  const base = new Color().setRGB(median[0] / 255, median[1] / 255, median[2] / 255, SRGBColorSpace)
  const { center, radii } = observations.scalp
  const position = geometry.getAttribute('position')
  const uv = new Float32Array(position.count * 2)
  const color = new Float32Array(position.count * 3)
  const tint = new Color()
  for (let i = 0; i < position.count; i++) {
    const x = (position.getX(i) - center.x) / radii.x
    const y = (position.getY(i) - center.y) / radii.y
    const z = (position.getZ(i) - center.z) / radii.z
    // A continuous two-sided warp avoids a longitude seam in the tangent-space normal map.
    const strand = 0.64 * x + 0.29 * z + (part ?? 0) * Math.cos(y * 1.8) + 0.07 * Math.sin(y * 3.4 + z * 1.3)
    uv.set([strand * 1.6, y * 0.48], i * 2)
    const variation = 1 + 0.075 * Math.sin(31 * strand + y * 3) + 0.035 * Math.sin(63 * strand - y * 5) + 0.04 * Math.sin(y * 3.5)
    tint.copy(base).multiplyScalar(variation).toArray(color, i * 3)
  }
  geometry.setAttribute('uv', new Float32BufferAttribute(uv, 2))
  geometry.setAttribute('color', new Float32BufferAttribute(color, 3))
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 128
  const context = canvas.getContext('2d')!
  const image = context.createImageData(128, 128)
  const surface = (x: number, y: number) => {
    const phase = 2 * Math.PI * (x + 1.25 * Math.sin(2 * Math.PI * y / 128)) / 128
    return 0.58 * Math.sin(24 * phase) + 0.28 * Math.sin(43 * phase) + 0.14 * Math.sin(59 * phase)
  }
  for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) {
    const u = surface(x + 1, y) - surface(x - 1, y), v = surface(x, y + 1) - surface(x, y - 1)
    const t = Math.hypot(u, v, 2), p = (y * 128 + x) * 4
    image.data.set([255 * (0.5 - 0.5 * u / t), 255 * (0.5 + 0.5 * v / t), 255 * (0.5 + 1 / t), 255], p)
  }
  context.putImageData(image, 0, 0)
  const normalMap = new CanvasTexture(canvas)
  normalMap.wrapS = normalMap.wrapT = RepeatWrapping
  const material = new MeshStandardMaterial({ vertexColors: true, roughness: 0.81, metalness: 0, normalMap, normalScale: new Vector2(0.24, 0.24) })
  return { material, median }
}

/** Builds a separate, mask-guided mesh. The supplied FLAME geometry is read-only. */
export async function reconstructAvatarHair(fit: FlameFit, head: BufferGeometry, photos: readonly FacePhoto[], signal: AbortSignal) {
  const start = performance.now()
  const observations = await observeHair(photos, fit, signal)
  if (observations.observations.length < 2) return null
  const analysisMs = performance.now() - start
  const volume = await fitHairVolume(observations.scalp, observations.observations, fit, head, signal)
  try {
    const geometryMs = performance.now() - start - analysisMs
    const checks = checkHairGeometry(volume.geometry, head)
    const silhouettes = compareHairSilhouettes(volume.geometry, observations.observations)
    const descriptions = observations.observations.map(view => view.description)
    const partProxy = observations.observations.find(view => view.index === 0)?.description.hairlinePartProxy ?? null
    const { material, median } = hairMaterial(volume.geometry, observations, partProxy)
    const hair = new Mesh(volume.geometry, material)
    hair.name = hairMeshName
    const score = silhouettes.reduce((sum, view) => sum + view.iou, 0) / silhouettes.length
    const metrics = {
      analysisMs, geometryMs, totalMs: performance.now() - start,
      estimatedGeometryBytes: volume.scalarBytes +
        Object.values(hair.geometry.attributes).reduce((sum, a) => sum + a.array.byteLength, 0) + hair.geometry.getIndex()!.array.byteLength,
      voxelVolumeInModelUnitsCubed: volume.voxelVolume, gridCells: volume.gridCells,
      cameraRmsPx: observations.observations.map(view => view.camera.rmsPx),
      hairColorSrgb: median, observedLengthInFaceHeights: volume.observedReach, style: volume.style,
      partProxy: partProxy === null ? 'undetermined' : Math.abs(partProxy) < 0.09 ? 'center-like' : partProxy < 0 ? 'image-left' : 'image-right',
      observed: descriptions, checks, meanSilhouetteIou: score,
      perViewSilhouette: silhouettes.map(({ iou, precision, recall }) => ({ iou, precision, recall })),
      // A review threshold, with visible silhouette agreement and geometry checked separately.
      passedReviewGate: checks.intersectionPairs === 0 && checks.boundaryEdges === 0 && checks.nonManifoldEdges === 0
        && score >= 0.66 && silhouettes.every(view => view.iou >= 0.53),
    }
    hair.userData = {
      role: 'avatar-hair', reconstruction: 'silhouette-constrained parametric estimate',
      observedViews: observations.observations.map(({ index }) => ['front', 'rightOblique', 'leftOblique'][index]),
      unseenGeometry: 'inferred', metrics,
    }
    return { hair, metrics, silhouettes }
  } catch (error) {
    volume.geometry.dispose()
    throw error
  }
}

export function disposeAvatarHair(hair: Mesh<BufferGeometry, MeshStandardMaterial>) {
  hair.geometry.dispose()
  hair.material.normalMap?.dispose()
  hair.material.dispose()
}

export function setAvatarHairVisible(root: import('three').Object3D, visible: boolean) {
  root.traverse(node => {
    if (node instanceof Mesh && node.userData.role === 'avatar-hair') node.visible = visible
  })
}
