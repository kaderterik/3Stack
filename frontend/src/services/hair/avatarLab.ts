import { Box3, Color, HemisphereLight, DirectionalLight, Mesh, MeshStandardMaterial, OrthographicCamera, Scene, Vector3, WebGLRenderer } from 'three'
import { requiredViews, requireFacePhoto } from '../facePhoto'
import { fitFlameOnBackend } from '../flameClient'
import { makeFlameGeometry } from '../flameGeometry'
import { bakeFlameTexture } from '../flameTexture'
import { serializeModel } from '../../utils/glbExporter'
import { reconstructAvatarHair, setAvatarHairVisible } from './index'

export const avatarViews = {
  front: [0, 0.03, 1],
  right: [1, 0.03, 0],
  left: [-1, 0.03, 0],
  back: [0, 0.03, -1],
} as const

export async function buildHairAvatar(files: File[], signal: AbortSignal) {
  if (files.length !== requiredViews.length) throw new Error('Ön, sağ ve sol çapraz fotoğrafların üçünü de seçin.')
  const photos = await Promise.all(requiredViews.map((view, i) => requireFacePhoto(files[i], view, signal)))
  if (Math.sign(photos[1].yaw) === Math.sign(photos[2].yaw)) throw new Error('İki çapraz fotoğraf karşılıklı açılardan çekilmeli.')
  const fit = await fitFlameOnBackend(photos, signal)
  const { geometry, mouthRange } = makeFlameGeometry(new Float32Array(fit.positions.flat()), new Uint32Array(fit.triangles))
  try {
    const result = await reconstructAvatarHair(fit, geometry, photos, signal)
    if (!result) throw new Error('En az iki fotoğrafta yeterli görünür saç bulunamadı.')
    try {
      const surface = await bakeFlameTexture(geometry, mouthRange, fit, photos, signal)
      const skin = new Mesh(surface.geometry, new MeshStandardMaterial({ map: surface.texture, roughness: 0.80 }))
      skin.name = 'Head'
      const scene = new Scene()
      scene.add(skin, result.hair)
      const dispose = () => {
        skin.geometry.dispose()
        skin.material.dispose()
        skin.material.map?.dispose()
        result.hair.geometry.dispose()
        result.hair.material.normalMap?.dispose()
        result.hair.material.dispose()
      }
      return { scene, skin, ...result, photos, dispose }
    } catch (error) {
      result.hair.geometry.dispose()
      result.hair.material.normalMap?.dispose()
      result.hair.material.dispose()
      throw error
    }
  } finally {
    geometry.dispose()
  }
}

export function createAvatarPreview(scene: Scene, canvas: HTMLCanvasElement) {
  const renderer = new WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true })
  renderer.setSize(560, 600, false)
  const box = new Box3().setFromObject(scene)
  const center = box.getCenter(new Vector3())
  const size = box.getSize(new Vector3())
  const half = Math.max(size.y * 0.59, Math.max(size.x, size.z) * 0.64)
  const width = half * 560 / 600
  const camera = new OrthographicCamera(-width, width, half, -half, 0.001, 3)
  scene.background = new Color('#192131')
  const fill = new HemisphereLight('#f1f4ff', '#ab8274', 2.5)
  const key = new DirectionalLight('#fff5e6', 1.75), rim = new DirectionalLight('#e0e6ff', 1.25)
  key.position.set(0.35, 0.43, 0.55)
  rim.position.set(-0.42, 0.35, -0.6)
  scene.add(fill, key, rim)
  return {
    render(view: keyof typeof avatarViews, visible: boolean) {
      setAvatarHairVisible(scene, visible)
      const [x, y, z] = avatarViews[view]
      camera.position.set(x, y, z).normalize().add(center)
      camera.lookAt(center)
      renderer.render(scene, camera)
    },
    dispose() {
      renderer.dispose()
      renderer.forceContextLoss()
      scene.remove(fill, key, rim)
      scene.background = null
    },
  }
}

export async function exportHairAvatar(scene: Scene) {
  // Export the model only even if the preview has temporary lights attached.
  const output = new Scene()
  for (const child of scene.children) if (child instanceof Mesh) output.add(child.clone())
  return serializeModel(output)
}
