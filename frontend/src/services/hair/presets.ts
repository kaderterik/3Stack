import {
  BufferGeometry, CanvasTexture, Color, DoubleSide, Float32BufferAttribute, Mesh, MeshBasicMaterial,
  MeshStandardMaterial, Raycaster, Vector3, type Scene, type Texture,
} from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import short from '../../assets/hair/short.glb?url'
import medium from '../../assets/hair/medium.glb?url'
import straight from '../../assets/hair/long-straight.glb?url'
import wavy from '../../assets/hair/long-wavy.glb?url'
import tied from '../../assets/hair/tied.glb?url'
import type { HeadModel } from '../../types/reconstruction'
import type { FacePhoto } from '../facePhoto'
import type { FlameFit } from '../flameClient'
import { observeHair, type HairObservation } from './observations'

const catalog = { short, medium, 'long-straight': straight, 'long-wavy': wavy, tied }
const clamp = (v: number, low: number, high: number) => Math.max(low, Math.min(high, v))
const middle = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)]

type Scalp = Awaited<ReturnType<typeof observeHair>>['scalp']

// Opaque roots follow the actual FLAME surface. The cards retain their own cutout alpha.
function scalpLiner(head: BufferGeometry, scalp: Scalp, hairline: number, part: number, observations: HairObservation[]) {
  const skin = new MeshBasicMaterial({ side: DoubleSide })
  const sample = new Mesh(head, skin)
  const ray = new Raycaster()
  const direction = new Vector3()
  const positions: number[] = [], uv: number[] = [], colors: number[] = [], indices: number[] = []
  const { center, radii, crown } = scalp
  const slices = 64, rings = 20
  const projection = new Float64Array(3)
  function hit(around: number, theta: number) {
    direction.set(Math.sin(around) * Math.sin(theta) * radii.x,
      Math.cos(theta) * radii.y, Math.cos(around) * Math.sin(theta) * radii.z).normalize()
    ray.set(center, direction)
    const result = ray.intersectObject(sample, false)[0]
    if (!result) throw new Error('FLAME saç derisi hizalanamadı.')
    return result.point
  }

  function point(around: number, theta: number) {
    const vertex = hit(around, theta).addScaledVector(direction, .0035)
    positions.push(vertex.x, vertex.y, vertex.z)
    const spread = Math.sin(theta)
    const flow = .50 + .26 * Math.sin(around) * spread + .16 * Math.cos(around + part) * spread
    uv.push(flow, .006 + .007 * spread)
    const shade = .78 + .027 * Math.cos(around + part) * spread
    colors.push(shade, shade, shade)
  }

  function observedEdge(around: number) {
    const front = clamp((Math.cos(around) + .1) / .92, 0, 1)
    const height = (1 - front) * (crown - .145) + front * (hairline + .005)
    const prior = Math.acos(clamp((height - center.y) / radii.y, -.90, .92))
    let boundary = prior
    const limit = prior + .22 + .17 * (1 - front)
    for (let theta = Math.max(.44, prior - .19); theta <= limit; theta += .055) {
      const p = hit(around, theta)
      if (front > .72 && p.y < hairline - .008) break
      let hair = 0, skin = 0
      for (const view of observations) {
        view.camera.project(p.x, p.y, p.z, projection)
        const [u, v, d] = projection
        if (!(u > 0 && u < 1 && v > 0 && v < 1 && d > 0)) continue
        const pixel = Math.floor(v * view.height) * view.width + Math.floor(u * view.width)
        if (!(Math.abs(d - view.headDepth[pixel]) < .010)) continue
        const confidence = view.signed[pixel]
        if (confidence >= 3) hair++
        if (confidence <= -4) skin++
      }
      if (hair > 0 && hair >= skin) boundary = theta
      else if (skin > 0 && theta >= prior - .10) break
    }
    return boundary
  }
  try {
    const edges = Array.from({ length: slices }, (_, i) => observedEdge(2 * Math.PI * i / slices))
    point(0, 0)
    for (let ring = 1; ring <= rings; ring++) for (let i = 0; i < slices; i++) {
      const around = 2 * Math.PI * i / slices
      const edge = (edges[(i + slices - 1) % slices] + 2 * edges[i] + edges[(i + 1) % slices]) / 4
      point(around, ring / rings * edge)
    }
  } finally {
    skin.dispose()
  }
  for (let i = 0; i < slices; i++) {
    const next = (i + 1) % slices
    indices.push(0, 1 + i, 1 + next)
    for (let ring = 1; ring < rings; ring++) {
      const a = 1 + (ring - 1) * slices, b = a + slices
      indices.push(a + i, b + i, b + next, a + i, b + next, a + next)
    }
  }
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3))
  geometry.setAttribute('uv', new Float32BufferAttribute(uv, 2))
  geometry.setAttribute('color', new Float32BufferAttribute(colors, 3))
  geometry.setIndex(indices)
  return geometry
}

function addRootDetail(map: Texture) {
  const image = map.image
  if (!(image instanceof ImageBitmap || image instanceof HTMLImageElement || image instanceof HTMLCanvasElement)) return map
  const canvas = document.createElement('canvas')
  canvas.width = image.width
  canvas.height = image.height
  const context = canvas.getContext('2d')
  if (!context) return map
  context.drawImage(image, 0, 0)
  // The converted assets reserve the top two percent of the texture for
  // opaque roots. Add tonal variation without opening gaps in that layer.
  const band = context.createImageData(canvas.width, Math.floor(canvas.height * .018))
  for (let y = 0; y < band.height; y++) for (let x = 0; x < band.width; x++) {
    const strand = x + 1.25 * Math.sin(y * .52 + x * .021)
    const value = 163 + 14 * Math.sin(strand * 1.19) + 7 * Math.sin(strand * 2.31) + 5 * Math.cos(strand * .29)
    band.data.set([value, value, value, 255], (y * band.width + x) * 4)
  }
  context.putImageData(band, 0, 0)
  const detailed = new CanvasTexture(canvas)
  detailed.colorSpace = map.colorSpace
  detailed.flipY = map.flipY
  detailed.wrapS = map.wrapS
  detailed.wrapT = map.wrapT
  detailed.minFilter = map.minFilter
  detailed.magFilter = map.magFilter
  return detailed
}

export async function addPresetHair(scene: Scene, fit: FlameFit, head: BufferGeometry, photos: readonly FacePhoto[], signal: AbortSignal):
Promise<{ status: NonNullable<HeadModel['hairStatus']>; dispose?: () => void }> {
  const { scalp, observations } = await observeHair(photos, fit, signal)
  if (observations.length < 2) return { status: 'no-reliable-visible-hair' }
  const colors = observations.flatMap(v => v.description.color ? [v.description.color] : [])
  if (!colors.length) return { status: 'no-reliable-visible-hair' }
  const front = observations.find(v => v.index === 0) ?? observations[0]
  const desc = front.description
  const length = Math.max(desc.visibleLength, ...observations.map(v => Math.min(v.description.visibleLength, desc.visibleLength + .20)))
  const gathered = length < .25 && [1, 2].every(i => observations.some(v => v.index === i && v.description.napeOutsideHead >= .045))
  const wave = observations.filter(v => (v.description.outlineBend ?? 0) >= .030).length >= 2
  const style = gathered ? 'tied' : length < -.25 ? 'short' : length < .61 ? 'medium' : wave ? 'long-wavy' : 'long-straight'
  const response = await fetch(catalog[style], { signal })
  if (!response.ok) return { status: 'estimation-failed' }
  const gltf = await new GLTFLoader().parseAsync(await response.arrayBuffer(), '')
  const asset = gltf.scene.children[0] as Mesh<BufferGeometry, MeshStandardMaterial>
  const source = asset.geometry
  const material = asset.material
  let liner: BufferGeometry | undefined
  try {
    signal.throwIfAborted()
    source.computeBoundingBox()
    const box = source.boundingBox!
    const position = source.getAttribute('position')
    const crownBand = Array.from({ length: position.count }, (_, i) => i).filter(i => position.getY(i) > box.max.y - .91)
    const back = Math.min(...crownBand.map(i => position.getZ(i)))
    const frontEdge = Math.max(...crownBand.map(i => position.getZ(i)))
    const anchor = (id: number) => fit.landmarks[fit.sourceIndices.indexOf(id)]
    const forehead = anchor(168)[1] + .023, eyebrow = (anchor(70)[1] + anchor(300)[1]) / 2
    const chin = anchor(152)[1]
    const photo = photos[front.index]
    const track = desc.visibleHairline.slice(5, 16).flatMap(p => p ? [p[1]] : [])
    const line = clamp(track.length >= 4
      ? forehead + (photo.points[10].y - middle(track)) * photo.canvas.height / photo.faceHeight * (forehead - chin)
      : scalp.crown - .062, eyebrow + .022, scalp.crown - .034)
    const volume = clamp(.96 + Math.sqrt(desc.maskCoverage) * .28, .98, 1.10)
    const hem = style === 'short' ? eyebrow - .016 : gathered ? chin - .036 : chin - clamp(length * .14, 0, .17)
    const peak = scalp.crown + .012 * volume
    const rootHeight = box.max.y - 1.12
    const rootWorld = Math.max(eyebrow + .012, peak - .100)
    const rgb = [0, 1, 2].map(i => middle(colors.map(value => value[i])))
    material.color.copy(new Color().setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, 'srgb')).multiplyScalar(1.34)
    const white = new Float32Array(position.count * 3).fill(1)
    source.setAttribute('color', new Float32BufferAttribute(white, 3))
    const part = desc.hairlinePartProxy ?? 0
    const medianLine = track.length ? middle(track) : photo.points[10].y
    const fringeSpan = scalp.radii.x * .73
    const lengthBias = (desc.sideFractions[1] - desc.sideFractions[0]) * .11
    const long = style === 'long-straight' || style === 'long-wavy'
    const mirror = style === 'medium' && part < -.09 ? -1 : 1
    const projected = new Float64Array(3)
    const lifted = new Float64Array(3)
    const frontal = front.index === 0 ? desc.visibleHairline.filter(p => p !== null) : []
    for (let i = 0; i < position.count; i++) {
      const x = position.getX(i) * mirror * scalp.radii.x * 1.24 * volume + scalp.center.x
      let z = (position.getZ(i) - (back + frontEdge) / 2) * (2.23 * scalp.radii.z / (frontEdge - back)) * volume + scalp.center.z
      const y0 = position.getY(i)
      let y = y0 >= rootHeight
        ? peak - (box.max.y - y0) * (peak - rootWorld) / 1.12
        : hem + (y0 - box.min.y) / Math.max(rootHeight - box.min.y, .01) * (rootWorld - hem)
      const forward = clamp((z - scalp.center.z) / (scalp.radii.z * .70), 0, 1)
      const central = clamp(1.8 - Math.abs(x - scalp.center.x) / (scalp.radii.x * .55), 0, 1)
      const local = clamp((x - scalp.center.x) / fringeSpan, -1, 1)
      const hairlineSample = desc.visibleHairline[10 + Math.round(local * 8)]?.[1]
      const adjustment = hairlineSample === undefined ? 0 : clamp(
        (medianLine - hairlineSample) * photo.canvas.height / photo.faceHeight * (forehead - chin), -.009, .012,
      )
      y += Math.max(0, line + adjustment - y) * forward * central
      if (frontal.length >= 8 && forward > .55 && central > .30 && y < line + .028) {
        front.camera.project(x, y, z, projected)
        const [u, v] = projected
        if (u >= frontal[0][0] && u <= frontal[frontal.length - 1][0]) {
          const closest = frontal.reduce((a, b) => Math.abs(u - a[0]) <= Math.abs(u - b[0]) ? a : b)
          const spill = v - closest[1] - .006
          if (spill > 0) {
            front.camera.project(x, y + .01, z, lifted)
            if (v - lifted[1] > .004) {
              y += clamp(.01 * spill / (v - lifted[1]), 0, .026) * forward * central
            }
          }
        }
      }
      if (long && y < eyebrow) {
        const hanging = clamp((eyebrow - y) / (eyebrow - hem), 0, 1)
        const lateral = Math.abs(x - scalp.center.x) / scalp.radii.x
        const side = Math.sign(x - scalp.center.x)
        // Guide the observed side locks along the jaw towards the shoulders.
        z += clamp((lateral - .70) / .55, 0, 1) * hanging * (.026 + side * lengthBias * .06)
      }
      // Keep strands below the brow at the sides or behind the face.
      if (y < eyebrow && Math.abs(x - scalp.center.x) < scalp.radii.x * .84) z = Math.min(z, scalp.center.z)
      position.setXYZ(i, x, y, z)
    }
    if (mirror < 0) {
      const triangles = source.getIndex()!
      for (let i = 0; i < triangles.count; i += 3) {
        const third = triangles.getX(i + 2)
        triangles.setX(i + 2, triangles.getX(i + 1))
        triangles.setX(i + 1, third)
      }
    }
    liner = scalpLiner(head, scalp, line, part, observations)
    source.deleteAttribute('normal')
    const geometry = mergeGeometries([source, liner])
    if (!geometry) throw new Error('Saç kartları birleştirilemedi.')
    geometry.computeVertexNormals()
    if (material.map) {
      const diffuse = material.map
      material.map = addRootDetail(diffuse)
      if (material.map !== diffuse) diffuse.dispose()
    }
    material.vertexColors = true
    const mesh = new Mesh(geometry, material)
    mesh.name = 'AvatarHair'
    mesh.userData = { role: 'avatar-hair', source: 'MakeHuman CC0 hairstyle library', style,
      estimatedRear: true, observedLength: length, partProxy: desc.hairlinePartProxy,
      linerTriangles: liner.getIndex()!.count / 3, colorSrgb: rgb }
    scene.add(mesh)
    return { status: 'estimated', dispose: () => {
      mesh.removeFromParent()
      geometry.dispose()
      material.map?.dispose()
      material.dispose()
    } }
  } catch (error) {
    material.map?.dispose()
    material.dispose()
    throw error
  } finally {
    source.dispose()
    liner?.dispose()
  }
}
