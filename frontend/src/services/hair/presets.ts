import { Color, DoubleSide, Float32BufferAttribute, Mesh, MeshStandardMaterial, SRGBColorSpace, Vector3, type BufferGeometry, type Scene } from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import medium from '../../assets/hair/medium.glb?url'
import straight from '../../assets/hair/long-straight.glb?url'
import tied from '../../assets/hair/tied.glb?url'
import type { HeadModel } from '../../types/reconstruction'
import type { FacePhoto } from '../facePhoto'
import type { FlameFit } from '../flameClient'
import { buildGatheredCards, buildScalpCards, clamp, fiberAtlas, frontContact, scalpSampler, type HairStyle } from './cards'
import { fitLongDrape } from './longDrape'
import { observeHair, rasterDepth } from './observations'
import { buildRootBed, fitHairEnvelope, fitHairline } from './scalpFit'
import { hairHeadCrossings } from './validation'

const catalog: Partial<Record<HairStyle, string>> = { medium, 'long-straight': straight, 'long-wavy': straight, tied }
const middle = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)]
const knownMedian = (values: (number | null)[]) => middle(values.filter((x): x is number => x !== null))

/** Select a restrained horizontal adjustment from the observed drape, in photo space. */
function drapeScale(geometry: BufferGeometry, center: Vector3, shoulder: number, chin: number,
  views: Awaited<ReturnType<typeof observeHair>>['observations'], freeDrape: boolean) {
  const positions = geometry.getAttribute('position')
  const buffer = new Float64Array(3)
  const frames = views.map(v => {
    const projected = Array.from({ length: positions.count }, () => new Float64Array(3))
    v.camera.project(center.x, shoulder, center.z, buffer)
    return { ...v, projected, start: Math.floor(clamp(buffer[1], 0, 1) * v.height) * v.width }
  })
  const candidates = [[1, 1, 0], [.86, 1, 0], [1.13, 1, 0], [1, .86, 0], [1, 1.13, 0], [.90, .90, 0], [1.11, 1.11, 0]]
  if (freeDrape) candidates.push([1, 1, .055], [1, 1, .093], [1.13, 1, .073])
  let best = candidates[0], bestLoss = Infinity
  for (const candidate of candidates) {
    const [sx, sz, forward] = candidate
    let loss = .10 * (Math.abs(sx - 1) + Math.abs(sz - 1)) + .12 * forward
    for (const view of frames) {
      for (let i = 0; i < positions.count; i++) {
        const y = positions.getY(i)
        const mix = clamp((shoulder - y) / .085, 0, 1)
        const x = positions.getX(i) - center.x
        const z = positions.getZ(i) - center.z
        view.camera.project(center.x + x * (1 + (sx - 1) * mix), y,
          center.z + z * (1 + (sz - 1) * mix) + forward * drapePull(y, x, z, chin), view.projected[i])
      }
      const depth = rasterDepth(view.projected, geometry.getIndex()!.array, view.width, view.height)
      let errors = 0, region = 0
      for (let i = view.start; i < depth.length; i++) {
        const target = view.hair[i] === 1 && view.hairConfidence[i] > .67
        const drape = Number.isFinite(depth[i]) && depth[i] < view.headDepth[i] - .001
        if (target || drape) {
          region++
          if (target !== drape) errors += target ? 1 : 1.22
        }
      }
      loss += errors / Math.max(region, 1) / frames.length
    }
    if (loss < bestLoss) { bestLoss = loss; best = candidate }
  }
  return best
}

// Only the side locks can drape over the shoulders. The central locks remain
// behind the head and keep continuous coverage over the nape.
const drapePull = (y: number, x: number, z: number, chin: number) =>
  clamp((chin + .022 - y) / .110, 0, 1) ** 1.4
    * clamp((Math.abs(x) - .032) / .040, 0, 1) * clamp((z + .026) / .044, 0, 1)

function safeTriangles(geometry: BufferGeometry, head: BufferGeometry) {
  const points = geometry.getAttribute('position'), normals = geometry.getAttribute('normal')
  const triangles = geometry.getIndex()!.array
  const a = new Vector3(), b = new Vector3(), c = new Vector3(), cross = new Vector3(), normal = new Vector3()
  const clean: number[] = []
  for (let i = 0; i < triangles.length; i += 3) {
    const [p, q, r] = [triangles[i], triangles[i + 1], triangles[i + 2]]
    a.fromBufferAttribute(points, p)
    b.fromBufferAttribute(points, q).sub(a)
    c.fromBufferAttribute(points, r).sub(a)
    cross.crossVectors(b, c)
    if (cross.lengthSq() < 1e-17) continue
    normal.fromBufferAttribute(normals, p)
    if (cross.dot(normal) < 0) clean.push(p, r, q)
    else clean.push(p, q, r)
  }
  geometry.setIndex(clean)
  const crossings = hairHeadCrossings(geometry, head).triangles
  if (crossings.length) {
    const bad = new Set(crossings)
    geometry.setIndex(clean.filter((_, i) => !bad.has(Math.floor(i / 3))))
  }
  return crossings.length
}

function useVertexOpacity(geometry: BufferGeometry) {
  const color = geometry.getAttribute('color')
  if (color.itemSize === 4) return
  const rgba = new Float32Array(color.count * 4)
  for (let i = 0; i < color.count; i++) rgba.set([color.getX(i), color.getY(i), color.getZ(i), 1], i * 4)
  geometry.setAttribute('color', new Float32BufferAttribute(rgba, 4))
}

export async function addPresetHair(
  scene: Scene, fit: FlameFit, head: BufferGeometry, photos: readonly FacePhoto[], signal: AbortSignal,
): Promise<{ status: NonNullable<HeadModel['hairStatus']>; dispose?: () => void }> {
  const { scalp, observations } = await observeHair(photos, fit, signal)
  const descriptions = observations.map(view => view.description)
  const palettes = descriptions.flatMap(d => d.palette ? [d.palette] : [])
  if (observations.length < 2 || !palettes.length) return { status: 'no-reliable-visible-hair' }

  const front = observations.find(v => v.index === 0) ?? observations[0]
  const desc = front.description
  const length = Math.max(desc.visibleLength, ...descriptions.map(d => Math.min(d.visibleLength, desc.visibleLength + .23)))
  const lift = clamp(middle(descriptions.map(d => d.crownLift)), 0, .33)
  const contour = knownMedian(descriptions.map(d => d.crownBend)) ?? .015
  const flow = knownMedian(descriptions.map(d => d.flowCoherence)) ?? .48
  const tiedAtNape = length < .26 && [1, 2].every(i => observations.some(v => v.index === i && v.description.napeOutsideHead >= .046))
  const wave = (knownMedian(descriptions.map(d => d.outlineBend)) ?? 0) > .025 || (contour > .014 && flow < .43)
  const curls = contour > .023 && flow < .23 && lift > .075
  const style: HairStyle = tiedAtNape ? 'tied' : length >= .54 ? wave ? 'long-wavy' : 'long-straight'
    : length >= -.25 ? 'medium' : lift < .033 && length < -.50 ? 'buzz'
    : curls ? 'curly' : wave ? 'short-wavy' : 'short-straight'

  const rgb = [0, 1, 2].map(k => [0, 1, 2].map(c => middle(palettes.map(p => p[k][c]))))
  const palette = rgb.map(([r, g, b]) => new Color().setRGB(r / 255, g / 255, b / 255, SRGBColorSpace))
  const part = front.index === 0 ? desc.hairlinePartProxy : null
  const anchor = (id: number) => fit.landmarks[fit.sourceIndices.indexOf(id)]
  const browTails = [anchor(70), anchor(300)].sort((a, b) => a[0] - b[0])
  const brow = (browTails[0][1] + browTails[1][1]) / 2
  const forehead = anchor(168)[1] + .023
  const chin = anchor(152)[1]
  const photo = photos[front.index]
  const track = desc.visibleHairline.slice(5, 16).flatMap(p => p ? [p[1]] : [])
  const line = clamp(track.length >= 4
    ? forehead + (photo.points[10].y - middle(track)) * photo.canvas.height / photo.faceHeight * (forehead - chin)
    : scalp.crown - .060, brow + .021, scalp.crown - .033)

  const sideViews = observations.filter(v => v.index === 1 || v.index === 2)
  const compactTie = style === 'tied' && sideViews.length === 2 && sideViews.every(v => !v.description.bottomCropped && v.description.visibleLength < .12)
  const url = compactTie ? undefined : catalog[style]
  let asset: Mesh<BufferGeometry, MeshStandardMaterial> | undefined
  if (url) {
    const response = await fetch(url, { signal })
    if (!response.ok) return { status: 'estimation-failed' }
    const gltf = await new GLTFLoader().parseAsync(await response.arrayBuffer(), '')
    asset = gltf.scene.children[0] as typeof asset
  }

  const sampler = scalpSampler(head, scalp)
  const source = asset?.geometry
  let cardGeometry: BufferGeometry | undefined
  let roots: BufferGeometry | undefined
  let gathered: BufferGeometry | undefined
  let frontLocks: ReturnType<typeof fitLongDrape> | undefined
  try {
    signal.throwIfAborted()
    const edge = fitHairline(scalp, sampler, observations, line, browTails)
    const envelope = fitHairEnvelope(sampler, edge, observations, lift)
    roots = buildRootBed(head, scalp, edge, palette[1])
    const cards = buildScalpCards(sampler, edge, envelope, style, part, palette)
    cardGeometry = cards.geometry
    if (compactTie) {
      const nape = middle(sideViews.map(v => v.description.napeOutsideHead))
      const radius = clamp(Math.sqrt(nape) * (forehead - chin) * .65, .023, .042)
      gathered = buildGatheredCards(sampler, chin, radius, palette[1])
    }
    if (source) {
      // The authored cards form the hanging locks and ponytail. The scalp
      // ribbons supply the close fit, root detail and overlapping upper layers.
      source.computeBoundingBox()
      const box = source.boundingBox!
      const positions = source.getAttribute('position'), coords = source.getAttribute('uv')
      const top = Array.from({ length: positions.count }, (_, i) => i).filter(i => positions.getY(i) > box.max.y - .91)
      const back = Math.min(...top.map(i => positions.getZ(i))), forward = Math.max(...top.map(i => positions.getZ(i)))
      const volume = clamp(.92 + lift * (style === 'tied' ? .65 : 1.12), .93, 1.09)
      const root = box.max.y - 1.12
      const peak = scalp.crown + .004 + lift * .035
      const shoulder = Math.max(brow + .015, peak - .084)
      const hem = style === 'tied' ? chin - .05 : chin - clamp(length * .132, -.002, .16)
      const mirror = style === 'medium' && (part ?? 0) < -.09 ? -1 : 1
      const shades = new Float32Array(positions.count * 4)
      const vertex = new Vector3()
      for (let i = 0; i < positions.count; i++) {
        const x0 = positions.getX(i), y0 = positions.getY(i), z0 = positions.getZ(i)
        let x = scalp.center.x + x0 * mirror * scalp.radii.x * 1.19 * volume
        let z = scalp.center.z + (z0 - (back + forward) / 2) * (2.14 * scalp.radii.z / (forward - back)) * volume
        let y = y0 >= root ? peak - (box.max.y - y0) * (peak - shoulder) / 1.12
          : hem + (y0 - box.min.y) * (shoulder - hem) / Math.max(root - box.min.y, .01)
        if (style === 'long-wavy' && y < brow) {
          const t = clamp((brow - y) / (brow - hem), 0, 1)
          const wiggle = Math.sin(t * 10.2 + z0 * 2.6 + x0 * 1.7) * t ** .8
          x += .009 * wiggle * Math.sign(x0)
          z += .006 * wiggle
        }
        const lateral = Math.abs(x - scalp.center.x) / scalp.radii.x
        const atFront = clamp((z - scalp.center.z) / (scalp.radii.z * .74), 0, 1)
        const fringe = clamp(1.5 - lateral, 0, 1) * atFront
        y += Math.max(0, line + .006 - y) * fringe
        if (y < brow + .005 && lateral < .88) z = Math.min(z, scalp.center.z)
        vertex.set(x, y, z)
        sampler.clear(vertex, .0019)
        positions.setXYZ(i, vertex.x, vertex.y, vertex.z)
        coords.setX(i, (2 + coords.getX(i) * 507) / 1024)
        const tint = palette[1]
        const band = .94 + .10 * Math.sin(26 * x0 + 4.3 * z0) + .055 * Math.cos(44 * z0)
        shades.set([tint.r * band, tint.g * band, tint.b * band, 1], i * 4)
      }
      if (mirror < 0) {
        const triangles = source.getIndex()!
        for (let i = 0; i < triangles.count; i += 3) {
          const second = triangles.getX(i + 1)
          triangles.setX(i + 1, triangles.getX(i + 2))
          triangles.setX(i + 2, second)
        }
      }
      const [sx, sz, forwardPull] = drapeScale(source, scalp.center, shoulder, chin, observations, style !== 'tied')
      const triangles = source.getIndex()!.array
      const trimmed: number[] = []
      for (let i = 0; i < triangles.length; i += 3) {
        const [a, b, c] = [triangles[i], triangles[i + 1], triangles[i + 2]]
        const bottom = Math.min(positions.getY(a), positions.getY(b), positions.getY(c))
        const x = (positions.getX(a) + positions.getX(b) + positions.getX(c)) / 3 - scalp.center.x
        const z = (positions.getZ(a) + positions.getZ(b) + positions.getZ(c)) / 3 - scalp.center.z
        // Authored locks supply the drape. Let the fitted roots own the
        // forehead and crown, where overlapping templates can form a second rim.
        const forehead = bottom > brow + .003 && z > .50 * scalp.radii.z && Math.abs(x) < .73 * scalp.radii.x
        if (bottom < scalp.crown - .036 && !forehead) trimmed.push(a, b, c)
      }
      source.setIndex(trimmed)
      for (let i = 0; i < positions.count; i++) {
        vertex.fromBufferAttribute(positions, i)
        const mix = clamp((shoulder - vertex.y) / .085, 0, 1)
        const x = vertex.x - scalp.center.x, z = vertex.z - scalp.center.z
        vertex.x = scalp.center.x + x * (1 + (sx - 1) * mix)
        vertex.z = scalp.center.z + z * (1 + (sz - 1) * mix) + forwardPull * drapePull(vertex.y, x, z, chin)
        const lateral = (vertex.x - scalp.center.x) / scalp.radii.x
        const anterior = (vertex.z - scalp.center.z) / scalp.radii.z
        const phi = Math.atan2(lateral, anterior)
        const theta = Math.atan2(Math.hypot(lateral, anterior), (vertex.y - scalp.center.y) / scalp.radii.y)
        const nearTemple = frontContact(phi) * clamp((Math.abs(lateral) - .45) / .25, 0, 1)
          * clamp((vertex.y - brow + .040) / .055, 0, 1)
        if (nearTemple > 0) {
          // The front of the authored drape tapers into the same surface as
          // the root cards. Preserve its free-hanging length below the temple.
          const onScalp = sampler.point(phi, Math.min(theta, edge(phi) - .028), .0027)
          vertex.lerp(onScalp, .91 * nearTemple)
          const meetsRoots = clamp((edge(phi) + .13 - theta) / .20, 0, 1)
          shades[i * 4 + 3] = 1 - .88 * nearTemple * meetsRoots
        }
        sampler.clear(vertex, .002)
        positions.setXYZ(i, vertex.x, vertex.y, vertex.z)
      }
      source.computeVertexNormals()
      source.setAttribute('color', new Float32BufferAttribute(shades, 4))
      if (style === 'long-straight' || style === 'long-wavy') {
        frontLocks = fitLongDrape(source, sampler, scalp.center, scalp.radii.x, chin, observations, palette,
          style === 'long-wavy', signal)
      }
    }
    const parts = [roots, cardGeometry]
    if (source) parts.push(source)
    if (gathered) parts.push(gathered)
    if (frontLocks) parts.push(...frontLocks.parts)
    if (source) parts.forEach(useVertexOpacity)
    const geometry = mergeGeometries(parts)
    if (!geometry) throw new Error('Saç kartları birleştirilemedi.')
    const crossings = safeTriangles(geometry, head)
    const map = fiberAtlas(asset?.material.map)
    const material = new MeshStandardMaterial({
      map, roughness: .89, metalness: 0, side: DoubleSide, vertexColors: true,
      alphaTest: .30, alphaToCoverage: true, transparent: false, depthWrite: true,
    })
    const mesh = new Mesh(geometry, material)
    mesh.name = 'AvatarHair'
    mesh.userData = { role: 'avatar-hair', source: asset ? 'MakeHuman CC0 and layered hair cards' : 'Layered hair cards',
      style, compactTie, estimatedRear: true, observedLength: length, crownLift: lift, partProxy: part, cards: cards.cards, colorSrgb: rgb[1],
      contour, flowCoherence: flow, clippedTriangles: crossings, frontLocks: frontLocks?.fits }
    scene.add(mesh)
    return { status: 'estimated', dispose: () => {
      mesh.removeFromParent()
      geometry.dispose()
      map.dispose()
      material.dispose()
    } }
  } finally {
    sampler.dispose()
    asset?.material.map?.dispose()
    asset?.material.dispose()
    source?.dispose()
    cardGeometry?.dispose()
    roots?.dispose()
    gathered?.dispose()
    frontLocks?.parts.forEach(part => part.dispose())
  }
}
