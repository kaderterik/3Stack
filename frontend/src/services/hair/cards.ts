import {
  BufferGeometry, CanvasTexture, DoubleSide, Float32BufferAttribute, Mesh, MeshBasicMaterial,
  Raycaster, SRGBColorSpace, Vector3, type Color, type Texture,
} from 'three'
import type { fitScalp } from './observations'

export const clamp = (x: number, a: number, b: number) => Math.max(a, Math.min(b, x))
const tau = 2 * Math.PI
function noise(n: number) {
  const x = Math.sin(n * 112.19 + 9.27) * 43917.53
  return x - Math.floor(x)
}

export type HairStyle = 'buzz' | 'short-straight' | 'short-wavy' | 'curly' | 'medium' | 'long-straight' | 'long-wavy' | 'tied'

type Scalp = ReturnType<typeof fitScalp>

export function scalpSampler(head: BufferGeometry, scalp: Scalp) {
  const material = new MeshBasicMaterial({ side: DoubleSide })
  const ray = new Raycaster()
  const mesh = new Mesh(head, material)
  function hitScalp(direction: Vector3) {
    ray.set(scalp.center, direction)
    return ray.intersectObject(mesh, false)[0]
  }
  function surface(phi: number, theta: number) {
    const sin = Math.sin(theta)
    const ellipsoid = new Vector3(Math.sin(phi) * sin * scalp.radii.x, Math.cos(theta) * scalp.radii.y,
      Math.cos(phi) * sin * scalp.radii.z)
    const direction = ellipsoid.clone().normalize()
    const hit = hitScalp(direction)
    const normal = hit?.normal?.clone().normalize() ?? direction.clone()
    if (normal.dot(direction) < 0) normal.negate()
    // Mix the radial direction in near sharp skin folds so adjacent roots
    // cannot be lifted away from one another by opposing triangle normals.
    normal.lerp(direction, .24).normalize()
    return { point: hit?.point ?? ellipsoid.add(scalp.center), normal }
  }
  return {
    surface,
    point(phi: number, theta: number, offset: number) {
      const { point, normal } = surface(phi, theta)
      return point.addScaledVector(normal, offset)
    },
    clear(point: Vector3, offset: number) {
      const n = point.clone().sub(scalp.center).normalize()
      const hit = hitScalp(n)?.point
      if (hit) {
        const gap = point.clone().sub(hit).dot(n)
        if (gap < offset) point.addScaledVector(n, offset - gap)
      }
    },
    dispose: () => material.dispose(),
  }
}

export type ScalpSampler = ReturnType<typeof scalpSampler>

export function frontContact(phi: number) {
  const front = clamp((Math.cos(phi) + .23) / .63, 0, 1)
  return front * front * (3 - 2 * front)
}

// The frontal and temporal roots need room to thin into the scalp.
export const rootFade = (phi: number) => .085 + frontContact(phi) * (.087 - .024 * Math.sin(phi) ** 2)

export function fiberAtlas(source?: Texture | null) {
  const canvas = document.createElement('canvas')
  canvas.width = 1024
  canvas.height = 512
  const ctx = canvas.getContext('2d')!
  const image = source?.image
  if (image instanceof ImageBitmap || image instanceof HTMLImageElement || image instanceof HTMLCanvasElement) {
    ctx.drawImage(image, 0, 0, 512, 512)
  }
  // Draw tapered groups of fine hairs in four atlas columns. Their soft edges
  // become the cutout mask and survive GLB export in the base-color texture.
  for (let variant = 0; variant < 4; variant++) {
    const start = 512 + variant * 120
    if (variant < 3) {
      // Preserve a continuous but tapered core inside each lock as the
      // individual subpixel fibers disappear into the lower texture mips.
      const core = ctx.createImageData(120, 512)
      for (let y = 0; y < 512; y++) {
        const t = y / 511
        const halfWidth = .32 * (1 - .62 * t ** 3)
        const center = .5 + .032 * Math.sin(t * tau + variant) * Math.sin(t * Math.PI)
        const ends = clamp(t / .09, 0, 1) * clamp((.96 - t) / .21, 0, 1)
        for (let x = 0; x < 120; x++) {
          const weight = clamp((halfWidth - Math.abs(x / 119 - center)) / .12, 0, 1)
          const shade = Math.round(204 + 34 * noise(x * .9 + variant * 59))
          const alpha = Math.round(255 * .68 * ends * weight)
          const offset = 4 * (y * 120 + x)
          core.data.set([shade, shade, shade, alpha], offset)
        }
      }
      ctx.putImageData(core, start, 0)
    }
    ctx.save()
    ctx.beginPath()
    ctx.rect(start + 3, 3, 114, 506)
    ctx.clip()
    for (let strand = 0; strand < 106; strand++) {
      const k = variant * 170 + strand
      const crossSection = noise(k)
      const x = start + 14 + 92 * crossSection
      const end = 365 + 140 * noise(k + 15)
      const bend = (noise(k + 58) - .5) * (8 + variant * 4)
      const tone = Math.round(200 + 54 * noise(k + 65))
      const edge = Math.min(crossSection, 1 - crossSection)
      const opacity = (.62 + noise(k + 30) * .36) * (.28 + .72 * clamp(edge / .16, 0, 1))
      const alpha = ctx.createLinearGradient(0, 0, 0, end)
      alpha.addColorStop(0, `rgba(${tone},${tone},${tone},${opacity * .77})`)
      alpha.addColorStop(.21, `rgba(${tone},${tone},${tone},${opacity})`)
      alpha.addColorStop(.77, `rgba(${tone},${tone},${tone},${opacity})`)
      alpha.addColorStop(1, `rgba(${tone},${tone},${tone},0)`)
      ctx.strokeStyle = alpha
      ctx.lineWidth = .64 + 1.16 * noise(k + 9)
      ctx.beginPath()
      ctx.moveTo(x, 0)
      ctx.bezierCurveTo(x + bend, end * .29, x - bend, end * .71, x + bend * .75, end)
      ctx.stroke()
    }
    ctx.restore()
  }
  const roots = ctx.createImageData(28, 512)
  for (let y = 0; y < 512; y++) for (let x = 0; x < 28; x++) {
    const i = (y * 28 + x) * 4
    const density = clamp((x - 2) / 24, 0, 1)
    const fiber = clamp(.55 + .24 * Math.sin(y * 1.72 + x * .08) + .18 * Math.sin(y * 2.86 - x * .15), .08, .96)
    const tone = Math.round(255 - 33 * density * (1 - fiber))
    const coverage = clamp(density * (.44 + .96 * fiber) + density ** 2 * .27, 0, 1)
    roots.data.set([tone, tone, tone, 255 * coverage], i)
  }
  ctx.putImageData(roots, 996, 0)
  const map = new CanvasTexture(canvas)
  map.flipY = false
  map.colorSpace = SRGBColorSpace
  return map
}

export function buildScalpCards(
  sample: ScalpSampler, boundary: (phi: number) => number,
  envelope: (phi: number, theta: number) => number, style: HairStyle, part: number | null, palette: readonly Color[],
) {
  const pos: number[] = [], uv: number[] = [], color: number[] = [], index: number[] = [], normal: number[] = []
  const curve = style === 'curly' ? 1 : style === 'short-wavy' || style === 'long-wavy' ? .55 : .18
  const buzz = style === 'buzz'
  const short = style.startsWith('short') || style === 'curly' || buzz
  const partShift = clamp((part ?? 0) * 1.55, -.38, .38)
  let cards = 0
  function addCard(seed: number, tint: Color, coordinates: (t: number, edge: number) => [number, number, number],
    fineRoot = false) {
    const first = pos.length / 3
    const atlas = fineRoot ? 3 : Math.floor(noise(seed + 2) * 3)
    const segments = fineRoot ? 5 : 8
    const surfaceLighting = fineRoot ? .12 : .31
    const points: Vector3[] = [], scalpNormals: Vector3[] = []
    cards++
    for (let j = 0; j <= segments; j++) {
      const t = j / segments
      for (const side of [-1, 1]) {
        const [phi, theta, offset] = coordinates(t, side)
        const surface = sample.surface(phi, theta)
        const interior = clamp((boundary(phi) - theta - .035) / .25, 0, 1)
        const hold = frontContact(phi) * (1 - interior * interior * (3 - 2 * interior))
        const p = surface.point.addScaledVector(surface.normal, offset * (1 - hold * .88) + hold * .0010)
        points.push(p)
        scalpNormals.push(surface.normal)
        pos.push(p.x, p.y, p.z)
        uv.push((512 + atlas * 120 + (side < 0 ? 5 : 115)) / 1024, (4 + t * 504) / 512)
        const tone = (.95 + .10 * noise(seed + 26)) * (.86 + .14 * t)
        color.push(tint.r * tone, tint.g * tone, tint.b * tone)
      }
      if (j) {
        const p = first + 2 * (j - 1)
        index.push(p, p + 2, p + 1, p + 1, p + 2, p + 3)
      }
    }
    const across = new Vector3(), along = new Vector3(), face = new Vector3()
    for (let j = 0; j <= segments; j++) {
      const row = 2 * j, previous = Math.max(0, row - 2), next = Math.min(2 * segments, row + 2)
      across.subVectors(points[row + 1], points[row])
      along.subVectors(points[next], points[previous]).add(points[next + 1]).sub(points[previous + 1])
      face.crossVectors(along, across).normalize()
      for (const k of [row, row + 1]) {
        const scalpNormal = scalpNormals[k]
        const mix = face.dot(scalpNormal) >= 0 ? surfaceLighting : -surfaceLighting
        scalpNormal.multiplyScalar(1 - surfaceLighting).addScaledVector(face, mix).normalize()
        normal.push(scalpNormal.x, scalpNormal.y, scalpNormal.z)
      }
    }
  }
  // A visible part divides the flow into two banks. In its absence, make
  // continuous neighboring paths across the crown without cutting a part.
  for (const bank of part === null ? [0] : [-1, 1]) {
    const lanes = 33
    for (let layer = 0; layer < 3; layer++) for (let lane = 0; lane < lanes; lane++) {
      const seed = 6071 + lane * 11 + layer * 367 + (bank + 1) * 1117
      const z0 = (lane - (lanes - 1) / 2 + .32 * layer + .30 * (noise(seed) - .5)) * .040
      const reach = Math.sqrt(Math.max(.08, .57 - z0 ** 2)) * (.79 + .18 * noise(seed + 1))
      const start = .015 + layer * .038 + .067 * noise(seed + 12)
      const width = .032 + noise(seed + 9) * .011
      const tint = palette[1].clone().lerp(palette[noise(seed + 11) < .55 ? 2 : 0], .22)
      addCard(seed, tint, (t, side) => {
        const lift = Math.sin(t * Math.PI) ** .70
        const wave = .025 * curve * Math.sin(t * tau * (1 + curve) + z0 * 6) * Math.sin(t * Math.PI)
        const x = bank === 0 ? reach * (2 * t - 1) + .10 * z0 * t
          : partShift * .51 * (1 - z0 ** 2) + bank * (start + t * reach)
        const z = z0 - t * (.09 + .20 * (1 - Math.abs(z0))) + (bank || 1) * wave
          + side * width * (.63 + .37 * Math.sin(t * Math.PI)) * (1 - .65 * t ** 4)
        const phi = Math.atan2(x, z), theta = Math.hypot(x, z)
        const height = envelope(phi, theta) * (buzz ? .20 : .55 + .14 * layer)
        return [phi, theta, .0017 + layer * .0007 + height * lift]
      })
    }
  }
  // Offset and stagger the root layers. Each ribbon has its own taper, bend
  // and color, including on the back of the head.
  const rings = buzz ? 11 : 8
  for (let layer = 0; layer < 3; layer++) for (let row = 0; row < rings; row++) {
    const radial = (row + .28 + layer * .28) / rings
    const count = Math.max(10, Math.ceil((buzz ? 83 : 68) * Math.sin(.14 + radial * 1.51)))
    for (let i = 0; i < count; i++) {
      const seed = 18001 + i * 11 + row * 997 + layer * 11213
      const initial = (i + .37 * layer + .50 * noise(seed)) * tau / count
      const start = Math.max(.009, (radial + .033 * (noise(seed + 1) - .5)) * boundary(initial))
      if (start < .31) continue
      const width = (buzz ? .56 : .67 - .06 * layer) * tau / count * (.86 + noise(seed + 6) * .23)
      const length = (buzz ? .20 : style === 'curly' ? .49 : short ? .56 : .64) * (.77 + noise(seed + 3) * .55)
      const tint = palette[1].clone().lerp(palette[noise(seed + 9) < .22 ? 0 : noise(seed + 4) > .78 ? 2 : 1], .42)
      const sway = (noise(seed + 11) - .5) * (buzz ? .10 : .16)
      const bend = Math.sin(initial - partShift) * (style === 'tied' ? -.30 : .24) + sway
      const curlAt = (t: number) => Math.sin(t * tau * (curve > .9 ? 1.26 : .72)) * curve
      const direction = (t: number) => initial + partShift * (1 - radial) * .54 + bend * t + .085 * curlAt(t)
      // Bound the whole path before sampling it. Clamping individual rows
      // to a shifting limit can fold a ribbon back over itself at the temple.
      const limit = Math.min(...Array.from({ length: 7 }, (_, j) => {
        const phi = direction(j / 6)
        return boundary(phi) - rootFade(phi) * .26 - width * .19
      }))
      const travel = Math.min(length, limit - start)
      if (travel <= .028) continue
      addCard(seed, tint, (t, side) => {
        const curl = curlAt(t)
        const phi = direction(t)
        const tip = start + travel * t
        const rootDistance = clamp((boundary(phi) - tip) / .19, 0, 1)
        const rise = Math.sin(Math.PI / 2 * clamp(t / .31, 0, 1))
        const settle = Math.sin(Math.PI / 2 * clamp((1 - t) / .26, 0, 1))
        const volume = envelope(phi, tip) * (buzz ? .25 : .56 + layer * .18)
        const off = .00115 + layer * .00065 + volume * (.67 + .33 * rootDistance) * rise * settle * (1 + .07 * curl)
        const half = width * (.55 + .45 * Math.sin(Math.PI * t)) * (1 - .87 * t ** 3)
        return [phi + side * half, tip, off + side * curl * .00065]
      })
    }
  }
  // Sparse roots bridge the transition at the forehead, temples and nape.
  // Keep them close to the fitted skin and stagger their start points.
  const wisps = buzz ? 128 : 168
  for (let i = 0; i < wisps; i++) {
    const seed = 34001 + i * 13
    const initial = (i + 1.18 * noise(seed)) * tau / wisps
    const spread = rootFade(initial)
    const start = boundary(initial) - spread * (.42 + .36 * noise(seed + 3))
    const width = (.004 + .007 * noise(seed + 8)) * (buzz ? .74 : 1)
    const length = spread * (.50 + .60 * noise(seed + 9))
    const tint = palette[1].clone().lerp(palette[2], .34 + noise(seed + 4) * .38)
    addCard(seed, tint, (t, side) => {
      const direction = -.075 * Math.sin(initial - partShift) + .035 * Math.sin(initial * 7)
      const phi = initial + t * direction + side * width * (1 - .92 * t ** 2)
      return [phi, start + t * length, .00092 + .0018 * Math.sin(t * Math.PI) * (buzz ? .42 : 1)]
    }, true)
  }
  // Guide the short temple roots into the side locks along the same fitted
  // contour. Keep the ends swept to the side of the face.
  for (const side of [-1, 1]) for (let i = 0; i < 42; i++) {
    const seed = 42001 + i * 29 + side * 9643
    const angle = side * (.41 + (i + .55 * noise(seed)) * .027)
    const depth = .12 + .10 * noise(seed + 3)
    const width = .009 + .006 * noise(seed + 8)
    const travel = .08 + .09 * noise(seed + 13)
    const tint = palette[1].clone().lerp(palette[2], .2 + .18 * noise(seed + 9))
    addCard(seed, tint, (t, edge) => {
      const phi = angle + side * travel * t + edge * width * (1 - .86 * t ** 2)
      const theta = boundary(phi) - depth * (1 - t) - .022 + .03 * noise(seed + 15) * t
      return [phi, theta, .0010 + .0032 * Math.sin(Math.PI * t)]
    }, true)
  }
  const result = new BufferGeometry()
  result.setAttribute('position', new Float32BufferAttribute(pos, 3))
  result.setAttribute('uv', new Float32BufferAttribute(uv, 2))
  result.setAttribute('color', new Float32BufferAttribute(color, 3))
  result.setAttribute('normal', new Float32BufferAttribute(normal, 3))
  result.setIndex(index)
  return { geometry: result, cards }
}

/** Short curled ribbons gathered at the nape, for masks showing a compact tie. */
export function buildGatheredCards(sample: ScalpSampler, chin: number, radius: number, tint: Color) {
  const origin = sample.point(Math.PI, 1.91, radius * .53)
  origin.y = clamp(origin.y, chin + .031, chin + .054)
  const positions: number[] = [], colors: number[] = [], normals: number[] = [], uvs: number[] = [], faces: number[] = []
  const point = new Vector3(), normal = new Vector3()
  const nape = new Vector3(0, 0, -1)
  function addVertex(variant: number, shade: number, t: number, side: number) {
    sample.clear(point, .0026)
    positions.push(point.x, point.y, point.z)
    normals.push(normal.x, normal.y, normal.z)
    colors.push(tint.r * shade, tint.g * shade, tint.b * shade)
    uvs.push((512 + variant * 120 + (side < 0 ? 5 : 115)) / 1024, (4 + t * 504) / 512)
  }
  function connect(first: number, row: number) {
    if (row === 0) return
    const a = first + (row - 1) * 2
    faces.push(a, a + 2, a + 1, a + 1, a + 2, a + 3)
  }
  for (let strand = 0; strand < 144; strand++) {
    const first = positions.length / 3
    const variant = strand % 4
    const angle = strand * 2.39996323
    const depth = .88 + noise(strand + 6) * .17
    const phase = -.29 + noise(strand + 101) * 1.39
    for (let row = 0; row <= 6; row++) {
      const t = row / 6
      for (const side of [-1, 1]) {
        const a = angle + 1.08 * t + side * (.16 + .12 * Math.sin(t * Math.PI)) * (1 - .72 * t ** 4)
        const polar = phase + t * 1.64
        normal.set(Math.cos(a) * Math.sin(polar), Math.sin(a) * Math.sin(polar), -Math.cos(polar))
        point.set(origin.x + normal.x * radius * depth * 1.06, origin.y + normal.y * radius * depth,
          origin.z + normal.z * radius * depth * .74)
        addVertex(variant, .82 + .25 * noise(strand + 3), t, side)
      }
      connect(first, row)
    }
  }
  // Tie the gathered ribbons into the rear scalp with overlapping locks.
  for (let strand = 0; strand < 44; strand++) {
    const first = positions.length / 3
    const offset = (noise(strand + 931) - .5) * 1.05
    const begin = 1.29 + .29 * noise(strand + 913)
    for (let row = 0; row <= 6; row++) {
      const t = row / 6
      const blend = t * t * (3 - 2 * t)
      for (const side of [-1, 1]) {
        const width = side * (.025 + .007 * Math.sin(t * Math.PI))
        const { point: skin, normal: skinNormal } = sample.surface(Math.PI + offset * (1 - .47 * t) + width, begin + .59 * t)
        point.copy(origin).add(new Vector3(-offset * radius * .99 + width * radius, radius * .50, -radius * .58))
        point.lerp(skin.addScaledVector(skinNormal, .002 + noise(strand + 957) * .004), 1 - blend)
        normal.copy(skinNormal).lerp(nape, blend).normalize()
        addVertex(strand % 4, .83 + .16 * noise(strand + 3), t, side)
      }
      connect(first, row)
    }
  }
  const geometry = new BufferGeometry()
  geometry.setAttribute('position', new Float32BufferAttribute(positions, 3))
  geometry.setAttribute('normal', new Float32BufferAttribute(normals, 3))
  geometry.setAttribute('uv', new Float32BufferAttribute(uvs, 2))
  geometry.setAttribute('color', new Float32BufferAttribute(colors, 3))
  geometry.setIndex(faces)
  return geometry
}
