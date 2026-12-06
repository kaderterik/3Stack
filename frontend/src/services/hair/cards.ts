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
    ctx.save()
    ctx.beginPath()
    ctx.rect(start + 3, 3, 114, 506)
    ctx.clip()
    for (let strand = 0; strand < 106; strand++) {
      const k = variant * 170 + strand
      const x = start + 14 + 92 * noise(k)
      const end = 405 + 102 * noise(k + 15)
      const bend = (noise(k + 58) - .5) * (8 + variant * 4)
      const tone = Math.round(200 + 54 * noise(k + 65))
      const opacity = .58 + noise(k + 30) * .4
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
    const tone = Math.round(222 + 24 * noise(y * .67 + Math.round(x / 3) * 13))
    const coverage = clamp((x - 1.8 - 7 * noise(y * .31) - 4 * noise(y + 5)) / 12, 0, 1)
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
  function addCard(seed: number, tint: Color, coordinates: (t: number, edge: number) => [number, number, number]) {
    const first = pos.length / 3
    const atlas = Math.floor(noise(seed + 2) * 4)
    for (let j = 0; j <= 5; j++) {
      const t = j / 5
      for (const side of [-1, 1]) {
        const [phi, theta, offset] = coordinates(t, side)
        const surface = sample.surface(phi, theta)
        const p = surface.point.addScaledVector(surface.normal, offset)
        pos.push(p.x, p.y, p.z)
        normal.push(surface.normal.x, surface.normal.y, surface.normal.z)
        uv.push((512 + atlas * 120 + (side < 0 ? 5 : 115)) / 1024, (4 + t * 504) / 512)
        const tone = (.95 + .10 * noise(seed + 26)) * (.86 + .14 * t)
        color.push(tint.r * tone, tint.g * tone, tint.b * tone)
      }
      if (j) {
        const p = first + 2 * (j - 1)
        index.push(p, p + 2, p + 1, p + 1, p + 2, p + 3)
      }
    }
  }
  // Radial rings converge here. Cross the crown with short individual cards
  // so the vertex pole cannot become a visible patch of bare scalp.
  for (let i = 0; i < 18; i++) {
    const angle = i * tau / 18 + partShift
    addCard(i + 941, palette[1], (t, side) => {
      const along = (t - .45) * (.54 + .16 * noise(i + 901))
      const width = side * (.08 + Math.sin(t * Math.PI) * .085)
      const x = along * Math.sin(angle) + width * Math.cos(angle)
      const z = along * Math.cos(angle) - width * Math.sin(angle)
      const phi = Math.atan2(x, z), theta = Math.hypot(x, z)
      return [phi, theta, .0017 + i % 3 * .0015 + envelope(phi, theta) * Math.sin(t * Math.PI) * (.72 + i % 3 * .10)]
    })
  }
  // Offset and stagger the root layers. Each ribbon has its own taper, bend
  // and color, including on the back of the head.
  const rings = buzz ? 11 : 8
  for (let layer = 0; layer < 3; layer++) for (let row = 0; row < rings; row++) {
    const radial = (row + .28 + layer * .28) / rings
    const count = Math.max(10, Math.ceil((buzz ? 83 : 55) * Math.sin(.14 + radial * 1.51)))
    for (let i = 0; i < count; i++) {
      const seed = pos.length + row * 17 + layer * 471
      const initial = (i + .37 * layer + .50 * noise(seed)) * tau / count
      const start = Math.max(.009, (radial + .033 * (noise(seed + 1) - .5)) * boundary(initial))
      const width = (buzz ? .56 : .61) * tau / count * (.80 + noise(seed + 6) * .35)
      const length = (buzz ? .20 : style === 'curly' ? .49 : short ? .56 : .64) * (.77 + noise(seed + 3) * .55)
      const tint = palette[1].clone().lerp(palette[noise(seed + 9) < .22 ? 0 : noise(seed + 4) > .78 ? 2 : 1], .42)
      const sway = (noise(seed + 11) - .5) * (buzz ? .10 : .27)
      const bend = Math.sin(initial - partShift) * (style === 'tied' ? -.32 : .28) + sway
      addCard(seed, tint, (t, side) => {
        const curl = Math.sin(t * tau * (curve > .9 ? 1.26 : .72)) * curve
        const phi = initial + partShift * (1 - radial) * .75 + bend * t + .15 * curl
        const limit = boundary(phi) + .010 + .027 * noise(seed + 18)
        const travel = Math.max(.018, Math.min(length, limit - start))
        const tip = Math.min(limit, start + travel * t)
        const rootDistance = clamp((limit - tip) / .14, 0, 1)
        const takeoff = Math.min(1, t * 4) * (.89 + .11 * Math.sin(t * Math.PI))
        const volume = envelope(phi, tip) * (buzz ? .25 : .28 + layer * .34) * (.84 + .34 * noise(seed + 13))
        const off = .00115 + layer * .00065 + volume * (.43 + .57 * rootDistance) * takeoff * (1 + .12 * curl)
        const half = width * (.48 + .52 * Math.sin(Math.PI * t)) * (1 - .80 * t ** 4)
        return [phi + side * half, tip, off + side * curl * .00065]
      })
    }
  }
  const result = new BufferGeometry()
  result.setAttribute('position', new Float32BufferAttribute(pos, 3))
  result.setAttribute('uv', new Float32BufferAttribute(uv, 2))
  result.setAttribute('color', new Float32BufferAttribute(color, 3))
  result.setAttribute('normal', new Float32BufferAttribute(normal, 3))
  result.setIndex(index)
  return { geometry: result, cards: pos.length / 36 }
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
