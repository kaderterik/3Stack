import { BufferGeometry, CanvasTexture, Color, Float32BufferAttribute, LinearFilter, SRGBColorSpace } from 'three'
import type { FaceLandmark } from '../types/reconstruction'
import type { FlameFit } from './flameClient'
import { faceOval, type FacePhoto } from './facePhoto'

const atlasSize = 3072
const tileSize = 30
const padding = 3
const stride = tileSize - 2 * padding
const columns = Math.floor(atlasSize / tileSize)
const eyeContours = [
  [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
  [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
]
const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value))
const smooth = (value: number) => value * value * (3 - 2 * value)

function imageRegistration(photo: FacePhoto, anchors: [number, number][], indices: number[]) {
  const width = 128
  const aspect = photo.canvas.height / photo.canvas.width
  const height = Math.round(width * aspect)
  const { points } = photo
  const eyeWidth = Math.hypot(points[33].x - points[263].x, (points[33].y - points[263].y) * aspect)
  const radius = eyeWidth * 0.20
  const dx = new Float32Array(width * height)
  const dy = new Float32Array(width * height)
  const weights = new Float32Array(width * height)
  for (const [i, [x, y]] of anchors.entries()) {
    const point = points[indices[i]]
    const ex = point.x - x
    const ey = point.y - y
    const error = Math.hypot(ex, ey * aspect)
    if (error > eyeWidth * 0.09) continue
    for (let row = Math.max(0, Math.floor((y - radius / aspect) * height));
      row < Math.min(height, Math.ceil((y + radius / aspect) * height) + 1); row++) {
      for (let col = Math.max(0, Math.floor((x - radius) * width));
        col < Math.min(width, Math.ceil((x + radius) * width) + 1); col++) {
        const distance = Math.hypot(col / width - x, (row / height - y) * aspect)
        if (distance >= radius) continue
        const weight = (1 - (distance / radius) ** 2) ** 4 / (1 + 5 * error / eyeWidth)
        const index = row * width + col
        dx[index] += ex * weight
        dy[index] += ey * weight
        weights[index] += weight
      }
    }
  }
  for (let i = 0; i < weights.length; i++) {
    const denominator = Math.max(weights[i], 0.26)
    dx[i] /= denominator
    dy[i] /= denominator
  }
  return { dx, dy, width, height }
}

function viewIncidence(projected: FaceLandmark[], triangles: number[], aspect: number, focal: number) {
  // Recover the expressed surface in the camera frame for perspective view angles.
  const cameraMesh = new BufferGeometry()
  const positions = new Float32BufferAttribute(projected.flatMap(([x, y, depth]) =>
    [(x - 0.5) * depth / focal, (0.5 - y) * depth * aspect / focal, -depth],
  ), 3)
  cameraMesh.setAttribute('position', positions)
  cameraMesh.setIndex(triangles)
  cameraMesh.computeVertexNormals()
  const normals = cameraMesh.getAttribute('normal')
  const cosines = Float32Array.from(projected, (_, i) => {
    const x = positions.getX(i)
    const y = positions.getY(i)
    const z = positions.getZ(i)
    return Math.max(0, -(normals.getX(i) * x + normals.getY(i) * y + normals.getZ(i) * z) / Math.hypot(x, y, z))
  })
  cameraMesh.dispose()
  return cosines
}

function createMask(photo: FacePhoto, contours: readonly number[][], feather: number) {
  const mask = document.createElement('canvas')
  mask.width = photo.canvas.width
  mask.height = photo.canvas.height
  const ctx = mask.getContext('2d')!
  ctx.filter = `blur(${feather}px)`
  for (const contour of contours) {
    ctx.beginPath()
    contour.forEach((index, i) => {
      const { x, y } = photo.points[index]
      if (i) ctx.lineTo(x * mask.width, y * mask.height)
      else ctx.moveTo(x * mask.width, y * mask.height)
    })
    ctx.closePath()
    ctx.fill()
  }
  return ctx.getImageData(0, 0, mask.width, mask.height).data
}

function depthBuffer(projected: FaceLandmark[], triangles: number[], width: number, height: number) {
  const depth = new Float32Array(width * height).fill(Infinity)
  const points = projected.map(([x, y, z]) => [x * (width - 1), y * (height - 1), 1 / z])
  for (let i = 0; i < triangles.length; i += 3) {
    const [ax, ay, az] = points[triangles[i]]
    const [bx, by, bz] = points[triangles[i + 1]]
    const [cx, cy, cz] = points[triangles[i + 2]]
    const determinant = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    // For an outward face in the Y-down raster the signed area is negative.
    if (determinant >= -0.00001) continue
    const minX = Math.max(0, Math.floor(Math.min(ax, bx, cx)))
    const minY = Math.max(0, Math.floor(Math.min(ay, by, cy)))
    const maxX = Math.min(width - 1, Math.ceil(Math.max(ax, bx, cx)))
    const maxY = Math.min(height - 1, Math.ceil(Math.max(ay, by, cy)))
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const a = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / determinant
        const b = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / determinant
        const c = 1 - a - b
        if (Math.min(a, b, c) < -1e-6) continue
        const z = 1 / (a * az + b * bz + c * cz)
        const d = y * width + x
        if (z < depth[d]) depth[d] = z
      }
    }
  }
  return depth
}

function prepareView(photo: FacePhoto, fit: FlameFit, view: number) {
  const { width, height } = photo.canvas
  const projected = fit.views[view]
  const pixels = photo.canvas.getContext('2d')!.getImageData(0, 0, width, height).data
  const downsample = Math.min(1, 640 / Math.max(width, height))
  const depthWidth = Math.max(2, Math.round(width * downsample))
  const depthHeight = Math.max(2, Math.round(height * downsample))
  const skin = [9, 108, 337, 50, 280, 205, 425].map((index) => {
    const { x, y } = photo.points[index]
    const px = clamp(Math.round(x * (width - 1)), 0, width - 1)
    const py = clamp(Math.round(y * (height - 1)), 0, height - 1)
    const offset = (py * width + px) * 4
    return [pixels[offset], pixels[offset + 1], pixels[offset + 2]]
  })
  const tone = [0, 1, 2].map((channel) => skin.map((p) => p[channel]).sort((a, b) => a - b)[3])
  const browHeight = (photo.points[70].y + photo.points[300].y) * 0.5
  return {
    pixels, width, height, tone, projected, depthWidth, depthHeight,
    foreheadCutoff: browHeight * 0.77 + photo.points[10].y * 0.23,
    depth: depthBuffer(projected, fit.triangles, depthWidth, depthHeight),
    cosines: viewIncidence(projected, fit.triangles, height / width, fit.metrics.focal[view]),
    registration: imageRegistration(photo, fit.anchorUV[view], fit.sourceIndices),
    mask: createMask(photo, [faceOval], Math.max(4, Math.round(photo.faceHeight * 0.043))),
    eyeMask: createMask(photo, eyeContours, 1),
  }
}

type TextureSource = ReturnType<typeof prepareView>

function observeTexel(view: TextureSource, x: number, y: number, z: number, fallbackLight: number) {
  if (x < 0 || x > 1 || y < 0 || y > 1) return undefined
  const dx = Math.round(x * (view.depthWidth - 1))
  const dy = Math.round(y * (view.depthHeight - 1))
  const visible = view.depth[dy * view.depthWidth + dx]
  if (!Number.isFinite(visible) || z - visible > 0.0045) return undefined
  // Registration corrects sampling, while visibility always uses the actual camera projection.
  const field = view.registration
  const rx = clamp(x * field.width, 0, field.width - 1.001)
  const ry = clamp(y * field.height, 0, field.height - 1.001)
  const ix = Math.floor(rx), iy = Math.floor(ry)
  const grid = iy * field.width + ix
  const bilinear = (offsets: Float32Array) => {
    const top = offsets[grid] * (1 - rx + ix) + offsets[grid + 1] * (rx - ix)
    const bottom = offsets[grid + field.width] * (1 - rx + ix) + offsets[grid + field.width + 1] * (rx - ix)
    return top * (1 - ry + iy) + bottom * (ry - iy)
  }
  x += bilinear(field.dx)
  y += bilinear(field.dy)
  if (x < 0 || x > 1 || y < 0 || y > 1) return undefined
  const fx = x * (view.width - 1)
  const fy = y * (view.height - 1)
  const x0 = Math.floor(fx)
  const y0 = Math.floor(fy)
  const offset = (y0 * view.width + x0) * 4
  const alpha = (Math.round(fy) * view.width + Math.round(fx)) * 4 + 3
  let confidence = view.mask[alpha] / 255 * (1 - view.eyeMask[alpha] / 255) ** 3
  if (confidence <= 0.01) return undefined
  const xStep = x0 < view.width - 1 ? 4 : 0
  const yStep = y0 < view.height - 1 ? view.width * 4 : 0
  const blendX = fx - x0
  const blendY = fy - y0
  const { pixels } = view
  const sample = (channel: number) => {
    const base = offset + channel
    const top = pixels[base] * (1 - blendX) + pixels[base + xStep] * blendX
    const bottom = pixels[base + yStep] * (1 - blendX) + pixels[base + xStep + yStep] * blendX
    return top * (1 - blendY) + bottom * blendY
  }
  const r = sample(0)
  const g = sample(1)
  const b = sample(2)
  // Reject hair near the perimeter and above the brows with a continuous confidence ramp.
  const forehead = smooth(clamp((view.foreheadCutoff - y) / 0.05 + 0.5, 0, 1))
  const colorConfidence = smooth(clamp((1 - confidence) / 0.35 + forehead, 0, 1))
  const light = 0.213 * r + 0.715 * g + 0.072 * b
  const skin = clamp((light + 6) / Math.max(fallbackLight * (0.79 + 0.11 * forehead), 1), 0, 1)
  confidence *= 1 - colorConfidence * (1 - skin ** 3)
  return { r, g, b, confidence: confidence * clamp((0.0045 - z + visible) / 0.0032, 0, 1) }
}

export async function bakeFlameTexture(geometry: BufferGeometry, fit: FlameFit, photos: readonly FacePhoto[], signal: AbortSignal) {
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = atlasSize
  const ctx = canvas.getContext('2d')!
  const image = ctx.createImageData(atlasSize, atlasSize)
  const indices = Array.from(geometry.getIndex()!.array)
  const colors = geometry.getAttribute('color')
  const positions = geometry.getAttribute('position')
  const sources = photos.map((photo, i) => prepareView(photo, fit, i))
  const gains = sources.map(({ tone }) => tone.map((value, channel) => clamp(sources[0].tone[channel] / Math.max(30, value), 0.76, 1.27)))
  const projectedCount = fit.positions.length
  const textureCoordinates = new Float32Array(indices.length * 2)
  const color = new Color()
  const fallback = Array.from({ length: colors.count }, (_, i) =>
    color.fromBufferAttribute(colors, i).convertLinearToSRGB().toArray().map((value) => value * 255),
  )
  if (indices.length / 3 > columns * columns) throw new Error('FLAME doku atlası model için yetersiz.')

  for (let i = 0; i < indices.length; i += 3) {
    const triangle = i / 3
    if (triangle % 192 === 0) {
      await new Promise<void>((resolve) => setTimeout(resolve, 0))
      signal.throwIfAborted()
    }
    const [a, b, c] = indices.slice(i, i + 3)
    const left = (triangle % columns) * tileSize
    const top = Math.floor(triangle / columns) * tileSize
    const x = left + padding
    const y = top + padding
    textureCoordinates.set([x / atlasSize, 1 - y / atlasSize,
      (x + stride) / atlasSize, 1 - y / atlasSize, x / atlasSize, 1 - (y + stride) / atlasSize], i * 2)
    const eye = Math.min(a, b, c) >= 3931 && Math.max(a, b, c) < projectedCount
    const centerX = (positions.getX(a) + positions.getX(b) + positions.getX(c)) / 3
    const centerY = (positions.getY(a) + positions.getY(b) + positions.getY(c)) / 3
    const upperFace = smooth(clamp((centerY - 0.003) / 0.035, 0, 1))
    const frontWeight = 1 + 3.2 * (1 - clamp((Math.abs(centerX) - 0.033) / 0.040, 0, 1)) * (1 + 0.8 * upperFace)
    // Keep the photo's iris off the skin and retain the FLAME eye spheres with the sampled iris tone.
    const candidates = !eye && Math.max(a, b, c) < projectedCount ? sources.flatMap((source, view) => {
      const [pa, pb, pc] = [source.projected[a], source.projected[b], source.projected[c]]
      const signedArea = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
      if (signedArea >= -1e-8) return []
      return [{ source, pa, pb, pc, gain: gains[view], cos: source.cosines, preference: view === 0 ? frontWeight : 1 }]
    }) : []
    const [ca, cb, cc] = [fallback[a], fallback[b], fallback[c]]

    for (let row = 0; row < tileSize; row++) {
      for (let col = 0; col < tileSize; col++) {
        // Pad each island with its nearest edge color to keep texture filtering continuous.
        const bx = clamp((col + 0.5 - padding) / stride, 0, 1)
        const cy = clamp((row + 0.5 - padding) / stride, 0, 1)
        const scale = Math.max(1, bx + cy)
        const wb = bx / scale
        const wc = cy / scale
        const wa = 1 - wb - wc
        const baseR = wa * ca[0] + wb * cb[0] + wc * cc[0]
        const baseG = wa * ca[1] + wb * cb[1] + wc * cc[1]
        const baseB = wa * ca[2] + wb * cb[2] + wc * cc[2]
        let r = 0
        let g = 0
        let blue = 0
        let total = 0
        for (const { source, pa, pb, pc, gain, cos, preference } of candidates) {
          const facing = wa * cos[a] + wb * cos[b] + wc * cos[c]
          if (facing < 0.13) continue
          const da = wa * pa[2]
          const db = wb * pb[2]
          const dc = wc * pc[2]
          const z = da + db + dc
          const px = (da * pa[0] + db * pb[0] + dc * pc[0]) / z
          const py = (da * pa[1] + db * pb[1] + dc * pc[1]) / z
          const sample = observeTexel(source, px, py, z, 0.213 * baseR + 0.715 * baseG + 0.072 * baseB)
          if (!sample) continue
          const weight = facing ** 5 * preference * sample.confidence
          r += sample.r * gain[0] * weight
          g += sample.g * gain[1] * weight
          blue += sample.b * gain[2] * weight
          total += weight
        }
        const base = Math.max(0, 0.36 - total)
        const denominator = total + base
        const pixel = ((top + row) * atlasSize + left + col) * 4
        image.data[pixel] = (r + baseR * base) / denominator
        image.data[pixel + 1] = (g + baseG * base) / denominator
        image.data[pixel + 2] = (blue + baseB * base) / denominator
        image.data[pixel + 3] = 255
      }
    }
  }

  ctx.putImageData(image, 0, 0)
  const surface = geometry.toNonIndexed()
  surface.deleteAttribute('color')
  surface.setAttribute('uv', new Float32BufferAttribute(textureCoordinates, 2))
  const texture = new CanvasTexture(canvas)
  texture.colorSpace = SRGBColorSpace
  // A global mip chain would average unrelated UV islands once their padding shrinks to a texel.
  texture.minFilter = LinearFilter
  texture.generateMipmaps = false
  return { geometry: surface, texture }
}
