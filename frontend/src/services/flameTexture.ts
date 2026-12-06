import { BufferGeometry, CanvasTexture, Color, Float32BufferAttribute, LinearFilter, SRGBColorSpace, Triangle, Vector3 } from 'three'
import type { FaceLandmark } from '../types/reconstruction'
import { hasEditingGeometry, type FlameFit } from './flameClient'
import { faceOval, type FacePhoto } from './facePhoto'
import { segmentFacePhoto, selfieClass, type FaceSegmentation } from './faceSegmentation'
import { colorHead } from './headMaterials'

const atlasSize = 3072
const tileSize = 30
const padding = 3
const stride = tileSize - 2 * padding
const columns = Math.floor(atlasSize / tileSize)
const eyeContours = [
  [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
  [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
]
const detailContours = [
  [46, 53, 52, 65, 55, 107, 66, 105, 63, 70],
  [276, 283, 282, 295, 285, 336, 296, 334, 293, 300],
  [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91],
  [168, 122, 196, 51, 45, 220, 115, 48, 64, 98, 2, 327, 294, 278, 344, 440, 275, 281, 419, 351],
  ...eyeContours,
]
const browContours = detailContours.slice(0, 2)
const clamp = (value: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, value))
const smooth = (value: number) => value * value * (3 - 2 * value)
const ramp = (value: number, lo: number, hi: number) => smooth(clamp((value - lo) / (hi - lo), 0, 1))
const luma = (r: number, g: number, b: number) => .2126 * r + .7152 * g + .0722 * b

function imageRegistration(photo: FacePhoto, anchors: [number, number][], indices: number[], visible?: (i: number) => boolean) {
  const width = 128
  const aspect = photo.canvas.height / photo.canvas.width
  const height = Math.round(width * aspect)
  const { points } = photo
  // At 90° the interocular span collapses in projection. Use the height
  // of the visible face to bound the local image warp in a profile.
  const eyeWidth = visible ? .43 * photo.faceHeight / photo.canvas.width
    : Math.hypot(points[33].x - points[263].x, (points[33].y - points[263].y) * aspect)
  const radius = eyeWidth * 0.20
  const dx = new Float32Array(width * height)
  const dy = new Float32Array(width * height)
  const weights = new Float32Array(width * height)
  for (const [i, [x, y]] of anchors.entries()) {
    if (visible && !visible(i)) continue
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

function createMask(photo: FacePhoto, contours: readonly number[][], width: number, height: number, feather: number) {
  const mask = document.createElement('canvas')
  mask.width = width
  mask.height = height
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

function maskDistances(width: number, height: number, target: (i: number) => boolean) {
  const distance = Float32Array.from({ length: width * height }, (_, i) => target(i) ? 0 : 12)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x
      if (x > 0) distance[i] = Math.min(distance[i], distance[i - 1] + 1)
      if (y > 0) distance[i] = Math.min(distance[i], distance[i - width] + 1)
    }
  }
  for (let y = height - 1; y >= 0; y--) {
    for (let x = width - 1; x >= 0; x--) {
      const i = y * width + x
      if (x < width - 1) distance[i] = Math.min(distance[i], distance[i + 1] + 1)
      if (y < height - 1) distance[i] = Math.min(distance[i], distance[i + width] + 1)
    }
  }
  return distance
}

function imageWeights(photo: FacePhoto, segmentation: FaceSegmentation) {
  const { width, height, confidence, categories } = segmentation
  const [background, hair, body, face, clothing, other] = confidence
  const oval = createMask(photo, [faceOval], width, height, Math.max(3, photo.faceHeight / photo.canvas.height * height * 0.060))
  const eyes = createMask(photo, eyeContours, width, height, 0.85)
  const details = createMask(photo, detailContours, width, height, 1.8)
  const brows = createMask(photo, browContours, width, height, 1.3)
  const edgeDistances = maskDistances(width, height, i => categories[i] !== selfieClass.face)
  const hairDistances = maskDistances(width, height, i => categories[i] === selfieClass.hair || hair[i] > .48)
  const skin = new Float32Array(width * height)
  const detail = new Uint8ClampedArray(width * height)
  const eyebrow = new Uint8ClampedArray(width * height)
  const fringe = new Uint8ClampedArray(width * height)
  const xs = faceOval.map((index) => photo.points[index].x)
  const left = Math.min(...xs), right = Math.max(...xs)
  const faceWidth = right - left
  const faceHeight = photo.faceHeight / photo.canvas.height
  const brow = (photo.points[70].y + photo.points[300].y) * 0.5
  for (let y = 0; y < height; y++) {
    const v = (y + 0.5) / height
    const forehead = ramp(v, brow - faceHeight * 0.63, brow - faceHeight * 0.37)
    for (let x = 0; x < width; x++) {
      const i = y * width + x
      if (categories[i] !== selfieClass.face) continue
      const u = (x + 0.5) / width
      const lateral = ramp(u, left - 0.24 * faceWidth, left - 0.06 * faceWidth)
        * (1 - ramp(u, right + 0.06 * faceWidth, right + 0.24 * faceWidth))
      const occluder = Math.max(background[i], hair[i], body[i], clothing[i], other[i])
      const detailAlpha = details[i * 4 + 3] / 255
      const faceArea = lateral * forehead * ramp(oval[i * 4 + 3] / 255, 0.07, 0.87 - 0.15 * detailAlpha)
      const probability = face[i]
      const margin = probability - occluder
      // Allow moderately confident facial features, but never override a non-skin class.
      const semantic = ramp(probability, 0.44 - 0.07 * detailAlpha, 0.91) * ramp(margin, 0.04, 0.51)
      const eyeExclusion = (1 - eyes[i * 4 + 3] / 255) ** 3
      const boundary = ramp(edgeDistances[i], 0, 12 - 8 * detailAlpha)
      const temple = ramp(Math.abs(u - (left + right) * .5) / faceWidth, .24, .43)
        * ramp(v, brow - .39 * faceHeight, brow - .20 * faceHeight)
        * (1 - ramp(v, brow + .19 * faceHeight, brow + .37 * faceHeight))
      const nearHair = temple * (1 - ramp(hairDistances[i], 1, 10))
      skin[i] = semantic * faceArea * eyeExclusion * boundary
      detail[i] = details[i * 4 + 3]
      eyebrow[i] = brows[i * 4 + 3]
      fringe[i] = Math.round(255 * nearHair)
    }
  }
  return { width, height, skin, detail, eyebrow, fringe }
}

type ImageSource = {
  pixels: Uint8ClampedArray
  width: number
  height: number
  imageWeights: ReturnType<typeof imageWeights>
}

function lowFrequencySkin(source: ImageSource, faceHeight: number) {
  const mask = source.imageWeights
  const input = document.createElement('canvas')
  input.width = mask.width
  input.height = mask.height
  const context = input.getContext('2d')!
  const image = context.createImageData(mask.width, mask.height)
  for (let y = 0; y < mask.height; y++) {
    for (let x = 0; x < mask.width; x++) {
      const i = y * mask.width + x
      const px = Math.floor((x + 0.5) * source.width / mask.width)
      const py = Math.floor((y + 0.5) * source.height / mask.height)
      const offset = (py * source.width + px) * 4
      image.data.set(source.pixels.subarray(offset, offset + 3), i * 4)
      image.data[i * 4 + 3] = 255 * mask.skin[i]
    }
  }
  context.putImageData(image, 0, 0)
  const blurred = document.createElement('canvas')
  blurred.width = mask.width
  blurred.height = mask.height
  const filtered = blurred.getContext('2d')!
  filtered.filter = `blur(${Math.max(4, faceHeight / source.height * mask.height * 0.055)}px)`
  filtered.drawImage(input, 0, 0)
  return filtered.getImageData(0, 0, mask.width, mask.height).data
}

function maskIndex(source: ImageSource, x: number, y: number) {
  const mask = source.imageWeights
  return Math.floor((y + 0.5) * mask.height / source.height) * mask.width
    + Math.floor((x + 0.5) * mask.width / source.width)
}

function sampleSkin(source: ImageSource, x: number, y: number) {
  const { width, height, pixels, imageWeights: mask } = source
  // The camera and masks both use normalized image-edge coordinates with a top-left origin.
  const fx = clamp(x * width - 0.5, 0, width - 1)
  const fy = clamp(y * height - 0.5, 0, height - 1)
  const x0 = Math.floor(fx), y0 = Math.floor(fy)
  const x1 = Math.min(x0 + 1, width - 1), y1 = Math.min(y0 + 1, height - 1)
  const tx = fx - x0, ty = fy - y0
  const i00 = maskIndex(source, x0, y0), i01 = maskIndex(source, x1, y0)
  const i10 = maskIndex(source, x0, y1), i11 = maskIndex(source, x1, y1)
  const w00 = (1 - tx) * (1 - ty) * mask.skin[i00], w01 = tx * (1 - ty) * mask.skin[i01]
  const w10 = (1 - tx) * ty * mask.skin[i10], w11 = tx * ty * mask.skin[i11]
  const confidence = w00 + w01 + w10 + w11
  if (confidence <= 0.015) return undefined
  const p00 = (y0 * width + x0) * 4, p01 = (y0 * width + x1) * 4
  const p10 = (y1 * width + x0) * 4, p11 = (y1 * width + x1) * 4
  const sample = (c: number) =>
    (w00 * pixels[p00 + c] + w01 * pixels[p01 + c] + w10 * pixels[p10 + c] + w11 * pixels[p11 + c]) / confidence
  const detail = (w00 * mask.detail[i00] + w01 * mask.detail[i01] + w10 * mask.detail[i10] + w11 * mask.detail[i11])
    / (255 * confidence)
  const maskPixel = maskIndex(source, Math.round(fx), Math.round(fy))
  return { r: sample(0), g: sample(1), b: sample(2), confidence, detail, maskPixel,
    eyebrow: mask.eyebrow[maskPixel] / 255, fringe: mask.fringe[maskPixel] / 255 }
}

const median = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)]

function skinPalette(source: ImageSource, photo: FacePhoto) {
  const samples = []
  const gradients: number[] = []
  const radius = photo.faceHeight * 0.022
  for (const index of [9, 108, 337, 50, 280, 205, 425, 36, 266, 187, 411]) {
    const point = photo.points[index]
    for (const dx of [-radius, 0, radius]) {
      for (const dy of [-radius, 0, radius]) {
        const x = point.x + dx / source.width
        const y = point.y + dy / source.height
        const center = sampleSkin(source, x, y)
        if (!center || center.confidence < 0.58 || center.detail > 0.2) continue
        samples.push(center)
        const adjacent = sampleSkin(source, x + 3 / source.width, y)
        if (adjacent && adjacent.confidence > 0.58) {
          const luminance = (c: typeof center) => 0.213 * c.r + 0.715 * c.g + 0.072 * c.b
          gradients.push(Math.abs(luminance(center) - luminance(adjacent)) / Math.max(12, luminance(center)))
        }
      }
    }
  }
  const tone = samples.length >= 6
    ? [median(samples.map(({ r }) => r)), median(samples.map(({ g }) => g)), median(samples.map(({ b }) => b))]
    : undefined
  const sharpness = gradients.length >= 6 ? ramp(median(gradients), 0.012, 0.055) : 0.5
  const quality = (0.72 + 0.28 * ramp(photo.faceHeight, 150, 550)) * (0.8 + 0.2 * sharpness)
  return { tone, quality }
}

function prepareView(photo: FacePhoto, fit: FlameFit, view: number, segmentation: FaceSegmentation) {
  const { width, height } = photo.canvas
  const projected = fit.views[view]
  const pixels = photo.canvas.getContext('2d')!.getImageData(0, 0, width, height).data
  const downsample = Math.min(1, 640 / Math.max(width, height))
  const depthWidth = Math.max(2, Math.round(width * downsample))
  const depthHeight = Math.max(2, Math.round(height * downsample))
  const source = { pixels, width, height, imageWeights: imageWeights(photo, segmentation) }
  const depth = depthBuffer(projected, fit.triangles, depthWidth, depthHeight)
  const editing = view >= 3 && hasEditingGeometry(fit) ? fit.editing : undefined
  const visibleAnchor = view < 3 ? undefined : (i: number) => {
    if (fit.landmarks[i][0] * photo.yaw * Math.PI / 180 >= .006) return false
    const [u, v] = fit.anchorUV[view][i]
    if (u < 0 || u > 1 || v < 0 || v > 1) return false
    if (!editing) return true
    const anchorDepth = editing.anchorVertices[i].reduce(
      (result, vertex, k) => result + projected[vertex][2] * editing.anchorWeights[i][k], 0,
    )
    const visibleDepth = depth[Math.round(v * (depthHeight - 1)) * depthWidth + Math.round(u * (depthWidth - 1))]
    return Number.isFinite(visibleDepth) && anchorDepth <= visibleDepth + .0045
  }
  return {
    ...source, ...skinPalette(source, photo), projected, depthWidth, depthHeight,
    lowFrequencySkin: lowFrequencySkin(source, photo.faceHeight),
    depth,
    cosines: viewIncidence(projected, fit.triangles, height / width, fit.metrics.focal[view]),
    registration: imageRegistration(photo, fit.anchorUV[view], fit.sourceIndices, visibleAnchor),
  }
}

type TextureSource = ReturnType<typeof prepareView>

function observeTexel(view: TextureSource, x: number, y: number, z: number) {
  if (x < 0 || x > 1 || y < 0 || y > 1) return undefined
  const dx = Math.round(x * (view.depthWidth - 1))
  const dy = Math.round(y * (view.depthHeight - 1))
  const visible = view.depth[dy * view.depthWidth + dx]
  if (!Number.isFinite(visible) || z - visible > 0.0045) return undefined
  // Visibility uses the FLAME camera. The same registered point samples image and segmentation.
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
  const sample = sampleSkin(view, x, y)
  if (!sample) return undefined
  sample.confidence *= ramp(0.0045 - z + visible, 0, 0.0032)
  return sample
}

function exposureGains(sources: TextureSource[]) {
  // Compare the same visible, well-segmented FLAME vertices across photos.
  function compare(a: number, b: number) {
    const samples: number[][] = [[], [], []]
    for (let vertex = 0; vertex < 3931; vertex += 2) {
      if (Math.min(sources[a].cosines[vertex], sources[b].cosines[vertex]) < 0.48) continue
      const first = observeTexel(sources[a], ...sources[a].projected[vertex])
      const second = observeTexel(sources[b], ...sources[b].projected[vertex])
      if (!first || !second || Math.min(first.confidence, second.confidence) < 0.60
        || Math.max(first.detail, second.detail) > 0.15) continue
      const one = [first.r, first.g, first.b], two = [second.r, second.g, second.b]
      if (Math.min(...one, ...two) < 8 || Math.max(...one, ...two) > 248) continue
      for (let channel = 0; channel < 3; channel++) samples[channel].push(Math.log(one[channel] / two[channel]))
    }
    const count = samples[0].length
    return { weight: count >= 24 ? Math.min(count, 240) / 240 : 0, ratios: samples.map((channel) => median(channel) ?? 0) }
  }
  const pairs = [[0, 1], [0, 2], [1, 2]].map(([a, b]) => compare(a, b))
  const [ab, ac, bc] = pairs
  // Anchor exposure to the front. A small identity prior keeps disconnected views neutral.
  const e = ab.weight + bc.weight + 0.08, f = ac.weight + bc.weight + 0.08
  const det = e * f - bc.weight ** 2
  const gains = [[1, 1, 1], [], []]
  for (let channel = 0; channel < 3; channel++) {
    const b = ab.weight * ab.ratios[channel] - bc.weight * bc.ratios[channel]
    const c = ac.weight * ac.ratios[channel] + bc.weight * bc.ratios[channel]
    gains[1].push(clamp(Math.exp((f * b + bc.weight * c) / det), 0.85, 1.17))
    gains[2].push(clamp(Math.exp((e * c + bc.weight * b) / det), 0.85, 1.17))
  }
  for (let profile = 3; profile < sources.length; profile++) {
    const overlap = [0, 1, 2].map((view) => compare(view, profile))
    const total = overlap.reduce((sum, pair) => sum + pair.weight, 0)
    gains.push([0, 1, 2].map(channel => {
      const correction = overlap.reduce((sum, pair, view) =>
        sum + pair.weight * (pair.ratios[channel] + Math.log(gains[view][channel])), 0)
      return clamp(Math.exp(correction / (total + .08)), .85, 1.17)
    }))
  }
  return gains
}

function extendSkinTone(
  indices: number[], fallback: number[][], sources: TextureSource[], gains: number[][],
  skinTone: number[], skinVertexCount: number,
) {
  const neighbors = Array.from({ length: skinVertexCount }, () => new Set<number>())
  for (let i = 0; i < indices.length; i += 3) {
    const [a, b, c] = indices.slice(i, i + 3)
    if (Math.max(a, b, c) >= skinVertexCount) continue
    neighbors[a].add(b).add(c)
    neighbors[b].add(c).add(a)
    neighbors[c].add(a).add(b)
  }

  const anchors = Array.from({ length: skinVertexCount }, (_, vertex) => {
    const color = [0, 0, 0]
    let weight = 0
    for (const [view, source] of sources.entries()) {
      const facing = source.cosines[vertex]
      if (facing < 0.37) continue
      const sample = observeTexel(source, ...source.projected[vertex])
      if (!sample || sample.detail > 0.14 || sample.confidence < 0.30) continue
      const strength = facing ** 2 * source.quality * sample.confidence
      const rgb = [sample.r, sample.g, sample.b]
      for (let channel = 0; channel < 3; channel++) {
        const tone = skinTone[channel]
        color[channel] += clamp(rgb[channel] * gains[view][channel] - tone, -tone * 0.18, tone * 0.15) * strength
      }
      weight += strength
    }
    return { color, weight }
  })

  // Diffuse only the estimated base tone. Texture samples retain their original spatial detail.
  let offsets = anchors.map(({ color }) => new Float32Array(color))
  for (let iteration = 0; iteration < 14; iteration++) {
    offsets = offsets.map((_, vertex) => {
      const { color: anchor, weight } = anchors[vertex]
      const oneRing = neighbors[vertex]
      const color = new Float32Array(anchor.map((value) => value * 0.65))
      for (const neighbor of oneRing) {
        for (let channel = 0; channel < 3; channel++) color[channel] += offsets[neighbor][channel] / oneRing.size
      }
      for (let channel = 0; channel < 3; channel++) color[channel] /= 1.07 + 0.65 * weight
      return color
    })
  }
  for (const [vertex, offset] of offsets.entries()) {
    for (let channel = 0; channel < 3; channel++) fallback[vertex][channel] += offset[channel]
  }
}

export async function bakeFlameTexture(
  geometry: BufferGeometry, mouthRange: readonly [number, number] | undefined,
  fit: FlameFit, photos: readonly FacePhoto[], signal: AbortSignal,
) {
  const sources: TextureSource[] = []
  for (const [i, photo] of photos.entries()) {
    await new Promise<void>((resolve) => setTimeout(resolve, 0))
    const masks = await segmentFacePhoto(photo, signal)
    sources.push(prepareView(photo, fit, i, masks))
  }
  const gains = exposureGains(sources)
  const tones = sources.flatMap(({ tone }, view) => tone ? [tone.map((value, channel) => value * gains[view][channel])] : [])
  if (!tones.length) throw new Error('Fotoğraflarda yeterli görünür cilt dokusu bulunamadı. Yüzünüzü ve boynunuzu açıkta bırakan fotoğraflar yükleyin.')
  const skinTone = [0, 1, 2].map((channel) => median(tones.map((tone) => tone[channel])))
  colorHead(geometry, fit.landmarks, fit.sourceIndices, photos[0], true, mouthRange, skinTone)

  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = atlasSize
  const ctx = canvas.getContext('2d')!
  const image = ctx.createImageData(atlasSize, atlasSize)
  const indices = Array.from(geometry.getIndex()!.array)
  const colors = geometry.getAttribute('color')
  const positions = geometry.getAttribute('position')
  const browTails = [70, 300].map(id => fit.landmarks[fit.sourceIndices.indexOf(id)]).sort((a, b) => a[0] - b[0])
  const browCenterX = (browTails[0][0] + browTails[1][0]) * .5
  const temple = Float32Array.from({ length: positions.count }, (_, i) => {
    if (i >= 3931) return 0
    const x = positions.getX(i), y = positions.getY(i)
    const side = x < browCenterX ? -1 : 1
    const tail = browTails[side < 0 ? 0 : 1]
    const lateral = (x - tail[0]) * side
    const height = y - tail[1]
    // Preserve the actual eyebrows. Only reject displaced eyebrow detail
    // farther out on the temples or above the fitted outer brow.
    const aroundBrow = Math.max(ramp(lateral, .004, .021),
      ramp(height, .010, .025) * ramp(lateral, -.024, .002))
    return aroundBrow * ramp(height, -.055, -.035) * (1 - ramp(height, .039, .056))
  })
  const projectedCount = fit.positions.length
  const textureCoordinates = new Float32Array(indices.length * 2)
  const color = new Color()
  const fallback = Array.from({ length: colors.count }, (_, i) =>
    color.fromBufferAttribute(colors, i).convertLinearToSRGB().toArray().map((value) => value * 255),
  )
  extendSkinTone(indices, fallback, sources, gains, skinTone, 3931)
  if (indices.length / 3 > columns * columns) throw new Error('FLAME doku atlası model için yetersiz.')
  const contribution = sources.map(() => 0)
  const weights = new Float64Array(sources.length)
  const strengths = new Float64Array(sources.length)
  const templeColors = new Float64Array(sources.length * 3)
  const surfaceTriangle = new Triangle(new Vector3(), new Vector3(), new Vector3())
  let totalAreaSamples = 0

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
    surfaceTriangle.a.fromBufferAttribute(positions, a)
    surfaceTriangle.b.fromBufferAttribute(positions, b)
    surfaceTriangle.c.fromBufferAttribute(positions, c)
    const area = surfaceTriangle.getArea()
    // Keep the photo's iris off the skin and retain the FLAME eye spheres with the sampled iris tone.
    const candidates = !eye && Math.max(a, b, c) < projectedCount ? sources.flatMap((source, view) => {
      const [pa, pb, pc] = [source.projected[a], source.projected[b], source.projected[c]]
      const signedArea = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
      if (signedArea >= -1e-8) return []
      return [{ source, view, pa, pb, pc, gain: gains[view], cos: source.cosines }]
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
        const templeRegion = wa * temple[a] + wb * temple[b] + wc * temple[c]
        let r = 0
        let g = 0
        let blue = 0
        let total = 0
        let support = 0
        let cleanTempleLight = 0
        const templeSkinLight = templeRegion > .035 ? luma(baseR, baseG, baseB) : 0
        weights.fill(0)
        for (const { source, view, pa, pb, pc, gain, cos } of candidates) {
          const facing = wa * cos[a] + wb * cos[b] + wc * cos[c]
          if (facing <= 0.16) continue
          const da = wa * pa[2]
          const db = wb * pb[2]
          const dc = wc * pc[2]
          const z = da + db + dc
          const px = (da * pa[0] + db * pb[0] + dc * pc[0]) / z
          const py = (da * pa[1] + db * pb[1] + dc * pc[1]) / z
          const sample = observeTexel(source, px, py, z)
          if (!sample) continue
          const visibility = ramp(facing, 0.16, 0.56)
          const seam = templeRegion * sample.fringe * (1 - sample.detail)
          const eyebrowSpill = .96 * templeRegion * sample.eyebrow
          const light = source.lowFrequencySkin
          const offset = sample.maskPixel * 4
          let templeShadow = 0, localIllumination = 0
          if (templeSkinLight > 0 && light[offset + 3] >= 12) {
            const skinLight = luma(light[offset] * gain[0], light[offset + 1] * gain[1], light[offset + 2] * gain[2])
            const observedLight = luma(sample.r * gain[0], sample.g * gain[1], sample.b * gain[2])
            const reference = clamp(skinLight, .86 * templeSkinLight, 1.08 * templeSkinLight)
            const tissue = templeRegion * (1 - sample.detail)
            // A narrow, high-contrast edge beside a broad photometric
            // shadow is poor evidence where the photo meets unobserved skin.
            templeShadow = tissue * (.68 + .32 * sample.fringe)
              * ramp((reference - observedLight) / templeSkinLight, .18, .46)
            localIllumination = tissue * ramp((templeSkinLight - skinLight) / templeSkinLight, .075, .27)
          }
          const strength = visibility * sample.confidence * source.quality
            * (1 - .77 * seam) * (1 - eyebrowSpill) * (1 - .75 * templeShadow)
          const preference = view === 0 ? 1.55 + 0.7 * sample.detail : view < 3 ? 1 : 0.65
          const weight = strength * facing ** (2.6 + 2 * sample.detail) * preference
          // Correct broad photo shadows where observed texture meets the estimated skin tone.
          // Apply the offset to unfiltered colors so pores, freckles and small features remain.
          const colorMatch = Math.min(1, (0.94 - 0.49 * ramp(strength, 0.28, 0.90)) * (1 - 0.85 * sample.detail)
            + .25 * seam + .37 * localIllumination)
            * ramp(light[offset + 3] / 255, 0.035, 0.23)
          const corrected = (channel: number, value: number, baseColor: number) => value * gain[channel]
            + colorMatch * clamp(baseColor - light[offset + channel] * gain[channel], -0.32 * baseColor, 0.58 * baseColor)
          const red = corrected(0, sample.r, baseR)
          const green = corrected(1, sample.g, baseG)
          const azure = corrected(2, sample.b, baseB)
          r += red * weight
          g += green * weight
          blue += azure * weight
          total += weight
          weights[view] = weight
          support = Math.max(support, strength)
          if (templeRegion > .035) {
            templeColors[view * 3] = red
            templeColors[view * 3 + 1] = green
            templeColors[view * 3 + 2] = azure
            strengths[view] = strength
            if (strength > .22 && sample.fringe < .20 && sample.eyebrow < .12) {
              cleanTempleLight = Math.max(cleanTempleLight, luma(red, green, azure))
            }
          }
        }
        if (cleanTempleLight > 0) {
          // Use another clear view of the same texel to discount a dark
          // outlier. Consistent skin details and the actual brow keep their weights.
          const reference = Math.min(cleanTempleLight, templeSkinLight * 1.08)
          support = 0
          for (let view = 0; view < weights.length; view++) {
            const weight = weights[view]
            if (weight <= 0) continue
            const i = view * 3
            const light = luma(templeColors[i], templeColors[i + 1], templeColors[i + 2])
            const disagreement = ramp((reference - light) / Math.max(reference, 1), .14, .39)
            const removed = weight * .90 * templeRegion * disagreement
            r -= templeColors[i] * removed
            g -= templeColors[i + 1] * removed
            blue -= templeColors[i + 2] * removed
            total -= removed
            weights[view] -= removed
            support = Math.max(support, strengths[view] * weights[view] / weight)
          }
        }
        const observed = total > 0 ? ramp(support, 0.055, 0.65) : 0
        const scaleObservation = total > 0 ? observed / total : 0
        const pixel = ((top + row) * atlasSize + left + col) * 4
        image.data[pixel] = r * scaleObservation + baseR * (1 - observed)
        image.data[pixel + 1] = g * scaleObservation + baseG * (1 - observed)
        image.data[pixel + 2] = blue * scaleObservation + baseB * (1 - observed)
        image.data[pixel + 3] = 255
        if (col >= padding && row >= padding && col + row < 2 * padding + stride) {
          totalAreaSamples += area
          for (let view = 0; view < weights.length; view++) contribution[view] += area * weights[view] * scaleObservation
        }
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
  const observedContribution = contribution.map((area) => area / totalAreaSamples)
  return {
    geometry: surface, texture,
    textureCoverage: {
      observedContribution,
      estimatedFraction: Math.max(0, 1 - observedContribution.reduce((sum, value) => sum + value, 0)),
      exposureGains: gains,
    },
  }
}
