import { Matrix3, Vector3 } from 'three'
import type { FaceLandmark } from '../../types/reconstruction'
import type { FacePhoto } from '../facePhoto'
import { segmentFacePhoto, selfieClass, type FaceSegmentation } from '../faceSegmentation'
import type { FlameFit } from '../flameClient'

const clamp = (value: number, minimum: number, maximum: number) => Math.min(maximum, Math.max(minimum, value))
const median = (values: number[]) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)]

export function fitScalp(positions: FaceLandmark[]) {
  const skin = positions.slice(0, 3931)
  const crown = Math.max(...skin.map(p => p[1]))
  const upper = skin.filter(p => p[1] > crown - 0.11)
  const axis = (n: number) => [Math.min(...upper.map(p => p[n])), Math.max(...upper.map(p => p[n]))]
  const [left, right] = axis(0), [back, front] = axis(2)
  const center = new Vector3((left + right) / 2, crown - 0.085, (back + front) / 2)
  const radii = new Vector3((right - left) * 0.5, crown - center.y, (front - back) * 0.5)
  return { center, radii, crown }
}

export function recoverCamera(fit: FlameFit, photo: FacePhoto, view: number, crown: number) {
  const focal = fit.metrics.focal[view]
  const aspect = photo.canvas.height / photo.canvas.width
  const projected = fit.views[view]
  const pairs = fit.positions.flatMap(([x, y, z], i) => {
    if (i >= 3931 || y < crown - 0.10) return []
    const [u, v, d] = projected[i]
    return [[new Vector3(x, y, z), new Vector3((u - 0.5) * d / focal, (0.5 - v) * d * aspect / focal, -d)]]
  })
  const mean = (index: number) => pairs.reduce((center, pair) => center.add(pair[index]), new Vector3()).divideScalar(pairs.length)
  const worldCenter = mean(0), cameraCenter = mean(1)
  const covariance = Array(9).fill(0) as number[]
  const cross = [new Vector3(), new Vector3(), new Vector3()]
  for (const [world, camera] of pairs) {
    const d = world.clone().sub(worldCenter)
    const c = camera.clone().sub(cameraCenter)
    for (let a = 0; a < 3; a++) {
      cross[a].addScaledVector(d, c.getComponent(a))
      for (let b = 0; b < 3; b++) covariance[a * 3 + b] += d.getComponent(a) * d.getComponent(b)
    }
  }
  const inverse = new Matrix3().fromArray(covariance).invert()
  const rowX = cross[0].applyMatrix3(inverse).normalize()
  const y = cross[1].applyMatrix3(inverse)
  const rowY = y.addScaledVector(rowX, -y.dot(rowX)).normalize()
  const rowZ = new Vector3().crossVectors(rowX, rowY)
  if (Math.abs(rowZ.lengthSq() - 1) > 0.01 || rowZ.dot(cross[2].applyMatrix3(inverse)) <= 0) {
    throw new Error('Saç rekonstrüksiyonu için FLAME kamera dönüşümü bulunamadı.')
  }
  const rows = [rowX, rowY, rowZ]
  const offset = rows.map((row, i) => cameraCenter.getComponent(i) - row.dot(worldCenter))
  const origin = rows.reduce((point, row, i) => point.addScaledVector(row, -offset[i]), new Vector3())
  const project = (x: number, y: number, z: number, out: Float64Array) => {
    const depth = -(rowZ.x * x + rowZ.y * y + rowZ.z * z + offset[2])
    out[0] = 0.5 + (rowX.x * x + rowX.y * y + rowX.z * z + offset[0]) * focal / depth
    out[1] = 0.5 - (rowY.x * x + rowY.y * y + rowY.z * z + offset[1]) * focal / (depth * aspect)
    out[2] = depth
  }
  const buffer = new Float64Array(3)
  let squared = 0
  for (const [world, camera] of pairs) {
    project(world.x, world.y, world.z, buffer)
    squared += ((buffer[0] - (0.5 - camera.x * focal / camera.z)) * photo.canvas.width) ** 2
      + ((buffer[1] - (0.5 + camera.y * focal / (camera.z * aspect))) * photo.canvas.height) ** 2
  }
  return { project, origin, up: rowY, direction: rowZ.clone().negate(), rmsPx: Math.sqrt(squared / pairs.length) }
}

/** Rasterizes perspective-correct depth at mask pixel centers. */
export function rasterDepth(points: ArrayLike<ArrayLike<number>>, indices: ArrayLike<number>, width: number, height: number) {
  const depth = new Float32Array(width * height).fill(Infinity)
  for (let face = 0; face < indices.length; face += 3) {
    const a = points[indices[face]], b = points[indices[face + 1]], c = points[indices[face + 2]]
    if (!(a[2] > 0 && b[2] > 0 && c[2] > 0)) continue
    const ax = a[0] * width - 0.5, ay = a[1] * height - 0.5
    const bx = b[0] * width - 0.5, by = b[1] * height - 0.5
    const cx = c[0] * width - 0.5, cy = c[1] * height - 0.5
    const area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if (Math.abs(area) < 1e-8) continue
    for (let y = Math.max(0, Math.ceil(Math.min(ay, by, cy))); y <= Math.min(height - 1, Math.floor(Math.max(ay, by, cy))); y++) {
      for (let x = Math.max(0, Math.ceil(Math.min(ax, bx, cx))); x <= Math.min(width - 1, Math.floor(Math.max(ax, bx, cx))); x++) {
        const wa = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / area
        const wb = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / area
        const wc = 1 - wa - wb
        if (Math.min(wa, wb, wc) < -1e-6) continue
        const d = 1 / (wa / a[2] + wb / b[2] + wc / c[2])
        const i = y * width + x
        if (d < depth[i]) depth[i] = d
      }
    }
  }
  return depth
}

function connectedHair(seg: FaceSegmentation, photo: FacePhoto) {
  const { width, height, categories, confidence } = seg
  const { x, y } = photo.points[10]
  const span = photo.faceHeight / photo.canvas.height
  const work = new Uint8Array(width * height)
  const best = new Uint8Array(width * height)
  const queue = new Int32Array(width * height)
  let largest = 0
  for (let i = 0; i < work.length; i++) {
    if (work[i] || categories[i] !== selfieClass.hair) continue
    work[i] = 1
    queue[0] = i
    let size = 1, crownPixels = 0
    for (let j = 0; j < size; j++) {
      const p = queue[j], px = p % width, py = Math.floor(p / width)
      if (py / height > y - span * 0.7 && py / height < y + span * 0.35 && Math.abs(px / width - x) < 0.42 && confidence[1][p] > 0.65) crownPixels++
      const visit = (n: number) => {
        if (!work[n] && categories[n] === selfieClass.hair) {
          work[n] = 1
          queue[size++] = n
        }
      }
      if (px > 0) visit(p - 1)
      if (px < width - 1) visit(p + 1)
      if (py > 0) visit(p - width)
      if (py < height - 1) visit(p + width)
    }
    if (crownPixels > largest) {
      largest = crownPixels
      best.fill(0)
      for (let j = 0; j < size; j++) best[queue[j]] = 1
    }
  }
  return largest >= 24 ? best : null
}

function distanceFrom(mask: Uint8Array, width: number, height: number, category: number) {
  const out = Float32Array.from(mask, p => p === category ? 0 : 512)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = y * width + x
    if (x > 0) out[i] = Math.min(out[i], out[i - 1] + 1)
    if (y > 0) out[i] = Math.min(out[i], out[i - width] + 1)
  }
  for (let y = height - 1; y >= 0; y--) for (let x = width - 1; x >= 0; x--) {
    const i = y * width + x
    if (x + 1 < width) out[i] = Math.min(out[i], out[i + 1] + 1)
    if (y + 1 < height) out[i] = Math.min(out[i], out[i + width] + 1)
  }
  return out
}

function describeHair(mask: Uint8Array, seg: FaceSegmentation, photo: FacePhoto, headDepth: Float32Array) {
  const { width, height } = seg
  const chin = photo.points[152], brow = photo.points[9], forehead = photo.points[10]
  const faceHeight = photo.faceHeight / photo.canvas.height
  const countByRow = new Uint32Array(height)
  const leftEdge = new Int32Array(height).fill(width)
  const rightEdge = new Int32Array(height).fill(-1)
  const samples: number[][] = [[], [], []]
  const colorPixels: number[][] = []
  let left = 0, right = 0, clipped = 0, total = 0
  let nape = 0, scalpTop = height
  let directionX = 0, directionY = 0, directionWeight = 0
  const image = photo.canvas
  const pixels = image.getContext('2d')!.getImageData(0, 0, image.width, image.height).data
  const inside = distanceFrom(mask, width, height, 0)
  const imageOffset = (x: number, y: number) =>
    (Math.floor((y + 0.5) * image.height / height) * image.width + Math.floor((x + 0.5) * image.width / width)) * 4
  const light = (x: number, y: number) => {
    const i = imageOffset(x, y)
    return .21 * pixels[i] + .72 * pixels[i + 1] + .07 * pixels[i + 2]
  }
  for (let i = 0; i < mask.length; i++) {
    if (Number.isFinite(headDepth[i])) scalpTop = Math.min(scalpTop, Math.floor(i / width))
    if (!mask[i]) continue
    const x = i % width, y = Math.floor(i / width)
    countByRow[y]++
    leftEdge[y] = Math.min(leftEdge[y], x)
    rightEdge[y] = Math.max(rightEdge[y], x)
    if (x / width < brow.x) left++
    else right++
    if (x < 2 || x >= width - 2 || y < 2 || y >= height - 2) clipped++
    total++
    if (y / height > chin.y - faceHeight * .32 && y / height < chin.y + faceHeight * .20
      && (x / width - brow.x) * Math.sign(photo.yaw) < 0 && !Number.isFinite(headDepth[i])) nape++
    if (i % 13 === 0 && seg.confidence[selfieClass.hair][i] >= 0.90 && inside[i] >= 3 && y / height < chin.y) {
      const p = imageOffset(x, y)
      if (inside[i] >= 5) for (let c = 0; c < 3; c++) samples[c].push(pixels[p + c])
      if (Math.max(pixels[p], pixels[p + 1], pixels[p + 2]) < 249) colorPixels.push([pixels[p], pixels[p + 1], pixels[p + 2]])
      if (y / height < brow.y && x > 1 && x < width - 2 && y > 1 && y < height - 2) {
        const dx = light(x + 1, y) - light(x - 1, y), dy = light(x, y + 1) - light(x, y - 1)
        const strength = Math.hypot(dx, dy)
        if (strength > 4) {
          directionX += (dx * dx - dy * dy) / strength
          directionY += 2 * dx * dy / strength
          directionWeight += strength
        }
      }
    }
  }
  let upper = 0, lower = 0, sum = 0
  for (const [y, count] of countByRow.entries()) {
    sum += count
    if (!upper && sum >= total * .015) upper = y
    if (sum >= total * 0.992) { lower = y; break }
  }
  const browSpan = Math.abs(photo.points[33].x - photo.points[263].x)
  const hairline = Array.from({ length: 21 }, (_, i) => {
    const x = clamp(Math.round((forehead.x + (i - 10) * browSpan / 32) * width), 0, width - 1)
    for (let y = clamp(Math.floor((brow.y - 0.01) * height), 0, height - 1); y >= Math.max(0, Math.floor((forehead.y - 0.48 * faceHeight) * height)); y--) {
      if (inside[y * width + x] >= 3) return [(x + 0.5) / width, (y + 0.5) / height] as const
    }
    return null
  })
  const central = hairline.slice(4, 17).filter(p => p !== null)
  const peak = central.reduce<(typeof central)[number] | undefined>((best, item) => !best || item[1] < best[1] ? item : best, undefined)
  const prominence = peak ? median(central.map(p => p[1])) - peak[1] : 0
  const part = peak && central.length >= 9 && prominence > 0.009 ? (peak[0] - forehead.x) / Math.max(browSpan, 0.01) : null
  const spanPixels = faceHeight * height
  const step = Math.max(3, Math.round(spanPixels * .045))
  const bends = [leftEdge, rightEdge].flatMap((edge) => {
    const changes = []
    for (let y = Math.ceil(chin.y * height + step); y < Math.min(lower - step, height - step); y += step) {
      const row = [edge[y - step], edge[y], edge[y + step]]
      if (row.every(x => x > 1 && x < width - 2)) changes.push(Math.abs(row[0] + row[2] - 2 * row[1]) / spanPixels)
    }
    return changes
  })
  const crownBends = [leftEdge, rightEdge].flatMap(edge => {
    const changes = []
    for (let y = upper + step; y < Math.min(brow.y * height, lower - step); y += step) {
      const row = [edge[y - step], edge[y], edge[y + step]]
      if (row.every(x => x > 1 && x < width - 2)) changes.push(Math.abs(row[0] + row[2] - 2 * row[1]) / spanPixels)
    }
    return changes
  })
  const luma = (rgb: number[]) => rgb[0] * .21 + rgb[1] * .72 + rgb[2] * .07
  colorPixels.sort((a, b) => luma(a) - luma(b))
  const palette = colorPixels.length >= 12
    ? [.32, .61, .82].map(p => colorPixels[Math.floor(p * (colorPixels.length - 1))]) : null
  return {
    color: samples[0].length >= 8 ? samples.map(median) : null,
    palette,
    sideFractions: [left / total, right / total],
    cropped: clipped / total > 0.0035,
    bottomCropped: countByRow[height - 1] > 3,
    visibleLength: ((lower + 0.5) / height - chin.y) / faceHeight,
    visibleHairline: hairline,
    hairlinePartProxy: part,
    maskCoverage: total / mask.length,
    outlineBend: bends.length >= 8 ? median(bends) : null,
    crownBend: crownBends.length >= 6 ? median(crownBends) : null,
    crownLift: clamp((scalpTop - upper) / spanPixels, -.10, .42),
    flowCoherence: directionWeight > 100 ? Math.hypot(directionX, directionY) / directionWeight : null,
    napeOutsideHead: nape / Math.max(1, spanPixels ** 2),
  }
}

export async function observeHair(photos: readonly FacePhoto[], fit: FlameFit, signal: AbortSignal) {
  if (photos.length < 3 || photos.length !== fit.views.length) throw new Error('Saç fotoğraflarının kamera hizalaması eksik.')
  const scalp = fitScalp(fit.positions)
  const observations = []
  for (const [i, photo] of photos.entries()) {
    await new Promise<void>((resolve) => setTimeout(resolve, 0))
    const segmentation = await segmentFacePhoto(photo, signal)
    const { width, height } = segmentation
    const hair = connectedHair(segmentation, photo)
    if (!hair) continue
    const outside = distanceFrom(hair, width, height, 1), inside = distanceFrom(hair, width, height, 0)
    const signed = Float32Array.from(inside, (d, n) => d - outside[n])
    const camera = recoverCamera(fit, photo, i, scalp.crown)
    const headDepth = rasterDepth(fit.views[i], fit.triangles, width, height)
    observations.push({ index: i, width, height, hair, signed, camera, headDepth,
      hairConfidence: segmentation.confidence[selfieClass.hair],
      description: describeHair(hair, segmentation, photo, headDepth) })
  }
  return { scalp, observations }
}

export type HairObservation = Awaited<ReturnType<typeof observeHair>>['observations'][number]
