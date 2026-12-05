import { Box3, Color, Float32BufferAttribute, MathUtils, SRGBColorSpace, Vector3, type BufferGeometry } from 'three'
import type { FacePhoto } from './facePhoto'
import type { FaceLandmark } from '../types/reconstruction'

const lips = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91]
const brows = [[70, 63, 105, 66, 107], [336, 296, 334, 293, 300]]
const eyeRanges = [[3931, 4477], [4477, 5023]] as const

function photoPalette(photo: FacePhoto, skinTone?: readonly number[]) {
  const { canvas, points } = photo
  const { width, height } = canvas
  const context = canvas.getContext('2d')!
  const sample = (indices: number[]) => {
    const channels: number[][] = [[], [], []]
    for (const index of indices) {
      const { x, y } = points[index]
      const left = MathUtils.clamp(Math.round(x * width) - 3, 0, width - 7)
      const top = MathUtils.clamp(Math.round(y * height) - 3, 0, height - 7)
      const { data } = context.getImageData(left, top, 7, 7)
      for (let pixel = 0; pixel < data.length; pixel += 4) {
        for (let channel = 0; channel < 3; channel++) channels[channel].push(data[pixel + channel] / 255)
      }
    }
    const [r, g, b] = channels.map((values) => values.sort((a, b) => a - b)[Math.floor(values.length / 2)])
    return new Color().setRGB(r, g, b, SRGBColorSpace)
  }
  const skin = skinTone
    ? new Color().setRGB(skinTone[0] / 255, skinTone[1] / 255, skinTone[2] / 255, SRGBColorSpace)
    : sample([108, 337, 50, 280, 205, 425])
  const lip = skinTone ? skin : sample([0, 17]).lerp(skin, 0.21)
  const iris = photo.irisCenters
    ? sampleIris(photo, photo.irisCenters).lerp(new Color('#4d3829'), 0.28)
    : new Color('#514031')
  return { skin, lip, iris }
}

function sampleIris({ canvas }: FacePhoto, centers: readonly { x: number; y: number }[]) {
  const context = canvas.getContext('2d')!
  const pixels = centers.flatMap(({ x, y }) => {
    const px = MathUtils.clamp(Math.round(x * canvas.width) - 5, 0, canvas.width - 11)
    const py = MathUtils.clamp(Math.round(y * canvas.height) - 5, 0, canvas.height - 11)
    const data = context.getImageData(px, py, 11, 11).data
    const colors: number[][] = []
    for (let i = 0; i < data.length; i += 4) {
      const value = (data[i] + data[i + 1] + data[i + 2]) / 3
      if (value > 34 && value < 145) colors.push([data[i] / 255, data[i + 1] / 255, data[i + 2] / 255])
    }
    return colors
  })
  if (!pixels.length) return new Color('#514031')
  const [r, g, b] = [0, 1, 2].map((channel) => pixels.reduce((sum, color) => sum + color[channel], 0) / pixels.length)
  return new Color().setRGB(r, g, b, SRGBColorSpace)
}

function segmentDistance(x: number, y: number, a: FaceLandmark, b: FaceLandmark) {
  const dx = b[0] - a[0]
  const dy = b[1] - a[1]
  const t = MathUtils.clamp(((x - a[0]) * dx + (y - a[1]) * dy) / Math.max(dx * dx + dy * dy, 1e-10), 0, 1)
  return Math.hypot(x - a[0] - dx * t, y - a[1] - dy * t)
}

function lipAmount(point: Vector3, outline: FaceLandmark[], width: number) {
  let inside = false
  let distance = Infinity
  for (const [i, a] of outline.entries()) {
    const b = outline[(i + 1) % outline.length]
    distance = Math.min(distance, segmentDistance(point.x, point.y, a, b))
    if ((a[1] > point.y) !== (b[1] > point.y)
      && point.x < (b[0] - a[0]) * (point.y - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside
  }
  return MathUtils.smoothstep(inside ? distance : -distance, -width * 0.028, width * 0.05)
}

export function colorHead(
  geometry: BufferGeometry, landmarks: readonly FaceLandmark[], indices: ArrayLike<number>, photo: FacePhoto, hasFlameEyes: boolean,
  mouthRange?: readonly [number, number], skinTone?: readonly number[],
) {
  const points = new Map(Array.from(indices, (id, i) => [id, landmarks[i]]))
  const select = (ids: number[]) => ids.map((id) => points.get(id)).filter((point): point is FaceLandmark => Boolean(point))
  const lipOutline = select(lips)
  const center = points.get(0)
  const mouthWidth = Math.abs((points.get(291)?.[0] ?? 0) - (points.get(61)?.[0] ?? 0))
  const browLines = hasFlameEyes ? [] : brows.map(select)
  const { skin, lip, iris } = photoPalette(photo, skinTone)
  const browColor = skin.clone().multiplyScalar(0.66)
  const sclera = new Color('#dad4c9')
  const pupil = new Color('#211917')
  const mouthInterior = new Color('#3b2627')
  const position = geometry.getAttribute('position')
  const region = hasFlameEyes ? eyeRanges.map(([start, end]) => {
    const box = new Box3().setFromArray(position.array.slice(start * 3, end * 3))
    const size = box.getSize(new Vector3())
    return { start, end, origin: box.getCenter(new Vector3()), size }
  }) : []
  const colors = new Float32Array(position.count * 3)
  const point = new Vector3()
  const color = new Color()
  for (let i = 0; i < position.count; i++) {
    point.fromBufferAttribute(position, i)
    const eye = region.find(({ start, end }) => i >= start && i < end)
    if (eye) {
      const dx = (point.x - eye.origin.x) / eye.size.x
      const dy = (point.y - eye.origin.y) / eye.size.y
      const r = point.z < eye.origin.z ? 1 : Math.hypot(dx, dy)
      color.copy(sclera).lerp(iris, 1 - MathUtils.smoothstep(r, 0.19, 0.235))
        .lerp(pupil, 1 - MathUtils.smoothstep(r, 0.075, 0.115))
    } else if (mouthRange && i >= mouthRange[0] && i <= mouthRange[1]) {
      color.copy(mouthInterior)
    } else {
      color.copy(skin)
      if (!hasFlameEyes && center && mouthWidth > 0 && lipOutline.length >= 7
        && Math.abs(point.x - center[0]) < mouthWidth * 0.63
        && Math.abs(point.y - center[1]) < mouthWidth * 0.60 && point.z > center[2] - mouthWidth * 0.43) {
        color.lerp(lip, lipAmount(point, lipOutline, mouthWidth))
      }
      for (const brow of browLines) {
        for (const [index, a] of brow.slice(0, -1).entries()) {
          if (Math.abs(point.z - a[2]) > mouthWidth * 0.28) continue
          const distance = segmentDistance(point.x, point.y, a, brow[index + 1])
          const strength = 1 - MathUtils.smoothstep(distance, mouthWidth * 0.012, mouthWidth * 0.055)
          color.lerp(browColor, strength * 0.62)
        }
      }
    }
    color.toArray(colors, i * 3)
  }
  geometry.setAttribute('color', new Float32BufferAttribute(colors, 3))
}
