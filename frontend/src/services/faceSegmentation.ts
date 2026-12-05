import { ImageSegmenter } from '@mediapipe/tasks-vision'
import wasmLoaderPath from '@mediapipe/tasks-vision/vision_wasm_internal.js?url'
import wasmBinaryPath from '@mediapipe/tasks-vision/vision_wasm_internal.wasm?url'
import modelAssetPath from '../assets/mediapipe/selfie_multiclass_256x256.tflite?url'
import type { FacePhoto } from './facePhoto'

export const selfieLabels = ['background', 'hair', 'body-skin', 'face-skin', 'clothes', 'others'] as const
export const selfieClass = { background: 0, hair: 1, body: 2, face: 3, clothing: 4, other: 5 } as const

export type FaceSegmentation = {
  width: number
  height: number
  categories: Uint8Array
  confidence: Float32Array[]
}

let segmenter: Promise<ImageSegmenter> | undefined
const segmentations = new WeakMap<FacePhoto, FaceSegmentation>()

async function getSegmenter() {
  segmenter ??= ImageSegmenter.createFromOptions({ wasmLoaderPath, wasmBinaryPath }, {
    baseOptions: { modelAssetPath, delegate: 'CPU' },
    runningMode: 'IMAGE',
    outputCategoryMask: true,
    outputConfidenceMasks: true,
  }).then((model) => {
    const labels = model.getLabels()
    if (labels.length !== selfieLabels.length || selfieLabels.some((label, i) => labels[i] !== label)) {
      model.close()
      throw new Error('Cilt segmentasyonu modelinin kategori etiketleri geçersiz.')
    }
    return model
  }).catch((error: unknown) => {
    segmenter = undefined
    throw new Error('Yerel cilt segmentasyonu başlatılamadı. Sayfayı yenileyip tekrar deneyin.', { cause: error })
  })
  return segmenter
}

export async function segmentFacePhoto(photo: FacePhoto, signal: AbortSignal): Promise<FaceSegmentation> {
  signal.throwIfAborted()
  const cached = segmentations.get(photo)
  if (cached) return cached

  const model = await getSegmenter()
  signal.throwIfAborted()
  const { canvas } = photo
  const scale = Math.min(1, 512 / Math.max(canvas.width, canvas.height))
  const input = document.createElement('canvas')
  input.width = Math.max(1, Math.round(canvas.width * scale))
  input.height = Math.max(1, Math.round(canvas.height * scale))
  // The full, already-oriented landmark canvas is resized without a crop or letterbox.
  input.getContext('2d')!.drawImage(canvas, 0, 0, input.width, input.height)

  const result = model.segment(input)
  try {
    const { categoryMask, confidenceMasks } = result
    if (!categoryMask || confidenceMasks?.length !== selfieLabels.length
      || categoryMask.width !== input.width || categoryMask.height !== input.height
      || confidenceMasks.some((mask) => mask.width !== input.width || mask.height !== input.height)) {
      throw new Error('Cilt segmentasyonu fotoğrafla eşleşen bir maske üretemedi.')
    }
    signal.throwIfAborted()
    const masks = {
      width: input.width,
      height: input.height,
      categories: categoryMask.getAsUint8Array().slice(),
      confidence: confidenceMasks.map((mask) => mask.getAsFloat32Array().slice()),
    }
    segmentations.set(photo, masks)
    return masks
  } finally {
    result.close()
  }
}
