import { FaceLandmarker } from '@mediapipe/tasks-vision'
import wasmLoaderPath from '@mediapipe/tasks-vision/vision_wasm_internal.js?url'
import wasmBinaryPath from '@mediapipe/tasks-vision/vision_wasm_internal.wasm?url'
import { Matrix4, Quaternion, Vector3 } from 'three'
import modelAssetPath from '../assets/mediapipe/face_landmarker.task?url'
import type { PhotoView, QualityReport } from '../types/photo'

export const faceVertexCount = 468
export const faceOval = FaceLandmarker.FACE_LANDMARKS_FACE_OVAL.map(({ start }) => start)
export const requiredViews = ['front', 'rightOblique', 'leftOblique'] as const
export const profileViews = ['rightProfile', 'leftProfile'] as const
export const angleLabels = { front: 'Ön görünüm', rightOblique: 'Sağ çapraz görünüm', leftOblique: 'Sol çapraz görünüm',
  rightProfile: 'Sağ Profil (90°)', leftProfile: 'Sol Profil (90°)' }
const forward = new Vector3(0, 0, 1)

export type FacePhoto = {
  canvas: HTMLCanvasElement
  points: readonly { x: number; y: number; z: number }[]
  rotation: Quaternion
  yaw: number
  faceHeight: number
  irisCenters?: readonly { x: number; y: number }[]
  view?: PhotoView
}

type Observation = { photo: FacePhoto } | { error: string }
let landmarker: Promise<FaceLandmarker> | undefined
const observations = new WeakMap<File, Promise<Observation>>()

async function getLandmarker() {
  landmarker ??= FaceLandmarker.createFromOptions({ wasmLoaderPath, wasmBinaryPath }, {
    baseOptions: { modelAssetPath, delegate: 'CPU' },
    runningMode: 'IMAGE',
    numFaces: 2,
    outputFacialTransformationMatrixes: true,
  }).catch(() => {
    landmarker = undefined
    throw new Error('Yüz analizi başlatılamadı. Tarayıcıyı yenileyip tekrar deneyin.')
  })
  return landmarker
}

async function observePhoto(file: File): Promise<Observation> {
  const detector = await getLandmarker()
  const bitmap = await createImageBitmap(file)
  const scale = Math.min(1, 1400 / Math.max(bitmap.width, bitmap.height))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(1, Math.round(bitmap.width * scale))
  canvas.height = Math.max(1, Math.round(bitmap.height * scale))
  try {
    canvas.getContext('2d')!.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
  } finally {
    bitmap.close()
  }

  const { faceLandmarks, facialTransformationMatrixes } = detector.detect(canvas)
  if (faceLandmarks.length !== 1) {
    return { error: faceLandmarks.length ? 'Fotoğrafta yalnızca bir yüz olmalı.' : 'Fotoğrafta yüz tespit edilemedi.' }
  }
  const points = faceLandmarks[0].slice(0, faceVertexCount)
  const pose = facialTransformationMatrixes[0]?.data
  if (!pose || pose.length !== 16 || !pose.every(Number.isFinite) || points.length !== faceVertexCount) {
    return { error: 'Yüzün açısı ve noktaları okunamadı.' }
  }

  // The last row of a rigid transform is [0, 0, 0, 1]. The JS result
  // contains the packed data without the protobuf layout flag.
  const matrix = new Matrix4().fromArray(pose)
  const rowResidual = Math.hypot(pose[3], pose[7], pose[11])
  const columnResidual = Math.hypot(pose[12], pose[13], pose[14])
  if (Math.min(rowResidual, columnResidual) > 1e-3 || Math.abs(pose[15] - 1) > 1e-3) {
    return { error: 'Yüzün kamera dönüşümü geçersiz.' }
  }
  if (rowResidual > columnResidual) matrix.transpose()
  const rotation = new Quaternion().setFromRotationMatrix(new Matrix4().extractRotation(matrix)).normalize()
  const direction = forward.clone().applyQuaternion(rotation)
  const yaw = Math.atan2(direction.x, direction.z) * 180 / Math.PI
  const faceHeight = (Math.max(...points.map(({ y }) => y)) - Math.min(...points.map(({ y }) => y))) * canvas.height
  const irisCenters = [faceLandmarks[0][468], faceLandmarks[0][473]].filter(Boolean)
  return { photo: { canvas, points, rotation, yaw, faceHeight, irisCenters: irisCenters.length ? irisCenters : undefined } }
}

function getObservation(file: File) {
  const cached = observations.get(file)
  if (cached) return cached
  const observation = observePhoto(file).catch((error: unknown) => {
    observations.delete(file)
    throw error
  })
  observations.set(file, observation)
  return observation
}

function angleIssue(view: PhotoView, yaw: number) {
  if (view === 'front') return Math.abs(yaw) > 22 ? 'Yüzünüz kameraya dönük olmalı.' : undefined
  if (view === 'rightProfile' || view === 'leftProfile') {
    return Math.abs(yaw) < 65 || Math.abs(yaw) > 110 ? 'Yüzünüz yaklaşık 90° yandan görünmeli.' : undefined
  }
  if (Math.abs(yaw) < 20 || Math.abs(yaw) > 70) return 'Başınızı yaklaşık 45° çevirip tekrar çekin.'
  return undefined
}

function resolutionIssue({ faceHeight }: FacePhoto) {
  return faceHeight < 150 ? 'Yüz fotoğrafta çok küçük. Daha yakından çekin.' : undefined
}

export async function analyzeLocalPhoto(file: File, view: PhotoView, signal: AbortSignal): Promise<QualityReport> {
  const observed = await getObservation(file)
  signal.throwIfAborted()
  if ('error' in observed) {
    return {
      face: { status: 'failure', message: observed.error },
      angle: { status: 'waiting' },
      resolutionAndLight: { status: 'waiting' },
      blurAndLight: { status: 'waiting' },
    }
  }
  const angle = angleIssue(view, observed.photo.yaw)
  const resolution = resolutionIssue(observed.photo)
  return {
    angle: angle ? { status: 'failure', message: angle } : { status: 'success' },
    face: { status: 'success' },
    resolutionAndLight: resolution ? { status: 'failure', message: resolution } : { status: 'success' },
    blurAndLight: { status: 'waiting' },
  }
}

export async function requireFacePhoto(file: File, view: PhotoView, signal: AbortSignal): Promise<FacePhoto> {
  const observed = await getObservation(file)
  signal.throwIfAborted()
  const issue = 'error' in observed
    ? observed.error
    : angleIssue(view, observed.photo.yaw) ?? resolutionIssue(observed.photo)
  if (issue || 'error' in observed) throw new Error(`${angleLabels[view]}: ${issue}`)
  return { ...observed.photo, view }
}
