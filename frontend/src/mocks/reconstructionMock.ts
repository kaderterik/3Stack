import type { FaceLandmark, ReconstructionJob } from '../types/reconstruction'

const demoAsset = `${import.meta.env.BASE_URL}demo-head/`

export function isReconstructionDemoEnabled() {
  const flag = import.meta.env.VITE_RECONSTRUCTION_DEMO
  return flag === 'true' || (flag === undefined && import.meta.env.DEV)
}

// Illustrative points projected onto the licensed scan in its original scene coordinates.
const demoLandmarks: readonly FaceLandmark[] = [
  [1.34, 1.51, 0.504], [1.237, 1.632, 1.031], [0.976, 1.697, 1.548], [0.68, 1.675, 1.909],
  [0.487, 1.575, 1.934], [0.487, 1.445, 1.881], [0.68, 1.345, 1.849], [0.976, 1.323, 1.636],
  [1.237, 1.388, 1.003], [-0.46, 1.51, 1.914], [-0.563, 1.632, 1.921], [-0.824, 1.697, 1.981],
  [-1.12, 1.675, 1.652], [-1.313, 1.575, 1.446], [-1.313, 1.445, 1.466], [-1.12, 1.345, 1.724],
  [-0.824, 1.323, 1.895], [-0.563, 1.388, 1.942], [0.36, 1.96, 2.088], [-0.36, 1.96, 2.115],
  [0.61, 2.05, 2.058], [-0.61, 2.05, 2.125], [0.94, 2.1, 1.681], [-0.94, 2.1, 2.014],
  [1.27, 2.01, 0.889], [-1.27, 2.01, 1.534], [-1.52, 1.94, 0.647], [1.64, 1.3, -0.063],
  [-1.64, 1.3, 0.081], [-1.19, -0.44, 0.266], [0.87, -0.66, 0.463], [-0.87, -0.66, 0.631],
  [0.42, -0.84, 0.878], [-0.42, -0.84, 1.084], [0.65, 0.03, 1.911], [0.563, 0.115, 1.999],
  [0.325, 0.177, 2.153], [0, 0.2, 2.271], [-0.325, 0.177, 2.247], [-0.563, 0.115, 2.108],
  [-0.65, 0.03, 2.05], [-0.563, -0.055, 2.093], [-0.325, -0.117, 2.24], [0, -0.14, 2.307],
  [0.325, -0.117, 2.146], [0.563, -0.055, 1.952], [0.43, 0.74, 2.098], [0.348, 0.858, 2.09],
  [0.133, 0.93, 2.305], [-0.133, 0.93, 2.442], [-0.348, 0.858, 2.221], [-0.43, 0.74, 2.212],
  [-0.348, 0.622, 2.304], [-0.133, 0.55, 2.378], [0.133, 0.55, 2.302], [0.348, 0.622, 2.179],
  [0, -0.89, 1.157], [0, 1.79, 2.114], [0, 1.57, 2.255], [0, 1.34, 2.43],
  [0, 1.1, 2.598], [0, 0.87, 2.328],
]

export const reconstructionDemo: ReconstructionJob = {
  status: 'processing',
  progress: 68,
  elapsedSeconds: 84,
  estimatedRemainingSeconds: 516,
  activeStage: 'nose',
  matchedLandmarks: 468,
  faceStatus: 'processing',
  noseStatus: 'processing',
  textureProgress: 72,
  intermediateModel: {
    url: demoAsset + 'lee-perry-smith-textured.glb',
    resolution: 'Yüksek',
    landmarks: demoLandmarks,
  },
  analysisImages: {
    face: demoAsset + 'face-geometry.webp',
    nose: demoAsset + 'nose-geometry.webp',
    refinement: demoAsset + 'nose-refinement.webp',
  },
  device: { name: 'Lenovo Legion Pro 5', cpu: 'Ryzen 9', gpu: 'RTX GPU' },
  serviceStatus: 'active',
}
