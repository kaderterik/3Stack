import { OrbitControls, useGLTF } from '@react-three/drei'
import { useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, type RefObject } from 'react'
import { Matrix4, PerspectiveCamera } from 'three'
import { clone } from 'three/addons/utils/SkeletonUtils.js'
import type { ComparisonArtifacts, ComparisonMode } from '../../types/comparison'
import type { ComparisonData } from '../../types/simulation'
import { comparisonTarget, useCameraSync, type ComparisonCameraSelection } from '../../hooks/useCameraSync'
import {
  calibratedScale, comparisonBackground, createComparisonStage, createDifferenceStage, createMeasurementLines,
  createOverlayStage, prepareComparisonModels, validMeasurements, type PreparedComparison,
} from '../../utils/comparisonScenes'

export type ComparisonCanvasState = {
  models: PreparedComparison
  differenceRange?: number
  measurements: ReturnType<typeof validMeasurements>
}

type Props = {
  data: ComparisonData
  artifacts: ComparisonArtifacts
  mode: ComparisonMode
  curtain: number
  opacity: number
  showMeasurements: boolean
  selection: ComparisonCameraSelection
  cubes: RefObject<(HTMLDivElement | null)[]>
  onReady: (state: ComparisonCanvasState) => void
  onOrbit: () => void
  onError: () => void
}

export function ComparisonCanvas({
  data, artifacts, mode, curtain, opacity, showMeasurements, selection, cubes, onReady, onOrbit, onError,
}: Props) {
  const { scene: original } = useGLTF(data.originalModel.url, false, true)
  const { scene: edited } = useGLTF(data.editedModel.url, false, true)
  const { alignment, difference, measurements } = artifacts
  const models = useMemo(() => prepareComparisonModels(original, edited, data, alignment), [original, edited, data, alignment])
  const stages = useMemo(() => ({
    before: createComparisonStage(clone(models.before)),
    after: createComparisonStage(clone(models.after)),
    overlay: createOverlayStage(models.after),
  }), [models])
  const diff = useMemo(() => models.aligned ? createDifferenceStage(models.after, difference) : null, [difference, models])
  const lines = useMemo(() => models.aligned ? validMeasurements(measurements, calibratedScale(data)) : [], [data, measurements, models])
  const { gl, invalidate } = useThree()
  const controls = useCameraSync(selection)
  const cubeMatrix = useMemo(() => new Matrix4(), [])

  useEffect(() => {
    onReady({ models, differenceRange: diff?.range, measurements: lines })
  }, [diff, lines, models, onReady])

  useEffect(() => () => {
    stages.before.dispose()
    stages.after.dispose()
    stages.overlay.dispose()
  }, [stages])

  useEffect(() => () => diff?.dispose(), [diff])
  useEffect(() => () => models.dispose(), [models])

  useEffect(() => {
    const canvas = gl.domElement
    canvas.addEventListener('webglcontextlost', onError)
    return () => canvas.removeEventListener('webglcontextlost', onError)
  }, [gl, onError])

  useEffect(() => {
    if (!showMeasurements || !lines.length) {
      invalidate()
      return
    }
    const before = createMeasurementLines(models, lines, 'before')
    const after = createMeasurementLines(models, lines, 'after')
    const difference = diff && createMeasurementLines(models, lines, 'after')
    const overlay = createMeasurementLines(models, lines, 'after')
    stages.before.scene.add(before.mesh)
    stages.after.scene.add(after.mesh)
    stages.overlay.scene.add(overlay.mesh)
    if (difference) diff.scene.add(difference.mesh)
    invalidate()
    return () => {
      before.dispose()
      after.dispose()
      overlay.dispose()
      difference?.dispose()
    }
  }, [diff, invalidate, lines, models, showMeasurements, stages])

  useEffect(() => {
    stages.overlay.setOpacity(opacity / 100)
    invalidate()
  }, [curtain, diff, invalidate, mode, opacity, stages])

  useFrame(({ gl, camera, size }) => {
    if (!(camera instanceof PerspectiveCamera) || size.width < 2 || size.height < 2) return
    const width = Math.round(size.width)
    const height = Math.round(size.height)
    const split = Math.floor(width / 2)
    const divider = Math.round(width * curtain / 100)
    const view = models.aligned ? mode : 'side'
    const autoClear = gl.autoClear
    const aspect = (view === 'side' ? split : width) / height
    if (camera.aspect !== aspect) {
      camera.aspect = aspect
      camera.updateProjectionMatrix()
    }

    gl.autoClear = false
    gl.setScissorTest(true)
    gl.setClearColor(comparisonBackground)
    try {
      if (view === 'side') {
        gl.setViewport(0, 0, split, height)
        gl.setScissor(0, 0, split, height)
        gl.clear()
        gl.render(stages.before.scene, camera)
        gl.setViewport(split, 0, width - split, height)
        gl.setScissor(split, 0, width - split, height)
        gl.clear()
        gl.render(stages.after.scene, camera)
      } else {
        gl.setViewport(0, 0, width, height)
        if (view === 'curtain') {
          if (divider > 0) {
            gl.setScissor(0, 0, divider, height)
            gl.clear()
            gl.render(stages.before.scene, camera)
          }
          if (divider < width) {
            gl.setScissor(divider, 0, width - divider, height)
            gl.clear()
            gl.render(stages.after.scene, camera)
          }
        } else {
          gl.setScissor(0, 0, width, height)
          gl.clear()
          if (view === 'difference' && diff) gl.render(diff.scene, camera)
          else if (view === 'overlay' && opacity === 100) gl.render(stages.after.scene, camera)
          else {
            gl.render(stages.before.scene, camera)
            if (view === 'overlay' && opacity > 0) {
              gl.clearDepth()
              gl.render(stages.overlay.scene, camera)
            }
          }
        }
      }
    } finally {
      gl.setScissorTest(false)
      gl.setViewport(0, 0, width, height)
      gl.autoClear = autoClear
    }

    const rotation = cubeMatrix.makeRotationFromQuaternion(camera.quaternion).transpose().elements.join(',')
    for (const cube of cubes.current) if (cube) cube.style.transform = `matrix3d(${rotation})`
  }, 1)

  return (
    <OrbitControls
      ref={controls} target={comparisonTarget} enableDamping={false} enablePan={false}
      minDistance={3.25} maxDistance={14} onStart={onOrbit}
    />
  )
}
