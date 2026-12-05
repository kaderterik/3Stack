import { Component, Suspense, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { Canvas, useThree } from '@react-three/fiber'
import { GizmoHelper, GizmoViewport, OrbitControls } from '@react-three/drei'
import { Mesh, MeshBasicMaterial, Spherical } from 'three'
import type { ElementRef } from 'react'
import type { HeadModel } from '../../types/reconstruction'
import type { CameraCommand } from '../../types/simulation'
import { CameraController } from './CameraController'
import { CoordinateAxes } from './CoordinateAxes'
import { FaceLandmarks } from './FaceLandmarks'
import { ModelGizmo } from './ModelGizmo'
import { OrbitGuides } from './OrbitGuides'
import { StudioHeadMesh, type StudioAppearance } from './StudioHeadMesh'
import { useHeadScene } from './useHeadScene'

const cameraPosition: [number, number, number] = [-2.48, 0.55, 5.65]
const studioCamera: [number, number, number] = [-3.3, 0.45, 7.6]
const emptyLandmarks = [] as const

type ViewerProps = {
  model: HeadModel
  onReady: () => void
  onError: () => void
  studio?: StudioAppearance & { command?: CameraCommand; modelKey: string }
}

class ViewerBoundary extends Component<{ children: ReactNode; onError: () => void }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch() {
    this.props.onError()
  }

  render() {
    return this.state.failed ? null : this.props.children
  }
}

function ContextMonitor({ onError }: { onError: () => void }) {
  const canvas = useThree((state) => state.gl.domElement)
  useEffect(() => {
    canvas.addEventListener('webglcontextlost', onError)
    return () => canvas.removeEventListener('webglcontextlost', onError)
  }, [canvas, onError])
  return null
}

function HeadMesh({ model, onReady }: Pick<ViewerProps, 'model' | 'onReady'>) {
  const { root, center, scale, meshes } = useHeadScene(model.url)
  const invalidate = useThree((state) => state.invalidate)
  const showWire = !model.engine
  useEffect(() => {
    if (!showWire) return
    const wireMaterial = new MeshBasicMaterial({
      color: '#21d8b1', wireframe: true, transparent: true, opacity: 0.068,
      depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
    })
    const wires = meshes.map((mesh) => {
      const wire = new Mesh(mesh.geometry, wireMaterial)
      wire.scale.setScalar(1.0004)
      mesh.add(wire)
      return wire
    })
    invalidate()
    return () => {
      wires.forEach((wire) => wire.removeFromParent())
      wireMaterial.dispose()
    }
  }, [meshes, invalidate, showWire])

  useEffect(() => {
    onReady()
  }, [onReady])

  return (
    <group scale={scale}>
      <group position={center}>
        <primitive object={root} dispose={null} />
        {showWire && <FaceLandmarks points={model.landmarks ?? emptyLandmarks} />}
      </group>
    </group>
  )
}

export default function HeadModelViewer({ model, onReady, onError, studio }: ViewerProps) {
  const controls = useRef<ElementRef<typeof OrbitControls>>(null)
  const [webglSupported, setWebglSupported] = useState(false)

  useEffect(() => {
    const context = document.createElement('canvas').getContext('webgl2')
    if (!context) {
      onError()
      return
    }
    context.getExtension('WEBGL_lose_context')?.loseContext()
    setWebglSupported(true)
  }, [onError])

  function moveCamera(event: KeyboardEvent<HTMLDivElement>) {
    const orbit = controls.current
    if (!orbit || event.altKey || event.ctrlKey || event.metaKey) return
    const offset = new Spherical().setFromVector3(orbit.object.position.clone().sub(orbit.target))

    switch (event.key) {
      case 'ArrowLeft': offset.theta -= 0.12; break
      case 'ArrowRight': offset.theta += 0.12; break
      case 'ArrowUp': offset.phi -= 0.12; break
      case 'ArrowDown': offset.phi += 0.12; break
      case '+':
      case '=': offset.radius *= 0.9; break
      case '-': offset.radius *= 1.11; break
      case 'Home':
        event.preventDefault()
        orbit.reset()
        return
      default: return
    }

    event.preventDefault()
    offset.radius = Math.min(orbit.maxDistance, Math.max(orbit.minDistance, offset.radius))
    orbit.object.position.setFromSpherical(offset.makeSafe()).add(orbit.target)
    orbit.update()
  }

  return (
    <div
      className="head-model-viewer"
      role="region"
      tabIndex={0}
      aria-label="Etkileşimli 3D kafa modeli. Yön tuşları döndürür, artı ve eksi yakınlaştırır, Home kamerayı sıfırlar."
      onKeyDown={moveCamera}
    >
      {webglSupported && <ViewerBoundary onError={onError}>
        <Canvas
          frameloop="demand"
          dpr={[1, 1.6]}
          gl={{ antialias: true }}
          camera={studio ? studioCameraConfig : reconstructionCameraConfig}
          fallback={<p>WebGL görüntüleme bağlantısı kullanılamıyor.</p>}
        >
          <ContextMonitor onError={onError} />
          <hemisphereLight args={['#e3edff', '#66534d', studio?.lighting === 'soft' ? 1.95 : 1.32]} />
          <directionalLight color="#ffede3" intensity={studio?.lighting === 'soft' ? 0.85 : 2.05} position={[-3.5, 5, 5]} />
          <directionalLight color={studio ? '#e3e9ff' : '#43eac5'} intensity={studio?.lighting === 'soft' ? 0.2 : 0.52} position={[3, 1, -4]} />
          {model.coverage === 'estimated-head' && <directionalLight color="#fff4ea" intensity={0.72} position={[-1, 3, -5]} />}
          <Suspense fallback={null}>
            {studio ? (
              <group position={[0, 0.12, 0]}>
                <ViewerBoundary key={studio.modelKey} onError={onError}>
                  <StudioHeadMesh model={model} appearance={studio} onReady={onReady} />
                </ViewerBoundary>
                <OrbitGuides />
              </group>
            ) : (
              <group position={[-0.12, 0.03, 0]}>
                <HeadMesh model={model} onReady={onReady} />
                <CoordinateAxes />
              </group>
            )}
          </Suspense>
          <CameraController controls={controls} command={studio?.command} studio={Boolean(studio)} />
          {studio ? <ModelGizmo /> : <GizmoHelper alignment="bottom-left" margin={[42, 39]}>
            <GizmoViewport axisColors={['#ff3c57', '#10d890', '#3e6eff']} labelColor="#ffffff" axisHeadScale={0.56} hideNegativeAxes />
          </GizmoHelper>}
        </Canvas>
      </ViewerBoundary>}
    </div>
  )
}

const studioCameraConfig = { position: studioCamera, fov: 36, near: 0.1, far: 30 }
const reconstructionCameraConfig = { position: cameraPosition, fov: 32, near: 0.1, far: 30 }
