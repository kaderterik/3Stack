import { Component, Suspense, useEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { Canvas } from '@react-three/fiber'
import { Box } from 'lucide-react'
import { comparisonFov, comparisonInitialPosition, type ComparisonCameraSelection } from '../../hooks/useCameraSync'
import type { ComparisonArtifacts, ComparisonMode } from '../../types/comparison'
import type { CameraAngle, ComparisonData } from '../../types/simulation'
import { ComparisonCanvas, type ComparisonCanvasState } from './ComparisonCanvas'
import { CurtainView } from './CurtainView'

class ComparisonBoundary extends Component<{ children: ReactNode; onError: () => void }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  componentDidCatch() { this.props.onError() }
  render() { return this.state.failed ? null : this.props.children }
}

const camera = { position: comparisonInitialPosition, fov: comparisonFov, near: 0.1, far: 70 }

type Props = {
  data: ComparisonData
  artifacts: ComparisonArtifacts
  mode: ComparisonMode
  curtain: number
  opacity: number
  showMeasurements: boolean
  selection: ComparisonCameraSelection
  viewerState?: ComparisonCanvasState
  error: boolean
  note?: string
  onReady: (state: ComparisonCanvasState) => void
  onError: () => void
  onOrbit: () => void
  onCurtain: (position: number) => void
  onOpacity: (value: number) => void
  onAngle: (value: CameraAngle) => void
}

export function ComparisonViewport({
  data, artifacts, mode, curtain, opacity, showMeasurements, selection, viewerState, error, note,
  onReady, onError, onOrbit, onCurtain, onOpacity, onAngle,
}: Props) {
  const viewport = useRef<HTMLDivElement>(null)
  const cubes = useRef<(HTMLDivElement | null)[]>([])
  const [supported, setSupported] = useState(false)

  useEffect(() => {
    const context = document.createElement('canvas').getContext('webgl2')
    if (!context) { onError(); return }
    context.getExtension('WEBGL_lose_context')?.loseContext()
    setSupported(true)
  }, [onError])

  const showAfter = mode === 'side' || mode === 'curtain'
  const split = mode === 'curtain' ? curtain : 50
  const beforeLabel = mode === 'difference' ? 'FARK HARİTASI' : mode === 'overlay' ? 'ÜST ÜSTE' : 'ÖNCESİ'

  return (
    <div ref={viewport} className="compare-viewport" style={{ '--compare-split': `${split}%` } as CSSProperties}>
      {supported && !error && (
        <div className="compare-canvas">
          <ComparisonBoundary onError={onError}>
            <Canvas frameloop="demand" dpr={[1, 1.5]} gl={{ antialias: true }} camera={camera} aria-label="Senkronize 3D model karşılaştırması">
              <Suspense fallback={null}>
                <ComparisonCanvas
                  data={data} artifacts={artifacts} mode={mode} curtain={curtain} opacity={opacity}
                  showMeasurements={showMeasurements} selection={selection} cubes={cubes}
                  onReady={onReady} onOrbit={onOrbit} onError={onError}
                />
              </Suspense>
            </Canvas>
          </ComparisonBoundary>
        </div>
      )}
      {(!viewerState || error) && (
        <div className="compare-viewport-message" role={error ? 'alert' : 'status'}>
          <Box size={26} aria-hidden="true" />{error ? '3D modeller görüntülenemedi.' : '3D modeller yükleniyor…'}
        </div>
      )}
      <span className="compare-badge compare-badge--before">{beforeLabel}</span>
      {showAfter && split < 94 && <span className="compare-badge compare-badge--after">SONRASI</span>}
      {viewerState && !error && [0, ...(mode === 'side' ? [1] : [])].map((index) => (
        <button
          type="button" key={index} className={`compare-gizmo compare-gizmo--${index}`}
          title="Ön açıya dön" aria-label={`${index === 1 ? 'Sonrası' : 'Öncesi'} yön küpü. Ön açıya dön`}
          onClick={() => onAngle('front')}
        >
          <svg viewBox="0 0 80 80" fill="none" aria-hidden="true">
            <path d="M40 8v13m0 38v13M8 40h13m38 0h13" stroke="#8995a9" opacity=".65"/>
            <path d="m40 0-5 8h10zm0 80-5-8h10zM0 40l8-5v10zm80 0-8-5v10z" fill="#8995a9" opacity=".7"/>
            <path d="M10 54c13 8 47 8 60 0" stroke="currentColor" strokeWidth="1.5"/>
            <path d="m9 51 7 1-3 7zm62 0-7 1 3 7z" fill="currentColor"/>
          </svg>
          <div ref={(node) => { cubes.current[index] = node }} className="compare-cube" aria-hidden="true">
            {Array.from({ length: 6 }, (_, side) => <i key={side} />)}
          </div>
        </button>
      ))}
      {mode === 'side' && <div className="compare-split-line" />}
      {mode === 'curtain' && <CurtainView value={curtain} onValue={onCurtain} viewport={viewport} />}
      {mode === 'overlay' && (
        <label className="compare-opacity">
          <span>Saydamlık <output>%{opacity}</output></span>
          <input aria-label="Saydamlık" type="range" min="0" max="100" value={opacity} onChange={(event) => onOpacity(Number(event.currentTarget.value))} />
        </label>
      )}
      {note && <p className="compare-viewport-note" role="status">{note}</p>}
    </div>
  )
}
