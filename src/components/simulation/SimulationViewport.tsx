import { Box, LoaderCircle } from 'lucide-react'
import { lazy, Suspense, useCallback } from 'react'
import type { HeadModel } from '../../types/reconstruction'
import type { CameraCommand, NoseParameter } from '../../types/simulation'
import type { StudioAppearance } from '../three/StudioHeadMesh'
import { ViewportToolbar } from './ViewportToolbar'

const HeadModelViewer = lazy(() => import('../three/HeadModelViewer'))

type Props = {
  model: HeadModel
  modelKey: string
  appearance: Omit<StudioAppearance, 'onTargets'>
  command?: CameraCommand
  viewState?: 'ready' | 'error'
  demo?: boolean
  updating: boolean
  onState: (key: string, state: 'ready' | 'error') => void
  onTargets: (key: string, targets: NoseParameter[]) => void
  onMode: (mode: StudioAppearance['mode']) => void
  onLight: () => void
  onZoom: () => void
}

export function SimulationViewport({ model, modelKey, appearance, command, viewState, demo, updating, onState, onTargets, onMode, onLight, onZoom }: Props) {
  const onReady = useCallback(() => onState(modelKey, 'ready'), [modelKey, onState])
  const onError = useCallback(() => onState(modelKey, 'error'), [modelKey, onState])
  const reportTargets = useCallback((targets: NoseParameter[]) => onTargets(modelKey, targets), [modelKey, onTargets])
  const message = viewState === 'error' ? '3D model görüntülenemedi.' : '3D model yükleniyor…'
  const statusIcon = viewState === 'error' ? <Box aria-hidden="true" /> : <LoaderCircle aria-hidden="true" />

  return (
    <section className="panel studio-viewport" aria-label="Orta Görünüm (Three.js Sahnesi)">
      <Suspense fallback={null}>
        <HeadModelViewer model={model} onReady={onReady} onError={onError} studio={{ ...appearance, command, modelKey, onTargets: reportTargets }} />
      </Suspense>
      <ViewportToolbar mode={appearance.mode} lighting={appearance.lighting} onMode={onMode} onLight={onLight} onZoom={onZoom} disabled={viewState !== 'ready'} />
      {viewState !== 'ready' && (
        <div className="studio-viewport-message" role={viewState === 'error' ? 'alert' : 'status'}>
          {statusIcon}
          {message}
        </div>
      )}
      <div className="studio-scene-caption">
        {demo && <span>Test taraması ve örnek görseller</span>}
        {updating && <span role="status">Model güncelleniyor…</span>}
        <p>Orta Görünüm (Three.js Sahnesi)</p>
      </div>
    </section>
  )
}
