import { useCallback, useEffect, useState } from 'react'
import { Navigate, useSearchParams } from 'react-router-dom'
import { ComparisonActions } from '../components/comparison/ComparisonActions'
import { ComparisonCameraControls } from '../components/comparison/ComparisonCameraControls'
import { ComparisonToolbar } from '../components/comparison/ComparisonToolbar'
import { ComparisonViewport } from '../components/comparison/ComparisonViewport'
import type { ComparisonCanvasState } from '../components/comparison/ComparisonCanvas'
import { ChangeSummary } from '../components/comparison/ChangeSummary'
import { DifferenceMapView } from '../components/comparison/DifferenceMapView'
import { ExportPanel } from '../components/comparison/ExportPanel'
import { Header } from '../components/layout/Header'
import { usePatientSession } from '../context/PatientSessionContext'
import { useComparison } from '../hooks/useComparison'
import { zeroParameters } from '../hooks/useEditHistory'
import { useExport } from '../hooks/useExport'
import { isReconstructionDemoEnabled, reconstructionDemo } from '../mocks/reconstructionMock'
import type { ComparisonService } from '../services/comparisonService'
import type { ComparisonMode } from '../types/comparison'
import type { CameraAngle, ComparisonData } from '../types/simulation'
import { canExportEditedModel } from '../utils/appliedChanges'
import { calibratedScale } from '../utils/comparisonScenes'
import '../styles/comparison.css'

const demoModel = reconstructionDemo.intermediateModel
const demoComparison: ComparisonData | null = demoModel ? {
  sessionId: 'studio-demo',
  patientId: '2640',
  originalModel: demoModel,
  editedModel: demoModel,
  parameters: zeroParameters,
  editKind: 'none',
  demo: true,
} : null

export default function ComparisonPage({ service }: { service?: ComparisonService }) {
  const [params] = useSearchParams()
  const demo = params.get('demo') === '1' && isReconstructionDemoEnabled()
  const patient = usePatientSession()
  const saved = patient.comparison
  const data = demo ? (saved?.demo ? saved : demoComparison) : (saved && !saved.demo ? saved : null)
  if (!data?.originalModel?.url || !data.editedModel?.url) {
    return <Navigate to={patient.simulation ? '/simulation' : patient.reconstruction ? '/reconstruction' : '/'} replace />
  }
  return <ComparisonScreen key={data.sessionId} data={data} service={service} />
}

function ComparisonScreen({ data, service }: { data: ComparisonData; service?: ComparisonService }) {
  const [mode, setMode] = useState<ComparisonMode>('side')
  const [curtain, setCurtain] = useState(50)
  const [opacity, setOpacity] = useState(50)
  const [measurements, setMeasurements] = useState(false)
  const [selection, setSelection] = useState<{ angle: CameraAngle; revision: number }>({ angle: 'rightOblique', revision: 0 })
  const [manual, setManual] = useState(false)
  const [viewer, setViewer] = useState<ComparisonCanvasState>()
  const [failed, setFailed] = useState(false)
  const { artifacts, error } = useComparison(data, service)
  const { busy, error: exportError, download } = useExport(data, failed ? undefined : viewer?.models)
  const onReady = useCallback((state: ComparisonCanvasState) => { setViewer(state); setFailed(false) }, [])
  const onError = useCallback(() => setFailed(true), [])
  const ready = Boolean(viewer && !failed)
  const aligned = ready && Boolean(viewer?.models.aligned)
  const hasDifference = aligned && viewer?.differenceRange !== undefined
  const measureAvailable = aligned && Boolean(viewer?.measurements.length)
  const effectiveMode = mode !== 'side' && (!aligned || (mode === 'difference' && !hasDifference)) ? 'side' : mode
  const hasEdited = canExportEditedModel(data)
  const query = data.demo ? '?demo=1' : ''
  const simulationTo = '/simulation' + query
  const note = data.demo ? 'Test taraması · Aynı model iki tarafta'
    : ready && !aligned ? 'Model hizalaması doğrulanmadı. Yan Yana görünüm kullanılabilir.'
    : error

  function changeAngle(angle: CameraAngle) {
    setManual(false)
    setSelection((current) => ({ angle, revision: current.revision + 1 }))
  }

  useEffect(() => {
    const previous = document.title
    document.title = 'Karşılaştırma ve Dışa Aktarma | Rhinoplasty Simulation Platform'
    return () => { document.title = previous }
  }, [])

  return (
    <>
      <Header currentStep={4} uploadTo={'/' + query} reconstructionTo={'/reconstruction' + query} simulationTo={simulationTo} />
      <main className="compare-page">
        <div className="compare-heading">
          <h1>Karşılaştırma ve Dışa Aktarma</h1>
          <div>
            <span className="patient-label">Hasta ID: #{data.patientId}</span>
            <p>Simülasyon ameliyat sonucunu garanti etmez.</p>
          </div>
        </div>
        <div className="compare-layout">
          <section className="panel compare-model-panel" aria-label="Öncesi ve sonrası">
            <ComparisonToolbar
              selected={effectiveMode} aligned={aligned} differenceAvailable={hasDifference}
              measureAvailable={measureAvailable} showMeasurements={measureAvailable && measurements}
              onMode={setMode} onToggle={() => setMeasurements(!measurements)}
            />
            <div className="compare-viewport-wrap">
              <ComparisonViewport
                data={data} artifacts={artifacts} mode={effectiveMode} curtain={curtain} opacity={opacity}
                showMeasurements={measureAvailable && measurements} selection={selection} viewerState={viewer} error={failed}
                note={note} onReady={onReady} onError={onError} onOrbit={() => setManual(true)}
                onCurtain={setCurtain} onOpacity={setOpacity} onAngle={changeAngle}
              />
              {effectiveMode === 'difference' && viewer?.differenceRange !== undefined && (
                <DifferenceMapView range={viewer.differenceRange} scale={calibratedScale(data)} />
              )}
            </div>
            <ComparisonCameraControls active={manual ? null : selection.angle} disabled={!ready} onAngle={changeAngle} />
          </section>
          <aside className="compare-sidebar">
            <ChangeSummary data={data} />
            <ExportPanel ready={ready} hasEdited={hasEdited} busy={busy} error={exportError} onExport={(kind) => void download(kind)} />
            <ComparisonActions simulationTo={simulationTo} canZip={ready && hasEdited && !busy} hasEdited={hasEdited} onZip={() => void download('zip')} />
          </aside>
        </div>
      </main>
    </>
  )
}
