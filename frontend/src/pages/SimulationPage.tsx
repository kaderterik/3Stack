import { useCallback, useEffect, useState } from 'react'
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { Header } from '../components/layout/Header'
import { NoseEditingPanel, validParameterRange } from '../components/simulation/NoseEditingPanel'
import { PatientViewPanel } from '../components/simulation/PatientViewPanel'
import { SimulationActions } from '../components/simulation/SimulationActions'
import { SimulationViewport } from '../components/simulation/SimulationViewport'
import { usePatientSession } from '../context/PatientSessionContext'
import { sameParameters, zeroParameters } from '../hooks/useEditHistory'
import { useNoseSimulation } from '../hooks/useNoseSimulation'
import { isReconstructionDemoEnabled, reconstructionDemo } from '../mocks/reconstructionMock'
import type { SimulationService } from '../services/simulationService'
import type { CameraCommand, ComparisonData, NoseParameter, SimulationSession, ViewMode } from '../types/simulation'
import '../styles/simulation.css'

const demoSession: SimulationSession | null = reconstructionDemo.intermediateModel ? {
  id: 'studio-demo',
  patientId: '2640',
  originalModel: reconstructionDemo.intermediateModel,
  photos: {},
  demo: true,
} : null

type Props = { service?: SimulationService; onCompare?: (data: ComparisonData) => void }

export default function SimulationPage({ service, onCompare }: Props) {
  const [params] = useSearchParams()
  const navigate = useNavigate()
  const demo = params.get('demo') === '1' && isReconstructionDemoEnabled()
  const patient = usePatientSession()
  const session = demo ? demoSession : patient.simulation
  const edits = demo ? patient.demoEdits : patient.edits
  const [camera, setCamera] = useState<CameraCommand>()
  const [mode, setMode] = useState<ViewMode>('textured')
  const [lighting, setLighting] = useState<'studio' | 'soft'>('studio')
  const [view, setView] = useState<{ key: string; state: 'ready' | 'error' }>()
  const [morphTargets, setMorphTargets] = useState<{ key: string; targets: NoseParameter[] }>()
  const [relativeFactor, setRelativeFactor] = useState(1)

  const simulation = useNoseSimulation(session, edits.values, edits.committed, service, patient.comparison)
  const { config, editedModel, version } = simulation
  const modelKey = `${session?.id}:${editedModel?.url}:${version ?? ''}`
  const viewState = view?.key === modelKey ? view.state : undefined
  const bindings = !demo && simulation.calibrated && config?.method.kind === 'morph' ? config.method.bindings : undefined
  const relativeLandmarks = simulation.relative && config?.method.kind === 'relative' ? config.method.landmarks : undefined
  const supported = simulation.remote
    ? (Object.keys(zeroParameters) as NoseParameter[]).filter((key) => validParameterRange(config?.parameters[key]))
    : morphTargets?.key === modelKey ? morphTargets.targets.filter((key) => validParameterRange(config?.parameters[key])) : []
  const changed = !sameParameters(edits.values, zeroParameters)
  const committed = sameParameters(edits.values, edits.committed)
  const relativeReady = Boolean(relativeLandmarks && supported.length && relativeFactor > 0)
  const valuesReady = !changed || (!demo && (simulation.remote ? simulation.updated : Boolean(bindings) || relativeReady))
  const canCompare = viewState === 'ready' && committed && valuesReady && !simulation.updating && !simulation.error

  const onState = useCallback((key: string, state: 'ready' | 'error') => setView({ key, state }), [])
  const onTargets = useCallback((key: string, targets: NoseParameter[]) => setMorphTargets({ key, targets }), [])
  const changeCamera = (action: CameraCommand['action']) => setCamera((previous) => ({ id: (previous?.id ?? 0) + 1, action }))

  useEffect(() => {
    if (!session) return
    const title = document.title
    document.title = '3D Rhinoplasty Studio | Rhinoplasty Simulation Platform'
    return () => { document.title = title }
  }, [session])

  if (!session || !editedModel?.url) return <Navigate to={patient.reconstruction ? '/reconstruction' : '/'} replace />

  const comparison = patient.comparison
  const compared = comparison?.sessionId === session.id
    && comparison.editedModel.url === editedModel.url
    && comparison.version === version
    && sameParameters(comparison.parameters, edits.committed)
  const relativeNote = !supported.length ? 'Bu model için göreli düzenleme desteği bulunamadı.'
    : relativeFactor === 0 ? 'Bu birleşim ağ sınırlarını aştığı için nötr model gösteriliyor.'
    : relativeFactor < 1 ? 'Birleşik değişikliklerin etkisi ağ sınırları içinde azaltıldı. Değerler görelidir.'
    : 'Göreli görsel ayar (−1 ile +1). Fiziksel ölçüm için kalibrasyon gerekir.'
  const note = simulation.relative ? relativeNote
    : compared ? 'Karşılaştırma verileri hazır.'
    : demo ? 'Test değerleri. Modelde değişiklik uygulanmaz.'
    : !simulation.calibrated ? 'Düzenleme için ölçü kalibrasyonu bekleniyor.'
    : !supported.length ? 'Bu model için düzenleme desteği bulunamadı.'
    : supported.length < 6 ? 'Yalnızca modelin desteklediği ayarlar etkin.' : undefined

  function prepareComparison() {
    if (!session || !editedModel || !canCompare) return
    const data: ComparisonData = {
      sessionId: session.id,
      patientSessionId: demo ? undefined : patient.reconstruction?.id,
      patientId: session.patientId,
      originalModel: session.originalModel,
      editedModel,
      version,
      parameters: simulation.appliedParameters,
      requestedParameters: edits.committed,
      configuration: config,
      relativeFactor: simulation.relative ? relativeFactor : undefined,
      editKind: changed ? (simulation.remote ? 'remote' : simulation.relative ? 'relative' : 'morph') : 'none',
      demo,
    }
    patient.saveComparison(data)
    onCompare?.(data)
    navigate(demo ? '/comparison?demo=1' : '/comparison')
  }

  return (
    <>
      <Header currentStep={3} uploadTo={demo ? '/?demo=1' : '/'} reconstructionTo={demo ? '/reconstruction?demo=1' : '/reconstruction'} />
      <main className="studio-page">
        <div className="studio-heading">
          <h1>3D Rhinoplasty Studio</h1>
          <div className="studio-patient-heading">
            <span className="patient-label">Hasta ID: #{session.patientId}</span>
            <p>Simülasyon ameliyat sonucunu garanti etmez.</p>
          </div>
        </div>
        <div className="studio-layout">
          <PatientViewPanel session={session} onCamera={changeCamera} cameraReady={viewState === 'ready'} />
          <SimulationViewport
            model={editedModel} modelKey={modelKey} viewState={viewState} demo={demo} updating={simulation.updating}
            appearance={{ mode, lighting, values: edits.values, bindings, relativeLandmarks, onLimit: setRelativeFactor }}
            command={camera} onState={onState} onTargets={onTargets} onMode={setMode}
            onLight={() => setLighting((current) => current === 'studio' ? 'soft' : 'studio')}
            onZoom={() => changeCamera('zoom')}
          />
          <div className="studio-edit-column">
            <NoseEditingPanel
              values={edits.values} ranges={config?.parameters} supported={supported} demo={demo}
              changed={changed} note={note} error={simulation.error}
              onChange={edits.update} onCommit={edits.commit} onReset={edits.reset}
            />
            <SimulationActions
              canUndo={edits.canUndo} changed={changed} canCompare={canCompare}
              onUndo={edits.undo} onReset={() => edits.reset()} onCompare={prepareComparison}
            />
          </div>
        </div>
      </main>
    </>
  )
}
