import { lazy, Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import { PatientSessionProvider } from './context/PatientSessionContext'
import { PhotoUploadPage } from './pages/PhotoUploadPage'
import type { ReconstructionService } from './services/reconstructionService'
import { localPhotoApi, localReconstructionService } from './services/localReconstructionService'
import type { SimulationService } from './services/simulationService'
import type { ComparisonService } from './services/comparisonService'
import type { HeadModel } from './types/reconstruction'
import type { ComparisonData } from './types/simulation'

const ReconstructionPage = lazy(() => import('./pages/ReconstructionPage'))
const SimulationPage = lazy(() => import('./pages/SimulationPage'))
const ComparisonPage = lazy(() => import('./pages/ComparisonPage'))

type AppProps = {
  reconstructionService?: ReconstructionService
  simulationService?: SimulationService
  comparisonService?: ComparisonService
  onStartSimulation?: (model: HeadModel) => void
  onContinueToComparison?: (data: ComparisonData) => void
}

export default function App({ reconstructionService, simulationService, comparisonService, onStartSimulation, onContinueToComparison }: AppProps) {
  return (
    <PatientSessionProvider reconstructionService={reconstructionService ?? localReconstructionService}>
      <Routes>
        <Route path="/" element={<PhotoUploadPage api={reconstructionService ? undefined : localPhotoApi} local={!reconstructionService} />} />
        <Route path="/reconstruction" element={
          <Suspense fallback={<p className="page" role="status">Model ekranı yükleniyor…</p>}>
            <ReconstructionPage onContinue={onStartSimulation} />
          </Suspense>
        } />
        <Route path="/simulation" element={
          <Suspense fallback={<p className="page" role="status">Stüdyo yükleniyor…</p>}>
            <SimulationPage service={simulationService} onCompare={onContinueToComparison} />
          </Suspense>
        } />
        <Route path="/comparison" element={
          <Suspense fallback={<p className="page" role="status">Karşılaştırma yükleniyor…</p>}>
            <ComparisonPage service={comparisonService} />
          </Suspense>
        } />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </PatientSessionProvider>
  )
}
