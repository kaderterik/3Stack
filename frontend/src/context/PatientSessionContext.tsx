import { createContext, useContext, useState, type ReactNode } from 'react'
import { usePhotoUpload, type MediaUpload } from '../hooks/usePhotoUpload'
import { useEditHistory } from '../hooks/useEditHistory'
import { useReconstruction } from '../hooks/useReconstruction'
import type { ReconstructionService } from '../services/reconstructionService'
import type { ModelInput } from '../types/photo'
import type { HeadModel, ReconstructionEngine, ReconstructionJob, ReconstructionRequest } from '../types/reconstruction'
import type { ComparisonData, SimulationSession } from '../types/simulation'

type PatientSession = {
  front: MediaUpload
  rightOblique: MediaUpload
  leftOblique: MediaUpload
  rightProfile: MediaUpload
  leftProfile: MediaUpload
  video: MediaUpload
  reconstruction: ReconstructionRequest | null
  reconstructionJob: ReconstructionJob
  beginReconstruction: (input: ModelInput, engine?: ReconstructionEngine) => void
  simulation: SimulationSession | null
  beginSimulation: (originalModel: HeadModel) => void
  edits: ReturnType<typeof useEditHistory>
  demoEdits: ReturnType<typeof useEditHistory>
  comparison: ComparisonData | null
  saveComparison: (data: ComparisonData) => void
}

const PatientSessionContext = createContext<PatientSession | null>(null)

export function PatientSessionProvider({ children, reconstructionService }: {
  children: ReactNode
  reconstructionService?: ReconstructionService
}) {
  const front = usePhotoUpload('photo')
  const rightOblique = usePhotoUpload('photo')
  const leftOblique = usePhotoUpload('photo')
  const rightProfile = usePhotoUpload('photo')
  const leftProfile = usePhotoUpload('photo')
  const video = usePhotoUpload('video')
  const [reconstruction, setReconstruction] = useState<ReconstructionRequest | null>(null)
  const reconstructionJob = useReconstruction(reconstruction, reconstructionService)
  const [simulation, setSimulation] = useState<SimulationSession | null>(null)
  const [comparison, setComparison] = useState<ComparisonData | null>(null)
  const edits = useEditHistory(simulation?.id ?? '')
  const demoEdits = useEditHistory('studio-demo')

  function beginReconstruction(input: ModelInput, engine?: ReconstructionEngine) {
    setReconstruction({ id: crypto.randomUUID(), input, engine })
    setSimulation(null)
    setComparison(null)
  }

  function beginSimulation(originalModel: HeadModel) {
    if (!reconstruction) return
    setSimulation({
      id: `${reconstruction.id}:${originalModel.simulation?.modelId ?? originalModel.url}`,
      patientId: originalModel.simulation?.patientId ?? reconstruction.id.slice(0, 8).toUpperCase(),
      originalModel,
      photos: reconstruction.input.photos,
    })
  }

  return (
    <PatientSessionContext.Provider value={{
      front, rightOblique, leftOblique, rightProfile, leftProfile, video, reconstruction, reconstructionJob, beginReconstruction,
      simulation, beginSimulation, edits, demoEdits, comparison, saveComparison: setComparison,
    }}>
      {children}
    </PatientSessionContext.Provider>
  )
}

export function usePatientSession() {
  const session = useContext(PatientSessionContext)
  if (!session) throw new Error('PatientSessionProvider is missing.')
  return session
}
