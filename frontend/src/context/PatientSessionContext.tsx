import { createContext, useContext, useEffect, useState, type ReactNode } from 'react'
import { usePhotoUpload, type MediaUpload } from '../hooks/usePhotoUpload'
import { useEditHistory } from '../hooks/useEditHistory'
import { useReconstruction } from '../hooks/useReconstruction'
import type { ReconstructionService } from '../services/reconstructionService'
import type { ModelInput } from '../types/photo'
import type { HeadModel, ReconstructionJob, ReconstructionRequest } from '../types/reconstruction'
import type { NoseCorrection } from '../services/personalNose'
import type { ComparisonData, SimulationSession } from '../types/simulation'

type PersonalHead = { model: HeadModel; values: NoseCorrection }

type PatientSession = {
  front: MediaUpload
  rightOblique: MediaUpload
  leftOblique: MediaUpload
  rightProfile: MediaUpload
  leftProfile: MediaUpload
  video: MediaUpload
  reconstruction: ReconstructionRequest | null
  reconstructionJob: ReconstructionJob
  beginReconstruction: (input: ModelInput) => void
  personalHead: PersonalHead | null
  savePersonalHead: (head: PersonalHead | null) => void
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
  const [personalHead, setPersonalHead] = useState<PersonalHead | null>(null)
  const [simulation, setSimulation] = useState<SimulationSession | null>(null)
  const [comparison, setComparison] = useState<ComparisonData | null>(null)
  const edits = useEditHistory(simulation?.id ?? '')
  const demoEdits = useEditHistory('studio-demo')

  const personalUrl = personalHead?.model.url
  useEffect(() => () => { if (personalUrl) URL.revokeObjectURL(personalUrl) }, [personalUrl])

  function savePersonalHead(head: PersonalHead | null) {
    setPersonalHead(head)
    setSimulation(null)
    setComparison(null)
  }

  function beginReconstruction(input: ModelInput) {
    setReconstruction({ id: crypto.randomUUID(), input })
    savePersonalHead(null)
  }

  function beginSimulation(originalModel: HeadModel) {
    if (!reconstruction) return
    const usedViews = reconstructionJob.usedProfiles ?? reconstructionJob.flameDraft?.photos.map(photo => photo.view)
    setSimulation({
      id: `${reconstruction.id}:${originalModel.simulation?.modelId ?? originalModel.url}`,
      patientId: originalModel.simulation?.patientId ?? reconstruction.id.slice(0, 8).toUpperCase(),
      originalModel,
      photos: {
        ...reconstruction.input.photos,
        rightProfile: usedViews?.includes('rightProfile')
          ? reconstruction.input.optional.rightProfile ?? undefined : undefined,
        leftProfile: usedViews?.includes('leftProfile')
          ? reconstruction.input.optional.leftProfile ?? undefined : undefined,
      },
    })
  }

  return (
    <PatientSessionContext.Provider value={{
      front, rightOblique, leftOblique, rightProfile, leftProfile, video, reconstruction, reconstructionJob, beginReconstruction,
      personalHead, savePersonalHead, simulation, beginSimulation, edits, demoEdits, comparison, saveComparison: setComparison,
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
