import type { ReconstructionJob } from '../../types/reconstruction'
import { CircularProgress } from './CircularProgress'
import { FaceGeometryCard } from './FaceGeometryCard'
import { NoseRefinementCard } from './NoseRefinementCard'
import { ReconstructionSystemInfo } from './ReconstructionSystemInfo'
import { TextureProgress } from './TextureProgress'

function formatTime(seconds: number) {
  const total = Math.max(0, Math.floor(seconds))
  return [Math.floor(total / 60), total % 60].map((part) => String(part).padStart(2, '0')).join(':')
}

export function AnalysisPanel({ job, demo }: { job: ReconstructionJob; demo: boolean }) {
  const { elapsedSeconds, estimatedRemainingSeconds } = job
  const estimate = elapsedSeconds !== undefined && estimatedRemainingSeconds !== undefined
    ? formatTime(elapsedSeconds + estimatedRemainingSeconds)
    : undefined

  return (
    <section className="panel rec-analysis-panel" aria-labelledby="rec-analysis-title">
      <h2 className="panel-title" id="rec-analysis-title">İşlem Durumu ve Analiz</h2>
      <div className="rec-analysis-body">
        <div className="rec-analysis-summary">
          <div>
            <h3>Yapay Zeka Analiz Aşamaları</h3>
            <p className="rec-elapsed">Süre: <strong>{elapsedSeconds === undefined ? '—' : `${formatTime(elapsedSeconds)} dk`}</strong>{estimate && ` / ${demo ? '<' : '≈'} ${estimate} dk`}</p>
          </div>
          <CircularProgress value={job.progress} />
        </div>
        <FaceGeometryCard image={job.analysisImages?.face} status={job.faceStatus} matched={job.matchedLandmarks} />
        <div className="rec-nose-grid">
          <NoseRefinementCard image={job.analysisImages?.nose} status={job.noseStatus} />
          <NoseRefinementCard image={job.analysisImages?.refinement} status={job.noseStatus} highlight />
        </div>
        <TextureProgress value={job.textureProgress} />
        <ReconstructionSystemInfo device={job.device} serviceStatus={job.serviceStatus} />
      </div>
    </section>
  )
}
