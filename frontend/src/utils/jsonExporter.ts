import type { ComparisonData, NoseParameter } from '../types/simulation'
import { appliedChanges } from './appliedChanges'
import { calibratedScale } from './comparisonScenes'

export function parametersFile(data: ComparisonData, exportedAt: Date) {
  const changes = appliedChanges(data)
  const scale = calibratedScale(data)
  const configuration = data.editedModel.simulation?.deformation ?? data.configuration
  const relative = configuration?.method.kind === 'relative' && !data.demo
  const units = (Object.keys(data.parameters) as NoseParameter[]).map((key) => [
    key, relative ? 'relative' : scale && !data.demo ? configuration?.parameters[key]?.unit ?? null : null,
  ])
  return new Blob([JSON.stringify({
    sessionId: data.patientSessionId ?? data.sessionId,
    originalModelId: data.originalModel.simulation?.modelId ?? null,
    editedModelId: data.editKind !== 'none' ? data.editedModel.simulation?.modelId ?? null : null,
    editVersion: data.version ?? null,
    exportedAt: exportedAt.toISOString(),
    status: data.demo ? 'test' : changes.length ? 'applied' : 'unchanged',
    parameters: data.parameters,
    units: Object.fromEntries(units),
    scaleKind: relative ? 'relative' : scale ? 'calibrated' : null,
    appliedWeightScale: relative ? data.relativeFactor ?? 1 : undefined,
    millimetersPerUnit: scale ?? null,
  }, null, 2)], { type: 'application/json;charset=utf-8' })
}
