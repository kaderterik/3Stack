import type { ComparisonData, NoseParameter } from '../types/simulation'

const labels: readonly [NoseParameter, string][] = [
  ['bridgeHeight', 'Burun Köprüsü'],
  ['tipProjection', 'Uç Projeksiyonu'],
  ['tipRotation', 'Uç Rotasyonu'],
  ['alarWidth', 'Kanat Genişliği'],
  ['noseLength', 'Burun Uzunluğu'],
  ['noseWidth', 'Burun Genişliği'],
]

export function appliedChanges(data: ComparisonData) {
  if (data.demo || data.editKind === 'none') return []
  const deformation = data.editedModel.simulation?.deformation ?? data.configuration ?? data.originalModel.simulation?.deformation
  const millimetersPerUnit = deformation?.millimetersPerUnit
  const calibrated = Number.isFinite(millimetersPerUnit) && (millimetersPerUnit ?? 0) > 0

  return labels.flatMap(([key, label]) => {
    const value = data.parameters[key]
    if (!Number.isFinite(value) || value === 0) return []
    const unit = data.editKind === 'relative' ? 'göreli' : calibrated ? (deformation?.parameters[key]?.unit ?? '') : ''
    const number = new Intl.NumberFormat('en-US', { maximumFractionDigits: 5, signDisplay: 'always' }).format(value)
    return [{ key, label, value, unit, formatted: unit === '°' ? `${number}°` : `${number}${unit ? ` ${unit}` : ''}` }]
  })
}

export function canExportEditedModel(data: ComparisonData) {
  return !data.demo && appliedChanges(data).length > 0
    && (data.editKind === 'morph' || data.editKind === 'relative'
      || (data.editKind === 'remote' && data.editedModel.url !== data.originalModel.url))
}
