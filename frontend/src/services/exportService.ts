import { exportNames, type ExportKind } from '../types/export'
import type { ComparisonData } from '../types/simulation'
import { canExportEditedModel } from '../utils/appliedChanges'
import type { PreparedComparison } from '../utils/comparisonScenes'
import { createComparisonSheet, sheetPdf, sheetPng } from '../utils/comparisonSheetGenerator'
import { downloadSourceModel, serializeModel } from '../utils/glbExporter'
import { parametersFile } from '../utils/jsonExporter'
import { zipFiles } from '../utils/zipExporter'

async function identicalFiles(first: Blob, second: Blob) {
  if (first.size !== second.size) return false
  const [a, b] = await Promise.all([first.arrayBuffer(), second.arrayBuffer()])
  const bytes = new Uint8Array(b)
  return new Uint8Array(a).every((value, index) => value === bytes[index])
}

export async function generateExport(kind: ExportKind, data: ComparisonData, models: PreparedComparison, signal: AbortSignal) {
  const date = new Date()
  const original = () => downloadSourceModel(data.originalModel, models.originalAsset, signal)
  const edited = async (originalFile?: Blob) => {
    if (!canExportEditedModel(data)) throw new Error('Dışa aktarılabilecek bir düzenleme uygulanmadı.')
    if (data.editKind === 'morph' || data.editKind === 'relative') return serializeModel(models.editedAsset)
    const [source, result] = await Promise.all([
      originalFile ?? original(),
      downloadSourceModel(data.editedModel, models.editedAsset, signal),
    ])
    if (await identicalFiles(source, result)) throw new Error('Düzenleme servisi ayrı bir model içeriği vermedi.')
    return result
  }
  const sheet = () => createComparisonSheet(data, models, date, signal)
  const parameters = () => parametersFile(data, date)

  switch (kind) {
    case 'original': return original()
    case 'edited': return edited()
    case 'parameters': return parameters()
    case 'png': return sheetPng(await sheet())
    case 'pdf': return sheetPdf(await sheet())
    case 'zip': {
      const originalFile = await original()
      const editedFile = await edited(originalFile)
      const pafta = await sheet()
      const [png, pdf] = await Promise.all([sheetPng(pafta), sheetPdf(pafta)])
      signal.throwIfAborted()
      return zipFiles({
        [exportNames.original]: originalFile,
        [exportNames.edited]: editedFile,
        [exportNames.parameters]: parameters(),
        [exportNames.png]: png,
        [exportNames.pdf]: pdf,
      })
    }
  }
}

export function saveDownload(blob: Blob, fileName: string) {
  if (!blob.size) throw new Error('Hazırlanan dosya boş.')
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = fileName
  document.body.append(anchor)
  try { anchor.click() }
  finally {
    anchor.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1500)
  }
}
