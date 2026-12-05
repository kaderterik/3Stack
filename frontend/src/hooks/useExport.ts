import { useEffect, useRef, useState } from 'react'
import { exportNames, type ExportKind } from '../types/export'
import type { ComparisonData } from '../types/simulation'
import type { PreparedComparison } from '../utils/comparisonScenes'

export function useExport(data: ComparisonData | null, models?: PreparedComparison) {
  const pending = useRef<AbortController | null>(null)
  const [busy, setBusy] = useState<ExportKind>()
  const [error, setError] = useState<string>()

  useEffect(() => () => { pending.current?.abort() }, [])

  async function download(kind: ExportKind) {
    if (!data || !models || pending.current) return
    const controller = new AbortController()
    const { signal } = controller
    pending.current = controller
    setBusy(kind)
    setError(undefined)
    try {
      const { generateExport, saveDownload } = await import('../services/exportService')
      const blob = await generateExport(kind, data, models, signal)
      signal.throwIfAborted()
      saveDownload(blob, exportNames[kind])
    } catch (cause) {
      if (!signal.aborted) setError(cause instanceof Error ? cause.message : 'Dosya hazırlanamadı.')
    } finally {
      pending.current = null
      if (!signal.aborted) setBusy(undefined)
    }
  }

  return { busy, error, download }
}
