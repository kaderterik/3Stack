import { useEffect, useState } from 'react'
import type { ComparisonService } from '../services/comparisonService'
import type { ComparisonArtifacts } from '../types/comparison'
import type { ComparisonData } from '../types/simulation'

export function useComparison(data: ComparisonData | null, service?: ComparisonService) {
  const [response, setResponse] = useState<{ data: ComparisonData; value?: ComparisonArtifacts; error?: string }>()

  useEffect(() => {
    if (!data || data.demo || !service) return
    const controller = new AbortController()
    const { signal } = controller
    service.readArtifacts(data, signal).then((value) => {
      if (!signal.aborted) setResponse({ data, value })
    }).catch(() => {
      if (!signal.aborted) setResponse({ data, error: 'Ölçüm ve fark verileri alınamadı.' })
    })
    return () => controller.abort()
  }, [data, service])

  const current = response?.data === data ? response : undefined
  const embedded = data?.editedModel.simulation?.comparison
  return {
    artifacts: {
      alignment: current?.value?.alignment ?? embedded?.alignment,
      difference: current?.value?.difference ?? embedded?.difference,
      measurements: current?.value?.measurements ?? embedded?.measurements,
    },
    error: current?.error,
  }
}
