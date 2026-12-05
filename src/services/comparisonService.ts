import type { ComparisonArtifacts } from '../types/comparison'
import type { ComparisonData } from '../types/simulation'

export interface ComparisonService {
  readArtifacts(data: ComparisonData, signal: AbortSignal): Promise<ComparisonArtifacts>
}

type ArtifactEndpoint<K extends keyof ComparisonArtifacts> = {
  url: (data: ComparisonData) => string
  decode: (payload: unknown) => NonNullable<ComparisonArtifacts[K]>
}

type Endpoints = { [K in keyof ComparisonArtifacts]?: ArtifactEndpoint<K> }

export function createComparisonService(endpoints: Endpoints): ComparisonService {
  async function read<K extends keyof ComparisonArtifacts>(
    config: ArtifactEndpoint<K> | undefined, data: ComparisonData, signal: AbortSignal,
  ) {
    if (!config) return undefined
    const response = await fetch(config.url(data), { signal })
    if (response.status === 404 || response.status === 204) return undefined
    if (!response.ok) throw new Error(`Comparison service returned HTTP ${response.status}.`)
    return config.decode(await response.json())
  }

  return {
    async readArtifacts(data, signal) {
      const result = await Promise.allSettled([
        read(endpoints.alignment, data, signal),
        read(endpoints.difference, data, signal),
        read(endpoints.measurements, data, signal),
      ])
      if (result.some((item) => item.status === 'rejected') && result.every((item) => item.status === 'rejected' || item.value === undefined)) {
        throw new Error('Karşılaştırma verileri alınamadı.')
      }
      const [alignment, difference, measurements] = result
      return {
        alignment: alignment.status === 'fulfilled' ? alignment.value : undefined,
        difference: difference.status === 'fulfilled' ? difference.value : undefined,
        measurements: measurements.status === 'fulfilled' ? measurements.value : undefined,
      }
    },
  }
}
