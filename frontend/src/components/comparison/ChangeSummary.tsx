import type { ComparisonData } from '../../types/simulation'
import { appliedChanges } from '../../utils/appliedChanges'

export function ChangeSummary({ data }: { data: ComparisonData }) {
  const changes = appliedChanges(data)
  return (
    <section className="panel compare-summary" aria-labelledby="compare-summary-title">
      <h2 id="compare-summary-title" className="panel-title">Değişiklik Özeti</h2>
      <div className="compare-summary-body">
        {changes.length ? (
          <dl>
            {changes.map(({ key, label, formatted }) => (
              <div key={key} className="compare-change"><dt>{label}</dt><dd>{formatted}</dd></div>
            ))}
          </dl>
        ) : <p className="compare-empty">Uygulanmış değişiklik yok.</p>}
      </div>
    </section>
  )
}
