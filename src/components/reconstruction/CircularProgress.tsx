const circumference = 2 * Math.PI * 33

export function CircularProgress({ value }: { value?: number }) {
  const percent = value === undefined ? undefined : Math.min(100, Math.max(0, Math.round(value)))

  return (
    <div className="rec-circular" role="progressbar" aria-label="Genel ilerleme" aria-valuenow={percent}>
      <svg viewBox="0 0 80 80" aria-hidden="true">
        <circle cx="40" cy="40" r="33" className="rec-circular-track" />
        {percent !== undefined && percent > 0 && (
          <circle
            cx="40" cy="40" r="33"
            className="rec-circular-value"
            transform="rotate(-90 40 40)"
            strokeDasharray={circumference}
            strokeDashoffset={circumference * (1 - percent / 100)}
          />
        )}
      </svg>
      <span aria-hidden="true">{percent === undefined ? '—' : `${percent}%`}</span>
    </div>
  )
}
