import { OverviewMetrics } from '../api'

const SEVERITY_COLORS: Record<string, string> = {
  CRITICAL: '#ff5c5c',
  HIGH: '#ff9f43',
  MEDIUM: '#feca57',
  LOW: '#54a0ff',
}

export function ChartsPanel({ metrics }: { metrics: OverviewMetrics }) {
  const maxCategory = Math.max(...metrics.category_breakdown.map((c) => c.count), 1)

  const sevEntries = (['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'] as const).map((sev) => ({
    severity: sev,
    count: metrics.severity_breakdown[sev] ?? 0,
    color: SEVERITY_COLORS[sev],
  }))
  const totalAlerts = sevEntries.reduce((acc, s) => acc + s.count, 0)

  // Build SVG donut segments
  const radius = 52
  const circumference = 2 * Math.PI * radius
  let cumulative = 0

  return (
    <div className="charts-grid">
      <div className="panel">
        <div className="panel-head">
          <h3>Traffic Classification Breakdown</h3>
          <span className="mono-tag">{metrics.total_events} TOTAL FLOWS</span>
        </div>
        {metrics.category_breakdown.length === 0 ? (
          <p className="muted">No flow telemetry recorded yet. Upload a CSV or start a replay.</p>
        ) : (
          <div className="bar-list">
            {metrics.category_breakdown.map((item) => {
              const pct = Math.round((item.count / maxCategory) * 100)
              const isBenign = item.category.toUpperCase() === 'BENIGN'
              return (
                <div className="bar-row" key={item.category}>
                  <div className="bar-meta">
                    <span className={isBenign ? 'tag-benign' : 'tag-attack'}>{item.category}</span>
                    <span className="mono">{item.count}</span>
                  </div>
                  <div className="bar-track">
                    <div
                      className={`bar-fill ${isBenign ? 'fill-benign' : 'fill-attack'}`}
                      style={{ width: `${Math.max(pct, 3)}%` }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      <div className="panel">
        <div className="panel-head">
          <h3>Alert Severity Distribution</h3>
          <span className="mono-tag">{totalAlerts} TOTAL ALERTS</span>
        </div>
        <div className="donut-wrap">
          <svg width="144" height="144" viewBox="0 0 144 144">
            <circle cx="72" cy="72" r={radius} fill="none" stroke="#1b2a3c" strokeWidth="18" />
            {totalAlerts > 0 &&
              sevEntries.map((seg) => {
                if (seg.count === 0) return null
                const fraction = seg.count / totalAlerts
                const dash = fraction * circumference
                const offset = -cumulative * circumference
                cumulative += fraction
                return (
                  <circle
                    key={seg.severity}
                    cx="72"
                    cy="72"
                    r={radius}
                    fill="none"
                    stroke={seg.color}
                    strokeWidth="18"
                    strokeDasharray={`${dash} ${circumference - dash}`}
                    strokeDashoffset={offset}
                    transform="rotate(-90 72 72)"
                  />
                )
              })}
            <text x="72" y="69" textAnchor="middle" fill="#edf3f8" fontSize="22" fontWeight="700">
              {totalAlerts}
            </text>
            <text x="72" y="86" textAnchor="middle" fill="#8da2b7" fontSize="10" fontFamily="DM Mono">
              ALERTS
            </text>
          </svg>

          <div className="legend">
            {sevEntries.map((s) => (
              <div className="legend-row" key={s.severity}>
                <span className="swatch" style={{ background: s.color }} />
                <span>{s.severity}</span>
                <strong className="mono">{s.count}</strong>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}