import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertSeverity,
  AlertSummary,
  api,
  API_BASE,
  DetectionItem,
  JobStatus,
  OverviewMetrics,
  SecurityAlert,
} from './api'
import { ChartsPanel } from './components/ChartsPanel'

type Stage = 'posture' | 'validation' | 'detections' | 'triage' | 'audit'

const STAGES: { key: Stage; step: string; title: string; desc: string }[] = [
  { key: 'posture', step: 'STAGE 01', title: 'Security Posture', desc: 'Overview & attack distribution' },
  { key: 'validation', step: 'STAGE 02', title: 'Dataset & Replay', desc: 'CSV validation & live stream' },
  { key: 'detections', step: 'STAGE 03', title: 'Model Detections', desc: 'Binary & 14-class confidence' },
  { key: 'triage', step: 'STAGE 04', title: 'Risk & Alert Triage', desc: 'Severity scoring & XAI weights' },
  { key: 'audit', step: 'STAGE 05', title: 'Incident Audit Log', desc: 'Acknowledged & resolved trail' },
]

function RiskGauge({ score, severity }: { score: number; severity: AlertSeverity }) {
  const radius = 31
  const circumference = 2 * Math.PI * radius
  const clamped = Math.max(0, Math.min(100, score))
  const offset = circumference - (clamped / 100) * circumference
  const color =
    severity === 'CRITICAL'
      ? '#f43f5e'
      : severity === 'HIGH'
        ? '#fb923c'
        : severity === 'MEDIUM'
          ? '#facc15'
          : '#38bdf8'

  return (
    <div className="gauge-ring">
      <svg width="78" height="78" viewBox="0 0 78 78">
        <circle cx="39" cy="39" r={radius} fill="none" stroke="rgba(148,163,184,0.16)" strokeWidth="6" />
        <circle
          cx="39"
          cy="39"
          r={radius}
          fill="none"
          stroke={color}
          strokeWidth="6"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          style={{ transition: 'stroke-dashoffset 0.55s cubic-bezier(0.22, 1, 0.36, 1)' }}
        />
      </svg>
      <div className="gauge-center">
        <strong style={{ color }}>{clamped.toFixed(0)}</strong>
        <span>RISK</span>
      </div>
    </div>
  )
}

export default function App() {
  const [stage, setStage] = useState<Stage>('posture')
  const [analyst, setAnalyst] = useState('Harieshwar')
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  // Core SOC state
  const [metrics, setMetrics] = useState<OverviewMetrics | null>(null)
  const [summary, setSummary] = useState<AlertSummary | null>(null)
  const [openQueue, setOpenQueue] = useState<SecurityAlert[]>([])
  const [historyItems, setHistoryItems] = useState<SecurityAlert[]>([])
  const [sevFilter, setSevFilter] = useState<AlertSeverity | ''>('')
  const [selectedAlert, setSelectedAlert] = useState<SecurityAlert | null>(null)

  const [detections, setDetections] = useState<DetectionItem[]>([])
  const [detFilter, setDetFilter] = useState<'ATTACK' | 'BENIGN' | ''>('')
  const [detQuery, setDetQuery] = useState('')

  // Drag-and-drop CSV upload state
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [labelColumn, setLabelColumn] = useState('Label')
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null)
  const [uploading, setUploading] = useState(false)

  // Live traffic replay state
  const [replayPath, setReplayPath] = useState('data/uploads/mixed_attacks.csv')
  const [replayInterval, setReplayInterval] = useState(0.2)
  const [replayLimit, setReplayLimit] = useState(25)
  const [replayJob, setReplayJob] = useState<JobStatus | null>(null)

  // Keyboard shortcuts: press 1-5 to switch stages cleanly
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const tag = (e.target as HTMLElement)?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      if (e.key >= '1' && e.key <= '5') {
        const next = STAGES[Number(e.key) - 1]
        if (next) setStage(next.key)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  const refreshAll = useCallback(async () => {
    try {
      await api.health()
      setApiOnline(true)
      const [ov, sum, detRes, qRes, hRes] = await Promise.all([
        api.overview(),
        api.alertSummary(),
        api.detections(detFilter || undefined),
        api.priorityQueue(sevFilter || undefined),
        api.alertHistory(),
      ])
      setMetrics(ov)
      setSummary(sum)
      setDetections(detRes.items)
      setOpenQueue(qRes.queue)
      setHistoryItems(hRes.items)
      setSelectedAlert((prev) => {
        if (!qRes.queue.length) return null
        if (!prev) return qRes.queue[0]
        return qRes.queue.find((item) => item.id === prev.id) ?? qRes.queue[0]
      })
      setError('')
    } catch (e) {
      setApiOnline(false)
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [sevFilter, detFilter])

  useEffect(() => {
    refreshAll()
    const timer = setInterval(refreshAll, 5000)
    return () => clearInterval(timer)
  }, [refreshAll])

  // Poll batch job
  useEffect(() => {
    const runningId =
      activeJob && (activeJob.status === 'pending' || activeJob.status === 'running')
        ? activeJob.job_id
        : null
    if (!runningId) return
    const id = setInterval(async () => {
      const updated = await api.getJob(runningId)
      setActiveJob(updated)
      if (updated.status === 'completed' || updated.status === 'failed') {
        refreshAll()
      }
    }, 1000)
    return () => clearInterval(id)
  }, [activeJob, refreshAll])

  // Poll replay job
  useEffect(() => {
    const runningId =
      replayJob && (replayJob.status === 'pending' || replayJob.status === 'running')
        ? replayJob.job_id
        : null
    if (!runningId) return
    const id = setInterval(async () => {
      const updated = await api.getJob(runningId)
      setReplayJob(updated)
      refreshAll()
    }, 800)
    return () => clearInterval(id)
  }, [replayJob, refreshAll])

  const filteredDetections = useMemo(() => {
    const q = detQuery.trim().toLowerCase()
    if (!q) return detections
    return detections.filter(
      (d) =>
        d.multiclass_prediction.toLowerCase().includes(q) ||
        d.source_mode.toLowerCase().includes(q) ||
        String(d.id).includes(q)
    )
  }, [detections, detQuery])

  async function handleBatchUpload(e: React.FormEvent) {
    e.preventDefault()
    if (!selectedFile) return
    setUploading(true)
    setNotice('')
    try {
      const res = await api.uploadBatchCsv(selectedFile, labelColumn)
      const job = await api.getJob(res.job_id)
      setActiveJob(job)
      setNotice(`Validated "${selectedFile.name}" and queued batch detection job.`)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setUploading(false)
    }
  }

  async function triggerReplay(path = replayPath, interval = replayInterval, limit = replayLimit) {
    setNotice('')
    try {
      const res = await api.startReplay(path, interval, limit)
      const job = await api.getJob(res.job_id)
      setReplayJob(job)
      setNotice(`Started live flow replay (${limit} flows from ${path}).`)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  async function handleAck(alertId: number) {
    await api.acknowledgeAlert(alertId, analyst, 'Acknowledged via SOC Console')
    setNotice(`Alert #${alertId} acknowledged by ${analyst}.`)
    refreshAll()
  }

  async function handleAckAllOpen() {
    const targets = openQueue.filter((a) => a.status === 'open')
    if (!targets.length) return
    await Promise.all(
      targets.map((a) => api.acknowledgeAlert(a.id, analyst, 'Bulk acknowledged via SOC Console'))
    )
    setNotice(`Acknowledged ${targets.length} open alerts as ${analyst}.`)
    refreshAll()
  }

  async function handleResolve(alertId: number, resolution: 'resolved' | 'false_positive') {
    await api.resolveAlert(alertId, analyst, resolution, `Marked ${resolution} via SOC Console`)
    setNotice(`Alert #${alertId} marked as ${resolution.replace('_', ' ')}.`)
    refreshAll()
  }

  return (
    <main className="shell">
      {/* Top Command Bar */}
      <header className="topbar">
        <div className="brand-wrap">
          <div className="brand">
            <span className={`pulse ${apiOnline === false ? 'pulse-err' : ''}`} />
            CLOUD NIDS · RESEARCH &amp; SOC CONSOLE
          </div>
          <div className="brand-sub">
            Rigorous Dataset Validation, Multi-Model Intrusion Detection &amp; Risk-Aware Alerting
          </div>
        </div>

        <div className="top-controls">
          <span className="kbd-hint" title="Press keys 1–5 to jump between stages">
            KEYS 1–5
          </span>
          <label className="analyst-box">
            <span>ANALYST</span>
            <input value={analyst} onChange={(e) => setAnalyst(e.target.value)} />
          </label>
          <span className={`status-chip ${apiOnline ? 'online' : ''}`}>
            AWS ap-south-2 · {apiOnline ? 'API ONLINE' : 'CONNECTING'}
          </span>
        </div>
      </header>

      {/* 5-Stage Guided Pipeline Navigation */}
      <nav className="pipeline-nav" aria-label="NIDS Workflow Stages">
        {STAGES.map((s) => {
          const openCount = summary?.by_status.open ?? 0
          const badge =
            s.key === 'triage'
              ? `${openCount} OPEN`
              : s.key === 'detections'
                ? `${metrics?.total_events ?? 0}`
                : s.key === 'audit'
                  ? `${historyItems.length}`
                  : null
          return (
            <button
              key={s.key}
              className={`stage-card ${stage === s.key ? 'active' : ''}`}
              onClick={() => setStage(s.key)}
            >
              <div className="stage-step">
                <span>{s.step}</span>
                {badge && (
                  <span className={`stage-badge ${s.key === 'triage' && openCount > 0 ? 'crit' : ''}`}>
                    {badge}
                  </span>
                )}
              </div>
              <div className="stage-title">{s.title}</div>
              <div className="stage-desc">{s.desc}</div>
            </button>
          )
        })}
      </nav>

      {error && (
        <div className="banner-err">
          <span>Connection notice: {error}</span>
          <button className="btn-sm" onClick={() => setError('')}>
            Dismiss
          </button>
        </div>
      )}
      {notice && (
        <div className="banner-ok">
          <span>{notice}</span>
          <button className="btn-sm" onClick={() => setNotice('')}>
            Dismiss
          </button>
        </div>
      )}

      {/* Executive KPI Strip */}
      <section className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">FLOWS ANALYZED</span>
          <strong className="kpi-value">{metrics?.total_events ?? 0}</strong>
          <span className="kpi-foot">{metrics?.attack_rate_pct ?? 0}% malicious traffic rate</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">INTRUSIONS DETECTED</span>
          <strong className="kpi-value txt-danger">{metrics?.attack_events ?? 0}</strong>
          <span className="kpi-foot">{metrics?.benign_events ?? 0} verified benign flows</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">CRITICAL OPEN ALERTS</span>
          <strong className="kpi-value txt-danger">
            {summary?.open_by_severity.CRITICAL ?? 0}
          </strong>
          <span className="kpi-foot">{summary?.open_by_severity.HIGH ?? 0} HIGH priority open</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">TRIAGED &amp; RESOLVED</span>
          <strong className="kpi-value txt-ok">
            {(summary?.by_status.acknowledged ?? 0) + (summary?.by_status.resolved ?? 0)}
          </strong>
          <span className="kpi-foot">{summary?.by_status.open ?? 0} awaiting analyst review</span>
        </div>
      </section>

      {/* STAGE 01: SECURITY POSTURE */}
      {stage === 'posture' && (
        <div key="posture" className="stack-lg stage-animate">
          {metrics && metrics.total_events > 0 ? (
            <ChartsPanel metrics={metrics} />
          ) : (
            <div className="panel empty-state">
              <h3>No Traffic Flows Ingested Yet</h3>
              <p>
                Run a simulated CIC-IDS2017 attack stream or upload a CSV dataset to populate live
                detection charts and risk alerts.
              </p>
              <button
                className="btn-primary"
                onClick={() => triggerReplay('data/uploads/mixed_attacks.csv', 0.15, 25)}
              >
                Run Sample Attack Stream (25 Flows)
              </button>
            </div>
          )}

          <div className="panel">
            <div className="panel-head">
              <div>
                <h3>Recent Ingestion &amp; Detection Runs</h3>
                <p className="panel-sub">
                  Batch CSV validations and real-time flow replay sessions persisted to PostgreSQL 16
                </p>
              </div>
              <button className="btn-secondary" onClick={() => setStage('validation')}>
                + New Dataset / Replay
              </button>
            </div>

            {metrics && metrics.recent_jobs.length > 0 ? (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Job ID</th>
                      <th>Mode</th>
                      <th>Dataset Source</th>
                      <th>Status</th>
                      <th>Processed</th>
                      <th>Attacks / Benign</th>
                    </tr>
                  </thead>
                  <tbody>
                    {metrics.recent_jobs.map((j) => (
                      <tr key={j.job_id}>
                        <td className="mono">{j.job_id.slice(0, 8)}…</td>
                        <td>{j.job_type}</td>
                        <td>{j.source_filename ?? 'Stream Replay'}</td>
                        <td>
                          <span className={`pill pill-${j.status}`}>{j.status}</span>
                        </td>
                        <td className="mono">{j.processed_records}</td>
                        <td className="mono">
                          <span className="txt-danger">{j.attack_count}</span> / {j.benign_count}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty-state">No ingestion jobs recorded yet.</div>
            )}
          </div>
        </div>
      )}

      {/* STAGE 02: DATASET VALIDATION & STREAM REPLAY */}
      {stage === 'validation' && (
        <div key="validation" className="split-2 stage-animate">
          <div className="panel">
            <div className="panel-head">
              <div>
                <h3>Rigorous CSV Dataset Validation</h3>
                <p className="panel-sub">
                  Objective 1: Schema check (49 features), duplicates, missing values &amp; label audit
                </p>
              </div>
              <span className="mono-tag">BATCH INFERENCE</span>
            </div>

            <form className="form-stack" onSubmit={handleBatchUpload}>
              <div
                className={`dropzone ${isDragging ? 'dragging' : ''}`}
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault()
                  setIsDragging(true)
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault()
                  setIsDragging(false)
                  const dropped = e.dataTransfer.files?.[0]
                  if (dropped) setSelectedFile(dropped)
                }}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".csv"
                  style={{ display: 'none' }}
                  onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
                />
                <div className="dropzone-title">
                  {selectedFile ? selectedFile.name : 'Drop CIC-IDS2017 CSV here or click to browse'}
                </div>
                <div className="dropzone-sub">
                  {selectedFile
                    ? `${(selectedFile.size / 1024).toFixed(1)} KB ready for schema & leakage validation`
                    : 'Supports up to 100 MB · Automated 49-feature schema & duplicate verification'}
                </div>
              </div>

              <div className="field">
                <label htmlFor="label-col">GROUND TRUTH LABEL COLUMN (OPTIONAL)</label>
                <input
                  id="label-col"
                  type="text"
                  value={labelColumn}
                  onChange={(e) => setLabelColumn(e.target.value)}
                  placeholder="Label"
                />
              </div>

              <button className="btn-primary" type="submit" disabled={uploading || !selectedFile}>
                {uploading ? 'Validating & Running Models…' : 'Validate Dataset & Run Detection'}
              </button>
            </form>

            {activeJob && (
              <div className="job-box">
                <div className="panel-head" style={{ marginBottom: 8 }}>
                  <strong className="mono">JOB {activeJob.job_id.slice(0, 12)}</strong>
                  <span className={`pill pill-${activeJob.status}`}>{activeJob.status}</span>
                </div>
                <p className="mono">
                  Processed {activeJob.processed_records} / {activeJob.total_records} · Attacks:{' '}
                  <span className="txt-danger">{activeJob.attack_count}</span> · Benign:{' '}
                  {activeJob.benign_count}
                </p>
                {activeJob.error_message && <p className="txt-danger">{activeJob.error_message}</p>}
                {activeJob.validation_report && (
                  <div className="report-grid">
                    <div className="metric-mini">
                      <span>DIMENSIONS</span>
                      <strong>
                        {activeJob.validation_report.row_count} ×{' '}
                        {activeJob.validation_report.column_count}
                      </strong>
                    </div>
                    <div className="metric-mini">
                      <span>DUPLICATES FOUND</span>
                      <strong>{activeJob.validation_report.duplicate_row_count}</strong>
                    </div>
                    <div className="metric-mini">
                      <span>AUDIT WARNINGS</span>
                      <strong>{activeJob.validation_report.warnings.length}</strong>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="panel">
            <div className="panel-head">
              <div>
                <h3>Live Traffic Stream Simulator</h3>
                <p className="panel-sub">
                  Objective 2: Replay packet flow records sequentially with real-time alerting
                </p>
              </div>
              <span className="mono-tag">STREAMING</span>
            </div>

            <form
              className="form-stack"
              onSubmit={(e) => {
                e.preventDefault()
                triggerReplay()
              }}
            >
              <div className="field">
                <label htmlFor="replay-path">SERVER DATASET PATH</label>
                <input
                  id="replay-path"
                  type="text"
                  value={replayPath}
                  onChange={(e) => setReplayPath(e.target.value)}
                  required
                />
              </div>

              <div className="field-grid">
                <div className="field">
                  <label htmlFor="replay-int">INTERVAL (SEC)</label>
                  <input
                    id="replay-int"
                    type="number"
                    step="0.05"
                    min="0"
                    max="5"
                    value={replayInterval}
                    onChange={(e) => setReplayInterval(Number(e.target.value))}
                  />
                </div>
                <div className="field">
                  <label htmlFor="replay-lim">MAX FLOWS</label>
                  <input
                    id="replay-lim"
                    type="number"
                    min="1"
                    max="500"
                    value={replayLimit}
                    onChange={(e) => setReplayLimit(Number(e.target.value))}
                  />
                </div>
              </div>

              <button className="btn-primary" type="submit">
                Start Live Stream Replay
              </button>
            </form>

            {replayJob && (
              <div className="job-box">
                <div className="panel-head" style={{ marginBottom: 8 }}>
                  <strong className="mono">STREAM {replayJob.job_id.slice(0, 12)}</strong>
                  <span className={`pill pill-${replayJob.status}`}>{replayJob.status}</span>
                </div>
                <p className="mono">
                  Streamed {replayJob.processed_records} flows · Attacks:{' '}
                  <span className="txt-danger">{replayJob.attack_count}</span> · Benign:{' '}
                  {replayJob.benign_count}
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* STAGE 03: DUAL-MODEL DETECTIONS */}
      {stage === 'detections' && (
        <div key="detections" className="panel stage-animate">
          <div className="panel-head">
            <div>
              <h3>Multi-Model Flow Classification Log</h3>
              <p className="panel-sub">
                Dual-stage inference: Binary anomaly gate + 14-class attack family classifier
              </p>
            </div>
            <div className="filter-bar">
              <input
                type="text"
                value={detQuery}
                onChange={(e) => setDetQuery(e.target.value)}
                placeholder="Search threat or ID…"
                style={{ width: 185, padding: '7px 11px' }}
              />
              {(['', 'ATTACK', 'BENIGN'] as const).map((f) => (
                <button
                  key={f || 'ALL'}
                  className={`chip ${detFilter === f ? 'chip-on' : ''}`}
                  onClick={() => setDetFilter(f)}
                >
                  {f || 'All Flows'}
                </button>
              ))}
            </div>
          </div>

          {filteredDetections.length > 0 ? (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Flow ID</th>
                    <th>Ingestion</th>
                    <th>Binary Gate</th>
                    <th>Binary Conf.</th>
                    <th>Attack Family</th>
                    <th>Class Conf.</th>
                    <th>Ground Truth</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredDetections.map((d) => (
                    <tr key={d.id}>
                      <td className="mono">#{d.id}</td>
                      <td>{d.source_mode}</td>
                      <td>
                        <span
                          className={
                            d.binary_prediction === 'ATTACK'
                              ? 'sev sev-CRITICAL'
                              : 'pill pill-completed'
                          }
                        >
                          {d.binary_prediction}
                        </span>
                      </td>
                      <td className="mono">{(d.binary_confidence * 100).toFixed(1)}%</td>
                      <td>
                        <strong>{d.multiclass_prediction}</strong>
                      </td>
                      <td className="mono">{(d.multiclass_confidence * 100).toFixed(1)}%</td>
                      <td className="mono">{d.ground_truth_label ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="empty-state">No flow detections match the current filter.</div>
          )}
        </div>
      )}

      {/* STAGE 04: RISK SCORING & PRIORITY TRIAGE */}
      {stage === 'triage' && (
        <div key="triage" className="split-2 stage-animate">
          <div className="panel">
            <div className="panel-head">
              <div>
                <h3>Risk-Prioritized Alert Queue</h3>
                <p className="panel-sub">
                  Click any alert row to inspect its risk score breakdown &amp; recommended mitigation
                </p>
              </div>
              <div className="filter-bar">
                {openQueue.some((a) => a.status === 'open') && (
                  <button className="btn-secondary" onClick={handleAckAllOpen}>
                    Ack All Open
                  </button>
                )}
                <select
                  value={sevFilter}
                  onChange={(e) => setSevFilter(e.target.value as AlertSeverity | '')}
                >
                  <option value="">All Severities</option>
                  <option value="CRITICAL">CRITICAL</option>
                  <option value="HIGH">HIGH</option>
                  <option value="MEDIUM">MEDIUM</option>
                  <option value="LOW">LOW</option>
                </select>
              </div>
            </div>

            {openQueue.length > 0 ? (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Alert</th>
                      <th>Severity</th>
                      <th>Risk</th>
                      <th>Threat</th>
                      <th>Triage Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {openQueue.map((a) => (
                      <tr
                        key={a.id}
                        className={selectedAlert?.id === a.id ? 'row-selected' : ''}
                        onClick={() => setSelectedAlert(a)}
                        style={{ cursor: 'pointer' }}
                      >
                        <td className="mono">#{a.id}</td>
                        <td>
                          <span className={`sev sev-${a.severity}`}>{a.severity}</span>
                        </td>
                        <td className="mono">
                          <strong>{a.risk_score.toFixed(1)}</strong>
                        </td>
                        <td>{a.threat_category}</td>
                        <td className="btn-group" onClick={(e) => e.stopPropagation()}>
                          {a.status === 'open' && (
                            <button className="btn-sm btn-ack" onClick={() => handleAck(a.id)}>
                              Ack
                            </button>
                          )}
                          <button
                            className="btn-sm btn-res"
                            onClick={() => handleResolve(a.id, 'resolved')}
                          >
                            Resolve
                          </button>
                          <button
                            className="btn-sm btn-fp"
                            onClick={() => handleResolve(a.id, 'false_positive')}
                          >
                            FP
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="empty-state">All alerts in this severity filter have been triaged.</div>
            )}
          </div>

          {/* Risk & Confidence Explainability Card */}
          <div className="panel">
            <div className="panel-head">
              <div>
                <h3>Risk &amp; Confidence Breakdown</h3>
                <p className="panel-sub">
                  Objective 3 &amp; 4: Transparent scoring rationale behind alert severity
                </p>
              </div>
              {selectedAlert && (
                <span className={`sev sev-${selectedAlert.severity}`}>ALERT #{selectedAlert.id}</span>
              )}
            </div>

            {selectedAlert ? (
              <div className="form-stack">
                <div className="risk-hero">
                  <RiskGauge score={selectedAlert.risk_score} severity={selectedAlert.severity} />
                  <div>
                    <span className="kpi-label">THREAT CLASSIFICATION</span>
                    <div style={{ fontSize: 19, fontWeight: 800, marginTop: 2 }}>
                      {selectedAlert.threat_category}
                    </div>
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 2 }}>
                      Priority Rank #{selectedAlert.priority_rank} · Status:{' '}
                      <strong>{selectedAlert.status.toUpperCase()}</strong>
                    </div>
                  </div>
                </div>

                <div className="report-grid">
                  <div className="metric-mini">
                    <span>BASE WEIGHT</span>
                    <strong>{selectedAlert.score_breakdown.category_base_weight}</strong>
                  </div>
                  <div className="metric-mini">
                    <span>CONFIDENCE PTS</span>
                    <strong>+{selectedAlert.score_breakdown.confidence_points}</strong>
                  </div>
                  <div className="metric-mini">
                    <span>CONSENSUS PTS</span>
                    <strong>+{selectedAlert.score_breakdown.consensus_points}</strong>
                  </div>
                </div>

                <div className="bar-list">
                  <div>
                    <div className="bar-meta">
                      <span>Binary Attack Probability</span>
                      <span className="mono">
                        {(selectedAlert.score_breakdown.attack_probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill fill-attack"
                        style={{
                          width: `${Math.min(100, selectedAlert.score_breakdown.attack_probability * 100)}%`,
                        }}
                      />
                    </div>
                  </div>

                  <div>
                    <div className="bar-meta">
                      <span>Multiclass Threat Confidence</span>
                      <span className="mono">
                        {(selectedAlert.score_breakdown.multiclass_confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="bar-track">
                      <div
                        className="bar-fill fill-benign"
                        style={{
                          width: `${Math.min(100, selectedAlert.score_breakdown.multiclass_confidence * 100)}%`,
                        }}
                      />
                    </div>
                  </div>
                </div>

                <div className="job-box" style={{ marginTop: 4 }}>
                  <span className="kpi-label">RECOMMENDED PLAYBOOK ACTION</span>
                  <p style={{ margin: '6px 0 0', fontSize: 13 }}>
                    {selectedAlert.recommended_action}
                  </p>
                </div>
              </div>
            ) : (
              <div className="empty-state">Select an alert on the left to inspect its score.</div>
            )}
          </div>
        </div>
      )}

      {/* STAGE 05: INCIDENT AUDIT TRAIL */}
      {stage === 'audit' && (
        <div key="audit" className="panel stage-animate">
          <div className="panel-head">
            <div>
              <h3>Security Incident &amp; Mobile Alert Audit Trail</h3>
              <p className="panel-sub">
                Objective 5: Complete lifecycle log of critical notifications, acknowledgements &amp; resolutions
              </p>
            </div>
            <span className="mono-tag">{historyItems.length} TOTAL RECORDS</span>
          </div>

          {historyItems.length > 0 ? (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Alert ID</th>
                    <th>Severity</th>
                    <th>Risk</th>
                    <th>Threat Category</th>
                    <th>Lifecycle Status</th>
                    <th>Analyst</th>
                    <th>Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {historyItems.map((h) => (
                    <tr key={h.id}>
                      <td className="mono">#{h.id}</td>
                      <td>
                        <span className={`sev sev-${h.severity}`}>{h.severity}</span>
                      </td>
                      <td className="mono">{h.risk_score.toFixed(1)}</td>
                      <td>{h.threat_category}</td>
                      <td>
                        <span className={`pill pill-${h.status}`}>{h.status}</span>
                      </td>
                      <td>{h.acknowledged_by ?? '—'}</td>
                      <td style={{ color: 'var(--text-secondary)' }}>{h.analyst_notes ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="empty-state">No alert audit history recorded yet.</div>
          )}
        </div>
      )}

      <footer>
        <span>CLOUD NIDS · IEEE RESEARCH ARCHITECTURE</span>
        <span>ENDPOINT: {API_BASE || 'SAME-ORIGIN PROXY'} · AWS ap-south-2</span>
      </footer>
    </main>
  )
}
