import { useCallback, useEffect, useState } from 'react'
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

type Tab = 'overview' | 'alerts' | 'upload' | 'replay' | 'detections'

export default function App() {
  const [tab, setTab] = useState<Tab>('overview')
  const [analyst, setAnalyst] = useState('Harieshwar')
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [error, setError] = useState('')

  // Shared SOC state
  const [metrics, setMetrics] = useState<OverviewMetrics | null>(null)
  const [summary, setSummary] = useState<AlertSummary | null>(null)
  const [alerts, setAlerts] = useState<SecurityAlert[]>([])
  const [alertView, setAlertView] = useState<'queue' | 'history'>('queue')
  const [sevFilter, setSevFilter] = useState<AlertSeverity | ''>('')
  const [detections, setDetections] = useState<DetectionItem[]>([])
  const [detFilter, setDetFilter] = useState<'ATTACK' | 'BENIGN' | ''>('')

  // Batch upload state
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [labelColumn, setLabelColumn] = useState('Label')
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null)
  const [uploading, setUploading] = useState(false)

  // Stream replay state
  const [replayPath, setReplayPath] = useState('data/uploads/mixed_attacks.csv')
  const [replayInterval, setReplayInterval] = useState(0.25)
  const [replayLimit, setReplayLimit] = useState(20)
  const [replayJob, setReplayJob] = useState<JobStatus | null>(null)

  const refreshAll = useCallback(async () => {
    try {
      await api.health()
      setApiOnline(true)
      const [ov, sum, detRes] = await Promise.all([
        api.overview(),
        api.alertSummary(),
        api.detections(detFilter || undefined),
      ])
      setMetrics(ov)
      setSummary(sum)
      setDetections(detRes.items)

      if (alertView === 'queue') {
        const q = await api.priorityQueue(sevFilter || undefined)
        setAlerts(q.queue)
      } else {
        const h = await api.alertHistory()
        setAlerts(h.items)
      }
      setError('')
    } catch (e) {
      setApiOnline(false)
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [alertView, sevFilter, detFilter])

  useEffect(() => {
    refreshAll()
    const timer = setInterval(refreshAll, 4000)
    return () => clearInterval(timer)
  }, [refreshAll])

  // Poll active batch or replay jobs while running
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

  async function handleBatchUpload(e: React.FormEvent) {
    e.preventDefault()
    if (!selectedFile) return
    setUploading(true)
    try {
      const res = await api.uploadBatchCsv(selectedFile, labelColumn)
      const job = await api.getJob(res.job_id)
      setActiveJob(job)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setUploading(false)
    }
  }

  async function handleStartReplay(e: React.FormEvent) {
    e.preventDefault()
    try {
      const res = await api.startReplay(replayPath, replayInterval, replayLimit)
      const job = await api.getJob(res.job_id)
      setReplayJob(job)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  async function handleAck(alertId: number) {
    await api.acknowledgeAlert(alertId, analyst, 'Acknowledged via SOC Dashboard')
    refreshAll()
  }

  async function handleResolve(alertId: number, resolution: 'resolved' | 'false_positive') {
    await api.resolveAlert(alertId, analyst, resolution, `Marked ${resolution} via SOC Dashboard`)
    refreshAll()
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brand">
          <span className={`pulse ${apiOnline === false ? 'pulse-err' : ''}`} />
          CLOUD NIDS · SOC CONSOLE
        </div>
        <div className="top-controls">
          <label className="analyst-box">
            <span>ANALYST</span>
            <input value={analyst} onChange={(e) => setAnalyst(e.target.value)} />
          </label>
          <span className="env">AWS ap-south-2 · {apiOnline ? 'ONLINE' : 'OFFLINE'}</span>
        </div>
      </header>

      <nav className="tabs">
        {(
          [
            ['overview', '01 / Overview & Charts'],
            ['alerts', `02 / Alert Triage (${summary?.by_status.open ?? 0})`],
            ['upload', '03 / Dataset Upload'],
            ['replay', '04 / Traffic Replay'],
            ['detections', '05 / Detection Results'],
          ] as [Tab, string][]
        ).map(([key, label]) => (
          <button
            key={key}
            className={`tab-btn ${tab === key ? 'active' : ''}`}
            onClick={() => setTab(key)}
          >
            {label}
          </button>
        ))}
      </nav>

      {error && <div className="banner-err">API Error: {error}</div>}

      {/* KPI Strip */}
      <section className="kpi-grid">
        <div className="kpi-card">
          <span>FLOWS ANALYZED</span>
          <strong>{metrics?.total_events ?? 0}</strong>
          <small>{metrics?.attack_rate_pct ?? 0}% malicious rate</small>
        </div>
        <div className="kpi-card">
          <span>INTRUSIONS DETECTED</span>
          <strong className="txt-danger">{metrics?.attack_events ?? 0}</strong>
          <small>{metrics?.benign_events ?? 0} benign flows</small>
        </div>
        <div className="kpi-card">
          <span>OPEN CRITICAL ALERTS</span>
          <strong className="txt-danger">{summary?.open_by_severity.CRITICAL ?? 0}</strong>
          <small>{summary?.open_by_severity.HIGH ?? 0} HIGH priority open</small>
        </div>
        <div className="kpi-card">
          <span>ACKNOWLEDGED / RESOLVED</span>
          <strong className="txt-ok">
            {(summary?.by_status.acknowledged ?? 0) + (summary?.by_status.resolved ?? 0)}
          </strong>
          <small>{summary?.by_status.open ?? 0} awaiting triage</small>
        </div>
      </section>

      {tab === 'overview' && metrics && (
        <>
          <ChartsPanel metrics={metrics} />
          <div className="panel" style={{ marginTop: 16 }}>
            <div className="panel-head">
              <h3>Recent Detection Jobs</h3>
              <span className="mono-tag">POSTGRESQL PERSISTENCE</span>
            </div>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>Mode</th>
                  <th>Source</th>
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
                    <td>{j.source_filename ?? '—'}</td>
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
        </>
      )}

      {tab === 'alerts' && (
        <div className="panel">
          <div className="panel-head">
            <h3>Risk-Prioritized Incident Queue</h3>
            <div className="filter-bar">
              <button
                className={`chip ${alertView === 'queue' ? 'chip-on' : ''}`}
                onClick={() => setAlertView('queue')}
              >
                Active Queue
              </button>
              <button
                className={`chip ${alertView === 'history' ? 'chip-on' : ''}`}
                onClick={() => setAlertView('history')}
              >
                Full History
              </button>
              {alertView === 'queue' && (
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
              )}
            </div>
          </div>

          <table className="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Severity</th>
                <th>Risk</th>
                <th>Threat Category</th>
                <th>Recommended Action</th>
                <th>Status</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {alerts.map((a) => (
                <tr key={a.id}>
                  <td className="mono">#{a.id}</td>
                  <td>
                    <span className={`sev sev-${a.severity}`}>{a.severity}</span>
                  </td>
                  <td className="mono">
                    <strong>{a.risk_score.toFixed(1)}</strong>
                  </td>
                  <td>{a.threat_category}</td>
                  <td className="action-cell">{a.recommended_action}</td>
                  <td>
                    <span className={`pill pill-${a.status}`}>{a.status}</span>
                    {a.acknowledged_by && <div className="sub-note">by {a.acknowledged_by}</div>}
                  </td>
                  <td className="btn-group">
                    {a.status === 'open' && (
                      <button className="btn-sm btn-ack" onClick={() => handleAck(a.id)}>
                        Acknowledge
                      </button>
                    )}
                    {(a.status === 'open' || a.status === 'acknowledged') && (
                      <>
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
                          False Pos
                        </button>
                      </>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === 'upload' && (
        <div className="panel">
          <div className="panel-head">
            <h3>CSV Dataset Validation & Batch Inference</h3>
            <span className="mono-tag">MAX {100} MB</span>
          </div>
          <form className="form-row" onSubmit={handleBatchUpload}>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
              required
            />
            <input
              type="text"
              value={labelColumn}
              onChange={(e) => setLabelColumn(e.target.value)}
              placeholder="Label column (default: Label)"
            />
            <button className="btn-primary" type="submit" disabled={uploading || !selectedFile}>
              {uploading ? 'Uploading…' : 'Validate & Run Detection'}
            </button>
          </form>

          {activeJob && (
            <div className="job-box">
              <div className="job-header">
                <strong>Job {activeJob.job_id}</strong>
                <span className={`pill pill-${activeJob.status}`}>{activeJob.status}</span>
              </div>
              <p className="mono">
                Records: {activeJob.processed_records} / {activeJob.total_records} · Attacks:{' '}
                <span className="txt-danger">{activeJob.attack_count}</span> · Benign:{' '}
                {activeJob.benign_count}
              </p>
              {activeJob.error_message && <p className="txt-danger">{activeJob.error_message}</p>}
              {activeJob.validation_report && (
                <div className="report-grid">
                  <div>
                    <span>ROWS × COLS</span>
                    <strong>
                      {activeJob.validation_report.row_count} ×{' '}
                      {activeJob.validation_report.column_count}
                    </strong>
                  </div>
                  <div>
                    <span>DUPLICATES</span>
                    <strong>{activeJob.validation_report.duplicate_row_count}</strong>
                  </div>
                  <div>
                    <span>WARNINGS</span>
                    <strong>{activeJob.validation_report.warnings.length}</strong>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {tab === 'replay' && (
        <div className="panel">
          <div className="panel-head">
            <h3>Simulated Live Traffic Stream Replay</h3>
            <span className="mono-tag">FLOW-BY-FLOW INFERENCE</span>
          </div>
          <form className="form-row" onSubmit={handleStartReplay}>
            <input
              type="text"
              value={replayPath}
              onChange={(e) => setReplayPath(e.target.value)}
              placeholder="Server CSV path"
              style={{ flex: 2 }}
              required
            />
            <input
              type="number"
              step="0.05"
              min="0"
              max="5"
              value={replayInterval}
              onChange={(e) => setReplayInterval(Number(e.target.value))}
              title="Interval (seconds)"
            />
            <input
              type="number"
              min="1"
              max="500"
              value={replayLimit}
              onChange={(e) => setReplayLimit(Number(e.target.value))}
              title="Row limit"
            />
            <button className="btn-primary" type="submit">
              Start Stream Replay
            </button>
          </form>

          {replayJob && (
            <div className="job-box">
              <div className="job-header">
                <strong>Stream Job {replayJob.job_id}</strong>
                <span className={`pill pill-${replayJob.status}`}>{replayJob.status}</span>
              </div>
              <p className="mono">
                Streamed: {replayJob.processed_records} flows · Attacks Detected:{' '}
                <span className="txt-danger">{replayJob.attack_count}</span> · Benign:{' '}
                {replayJob.benign_count}
              </p>
            </div>
          )}
        </div>
      )}

      {tab === 'detections' && (
        <div className="panel">
          <div className="panel-head">
            <h3>Persisted Flow Detections</h3>
            <select
              value={detFilter}
              onChange={(e) => setDetFilter(e.target.value as 'ATTACK' | 'BENIGN' | '')}
            >
              <option value="">All Predictions</option>
              <option value="ATTACK">ATTACK Only</option>
              <option value="BENIGN">BENIGN Only</option>
            </select>
          </div>

          <table className="data-table">
            <thead>
              <tr>
                <th>Event ID</th>
                <th>Mode</th>
                <th>Binary</th>
                <th>Bin Conf</th>
                <th>Multiclass Threat</th>
                <th>Multi Conf</th>
                <th>Ground Truth</th>
              </tr>
            </thead>
            <tbody>
              {detections.map((d) => (
                <tr key={d.id}>
                  <td className="mono">#{d.id}</td>
                  <td>{d.source_mode}</td>
                  <td>
                    <span
                      className={
                        d.binary_prediction === 'ATTACK' ? 'sev sev-CRITICAL' : 'pill pill-completed'
                      }
                    >
                      {d.binary_prediction}
                    </span>
                  </td>
                  <td className="mono">{(d.binary_confidence * 100).toFixed(1)}%</td>
                  <td>{d.multiclass_prediction}</td>
                  <td className="mono">{(d.multiclass_confidence * 100).toFixed(1)}%</td>
                  <td className="mono">{d.ground_truth_label ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <footer>CLOUD NIDS PHASE 5 · API: {API_BASE} · HYDERABAD (ap-south-2)</footer>
    </main>
  )
}