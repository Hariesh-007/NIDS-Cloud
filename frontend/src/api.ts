export const API_BASE =
  import.meta.env.VITE_API_URL ??
  (import.meta.env.DEV ? 'http://localhost:8000' : '')
const V1 = `${API_BASE}/api/v1`

export type AlertSeverity = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW'
export type AlertStatus = 'open' | 'acknowledged' | 'resolved' | 'false_positive'

export interface SecurityAlert {
  id: number
  event_id: number  
  job_id: string | null
  threat_category: string
  severity: AlertSeverity
  priority_rank: number
  risk_score: number
  score_breakdown: {
    category_base_weight: number
    confidence_points: number
    consensus_points: number
    attack_probability: number
    multiclass_confidence: number
  }
  recommended_action: string
  status: AlertStatus
  acknowledged_by: string | null
  acknowledged_at: string | null
  resolved_at: string | null
  analyst_notes: string | null
  created_at: string
}

export interface DetectionItem {
  id: number
  job_id: string | null
  source_mode: string
  row_index: number | null
  binary_prediction: 'BENIGN' | 'ATTACK'
  binary_confidence: number
  multiclass_prediction: string
  multiclass_confidence: number
  ground_truth_label: string | null
  created_at: string
}

export interface JobStatus {
  job_id: string
  job_type: string
  status: 'pending' | 'running' | 'completed' | 'failed'
  source_filename: string | null
  total_records: number
  processed_records: number
  attack_count: number
  benign_count: number
  validation_report?: {
    row_count: number
    column_count: number
    duplicate_row_count: number
    warnings: string[]
    label_distribution?: Record<string, number>
  } | null
  error_message: string | null
  created_at: string
  completed_at: string | null
}

export interface OverviewMetrics {
  total_events: number
  attack_events: number
  benign_events: number
  attack_rate_pct: number
  category_breakdown: { category: string; count: number }[]
  severity_breakdown: Record<string, number>
  recent_jobs: JobStatus[]
}

export interface AlertSummary {
  total_alerts: number
  by_status: Record<AlertStatus, number>
  open_by_severity: Record<AlertSeverity, number>
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${V1}${path}`, init)
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }))
    throw new Error(err.detail || `Request failed (${res.status})`)
  }
  return res.json()
}

export const api = {
  health: () => fetch(`${API_BASE}/health`).then((r) => r.json()),
  overview: () => request<OverviewMetrics>('/metrics/overview'),
  alertSummary: () => request<AlertSummary>('/alerts/summary'),
  priorityQueue: (severity?: AlertSeverity) =>
    request<{ count: number; queue: SecurityAlert[] }>(
      `/alerts/priority-queue?limit=100${severity ? `&severity=${severity}` : ''}`
    ),
  alertHistory: (status?: AlertStatus) =>
    request<{ count: number; items: SecurityAlert[] }>(
      `/alerts/history?limit=100${status ? `&status=${status}` : ''}`
    ),
  acknowledgeAlert: (id: number, analyst: string, notes?: string) =>
    request<SecurityAlert>(`/alerts/${id}/acknowledge`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ analyst, notes: notes || null }),
    }),
  resolveAlert: (id: number, analyst: string, resolution: 'resolved' | 'false_positive', notes?: string) =>
    request<SecurityAlert>(`/alerts/${id}/resolve?resolution=${resolution}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ analyst, notes: notes || null }),
    }),
  detections: (binaryFilter?: 'ATTACK' | 'BENIGN') =>
    request<{ count: number; items: DetectionItem[] }>(
      `/detections?limit=100${binaryFilter ? `&binary_prediction=${binaryFilter}` : ''}`
    ),
  uploadBatchCsv: async (file: File, labelColumn = 'Label') => {
    const form = new FormData()
    form.append('file', file)
    form.append('label_column', labelColumn)
    return request<{ job_id: string; status: string; filename: string }>('/predict/batch', {
      method: 'POST',
      body: form,
    })
  },
  startReplay: (csvPath: string, intervalSeconds: number, limit: number) =>
    request<{ job_id: string; status: string; source: string }>('/replay/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        csv_path: csvPath,
        interval_seconds: intervalSeconds,
        limit,
        label_column: 'Label',
      }),
    }),
  getJob: (jobId: string) => request<JobStatus>(`/jobs/${jobId}`),
}