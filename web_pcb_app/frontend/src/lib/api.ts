import type {
  AnalyticsResponse,
  DefectInfo,
  InspectionRecord,
  MetaResponse,
  SampleItem,
} from '../types'

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const d = await res.json()
      if (d?.detail) detail = d.detail
    } catch {
      // ignore
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  getMeta: () => req<MetaResponse>('/api/meta'),
  getGuide: () => req<{ items: DefectInfo[] }>('/api/guide'),
  getSamples: (split: 'test' | 'val', classFilter = 'all', search = '', limit = 18) =>
    req<{ split: string; total: number; items: SampleItem[] }>(
      `/api/samples/${split}?class_filter=${encodeURIComponent(classFilter)}&search=${encodeURIComponent(
        search
      )}&limit=${limit}`
    ),
  inspect: (fd: FormData) => req<InspectionRecord>('/api/inspect', { method: 'POST', body: fd }),
  batch: (fd: FormData) =>
    req<{
      batch_id: string
      engine: string
      total_images: number
      total_defects: number
      verdict_counts: { PASS: number; WARNING: number; FAIL: number }
      pass_rate: number
      items: InspectionRecord[]
    }>('/api/batch', { method: 'POST', body: fd }),
  getAnalytics: () => req<AnalyticsResponse>('/api/analytics'),
  getInspections: (search = '', verdict = 'all', engine = 'all', defectClass = 'all') =>
    req<{ total: number; items: InspectionRecord[] }>(
      `/api/inspections?search=${encodeURIComponent(search)}&verdict=${encodeURIComponent(
        verdict
      )}&engine=${encodeURIComponent(engine)}&defect_class=${encodeURIComponent(defectClass)}`
    ),
  deleteInspection: (id: string) =>
    req<{ deleted: boolean; id: string }>(`/api/inspections/${id}`, { method: 'DELETE' }),
}

export function fmtTime(iso: string | null | undefined): string {
  if (!iso) return '—'
  try {
    return new Date(iso).toLocaleString('vi-VN', {
      day: '2-digit',
      month: '2-digit',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return iso
  }
}

export function severityBadge(sev: string): { label: string; cls: string } {
  if (sev === 'critical')
    return {
      label: 'Nghiêm trọng',
      cls: 'bg-red-500/15 text-red-600 dark:text-red-400 border-red-500/30',
    }
  if (sev === 'major')
    return {
      label: 'Trung bình–Nặng',
      cls: 'bg-amber-500/15 text-amber-700 dark:text-amber-400 border-amber-500/30',
    }
  return {
    label: 'Nhẹ',
    cls: 'bg-sky-500/15 text-sky-700 dark:text-sky-400 border-sky-500/30',
  }
}
