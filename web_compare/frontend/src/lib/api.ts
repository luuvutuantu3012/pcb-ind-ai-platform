import type { ComparisonRecord, OverviewData, SampleItem, UnifiedBenchmark } from '../types'
import { staticCompareApi } from './staticEngine'

export const IS_STATIC_MODE = (import.meta as any).env?.VITE_STATIC_MODE === 'true'

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const data = await res.json()
      if (data?.detail) detail = data.detail
    } catch {
      // ignore
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  getOverview: () => (IS_STATIC_MODE ? staticCompareApi.getOverview() : req<OverviewData>('/api/overview')),
  getBenchmark: () =>
    IS_STATIC_MODE
      ? staticCompareApi.getBenchmark()
      : req<{
          benchmark: UnifiedBenchmark | null
          job: { running: boolean; progress: number; message: string; error: string | null }
        }>('/api/benchmark'),
  runBenchmark: (splits = 'test,val') =>
    IS_STATIC_MODE
      ? staticCompareApi.runBenchmark()
      : req<{ started: boolean; job: any }>(`/api/benchmark/run?splits=${encodeURIComponent(splits)}`, {
          method: 'POST',
        }),
  getSamples: (split: 'test' | 'val', classFilter = 'all', search = '', limit = 36, offset = 0) =>
    IS_STATIC_MODE
      ? staticCompareApi.getSamples(split, classFilter, search, limit, offset)
      : req<{ split: string; total: number; items: SampleItem[] }>(
          `/api/samples/${split}?class_filter=${encodeURIComponent(classFilter)}&search=${encodeURIComponent(
            search
          )}&limit=${limit}&offset=${offset}`
        ),
  compare: (formData: FormData) =>
    IS_STATIC_MODE
      ? staticCompareApi.compare(formData)
      : req<ComparisonRecord>('/api/compare', {
          method: 'POST',
          body: formData,
        }),
  getComparisons: (search = '', mode = 'all', limit = 100) =>
    IS_STATIC_MODE
      ? staticCompareApi.getComparisons(search, mode, limit)
      : req<{ total: number; items: ComparisonRecord[] }>(
          `/api/comparisons?search=${encodeURIComponent(search)}&mode=${encodeURIComponent(mode)}&limit=${limit}`
        ),
  getComparison: (id: string) =>
    IS_STATIC_MODE ? staticCompareApi.getComparison(id) : req<ComparisonRecord>(`/api/comparisons/${id}`),
  deleteComparison: (id: string) =>
    IS_STATIC_MODE
      ? staticCompareApi.deleteComparison(id)
      : req<{ deleted: boolean; id: string }>(`/api/comparisons/${id}`, { method: 'DELETE' }),
}

export function fmtPct(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${(v * 100).toFixed(digits)}%`
}

export function fmtMs(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${v.toFixed(2)} ms`
}

export function fmtParams(v: number | null | undefined): string {
  if (!v) return '—'
  return `${(v / 1_000_000).toFixed(2)}M`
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
      second: '2-digit',
    })
  } catch {
    return iso
  }
}
