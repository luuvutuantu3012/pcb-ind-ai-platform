import React, { useCallback, useEffect, useState } from 'react'
import {
  Download,
  ExternalLink,
  FileJson,
  FileSpreadsheet,
  FileText,
  History,
  Loader2,
  Search,
  Trash2,
} from 'lucide-react'
import { api, fmtPct, fmtTime } from '../lib/api'
import { MODEL_COLORS, type ComparisonRecord } from '../types'

interface HistoryPageProps {
  legacyCount: number
  onOpenRecord: (rec: ComparisonRecord) => void
  onChanged: () => void
}

export const HistoryPage: React.FC<HistoryPageProps> = ({
  legacyCount,
  onOpenRecord,
  onChanged,
}) => {
  const [items, setItems] = useState<ComparisonRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState('')
  const [mode, setMode] = useState<'all' | 'live' | 'demo'>('all')
  const [deletingId, setDeletingId] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const res = await api.getComparisons(search, mode, 200)
      setItems(res.items)
    } finally {
      setLoading(false)
    }
  }, [search, mode])

  useEffect(() => {
    load()
  }, [load])

  const handleDelete = async (id: string) => {
    setDeletingId(id)
    try {
      await api.deleteComparison(id)
      setItems((prev) => prev.filter((x) => x.id !== id))
      onChanged()
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="space-y-5">
      <div className="glass-panel p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold flex items-center gap-2">
              <History className="w-5 h-5 text-cyan-400" />
              Lịch sử phiên so sánh & Xuất báo cáo
            </h2>
            <p className="text-xs text-slate-500">
              Lưu trữ bền vững bằng SQLite (<code className="font-mono">results/comparison/comparisons.db</code>). Có thêm{' '}
              <strong>{legacyCount}</strong> bản ghi kiểm tra đơn từ ứng dụng Streamlit cũ.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-400" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Tìm tên ảnh / mã..."
                className="pl-8 pr-3 py-1.5 rounded-lg text-xs bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
              />
            </div>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as any)}
              className="px-3 py-1.5 rounded-lg text-xs bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            >
              <option value="all">Mọi chế độ</option>
              <option value="live">Live GPU/CPU</option>
              <option value="demo">Demo mô phỏng</option>
            </select>
            <a
              href="/api/comparisons/export/csv"
              className="px-3 py-1.5 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-500 text-xs font-semibold flex items-center gap-1.5 transition"
            >
              <FileSpreadsheet className="w-3.5 h-3.5" />
              Xuất tất cả CSV
            </a>
          </div>
        </div>

        {loading ? (
          <div className="py-12 flex justify-center">
            <Loader2 className="w-6 h-6 animate-spin text-cyan-500" />
          </div>
        ) : items.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-300 dark:border-slate-700 p-10 text-center text-sm text-slate-500">
            Chưa có phiên so sánh nào được lưu. Hãy chạy so sánh ở tab <strong>So sánh trực tiếp</strong>!
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 uppercase tracking-wider text-slate-500 whitespace-nowrap">
                  <th className="py-2.5 px-2 text-left">Ảnh</th>
                  <th className="py-2.5 px-2 text-left">Tên / Mã phiên</th>
                  <th className="py-2.5 px-2 text-left">Thời gian</th>
                  <th className="py-2.5 px-2 text-center">Chế độ</th>
                  <th className="py-2.5 px-2 text-right">YOLO26n</th>
                  <th className="py-2.5 px-2 text-right">YOLOv8n</th>
                  <th className="py-2.5 px-2 text-right">YOLOv8s</th>
                  <th className="py-2.5 px-2 text-right">D-FINE-n</th>
                  <th className="py-2.5 px-2 text-right">Đồng thuận</th>
                  <th className="py-2.5 px-2 text-right">Thao tác / Xuất</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70 metric-value">
                {items.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="py-2 px-2">
                      {r.original_image_url ? (
                        <img
                          src={r.original_image_url}
                          alt={r.source_name}
                          className="w-10 h-10 rounded-lg object-cover bg-slate-950"
                        />
                      ) : (
                        <div className="w-10 h-10 rounded-lg bg-slate-800" />
                      )}
                    </td>
                    <td className="py-2 px-2">
                      <div className="font-semibold text-slate-800 dark:text-slate-100">{r.source_name}</div>
                      <div className="text-[10px] font-mono text-slate-500">
                        #{r.id} · conf={r.conf_threshold} · iou={r.iou_threshold}
                      </div>
                    </td>
                    <td className="py-2 px-2 text-slate-500 whitespace-nowrap">{fmtTime(r.created_at)}</td>
                    <td className="py-2 px-2 text-center">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-bold uppercase ${
                          r.mode === 'live'
                            ? 'bg-emerald-500/15 text-emerald-500'
                            : 'bg-amber-500/15 text-amber-500'
                        }`}
                      >
                        {r.mode}
                      </span>
                    </td>
                    {(['YOLO26n', 'YOLOv8n', 'YOLOv8s', 'D-FINE-n'] as const).map((mid) => {
                      const m = r.models?.[mid]
                      return (
                        <td key={mid} className="py-2 px-2 text-right font-mono">
                          <div style={{ color: MODEL_COLORS[mid] }} className="font-bold">
                            {m ? `${m.summary.total_detections} lỗi` : '—'}
                          </div>
                          <div className="text-[10px] text-slate-500">
                            {m ? `${m.latency_ms.toFixed(1)} ms` : ''}
                          </div>
                        </td>
                      )
                    })}
                    <td className="py-2 px-2 text-right font-semibold text-emerald-500">
                      {fmtPct(r.summary?.avg_pairwise_agreement, 1)}
                    </td>
                    <td className="py-2 px-2">
                      <div className="flex items-center justify-end gap-1">
                        <button
                          onClick={() => onOpenRecord(r)}
                          title="Mở lại trong Lab"
                          className="p-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-500"
                        >
                          <ExternalLink className="w-3.5 h-3.5" />
                        </button>
                        <a
                          href={`/api/comparisons/${r.id}/export/pdf`}
                          title="Xuất PDF"
                          className="p-1.5 rounded-lg bg-rose-500/10 hover:bg-rose-500/20 text-rose-500"
                        >
                          <FileText className="w-3.5 h-3.5" />
                        </a>
                        <a
                          href={`/api/comparisons/${r.id}/export/md`}
                          title="Xuất Markdown"
                          className="p-1.5 rounded-lg bg-slate-200 dark:bg-slate-800 hover:bg-slate-300 dark:hover:bg-slate-700"
                        >
                          <Download className="w-3.5 h-3.5" />
                        </a>
                        <a
                          href={`/api/comparisons/${r.id}/export/json`}
                          title="Xuất JSON"
                          className="p-1.5 rounded-lg bg-violet-500/10 hover:bg-violet-500/20 text-violet-500"
                        >
                          <FileJson className="w-3.5 h-3.5" />
                        </a>
                        <button
                          disabled={deletingId === r.id}
                          onClick={() => r.id && handleDelete(r.id)}
                          title="Xóa"
                          className="p-1.5 rounded-lg bg-rose-500/10 hover:bg-rose-500/20 text-rose-500 disabled:opacity-40"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
