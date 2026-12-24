import React, { useCallback, useEffect, useState } from 'react'
import {
  Eye,
  FileJson,
  FileSpreadsheet,
  FileText,
  History,
  Loader2,
  Search,
  Trash2,
} from 'lucide-react'
import { InspectionDetailView } from '../components/InspectionDetailView'
import { api, fmtTime } from '../lib/api'
import type { InspectionRecord, MetaResponse } from '../types'

interface HistoryPageProps {
  meta: MetaResponse
}

export const HistoryPage: React.FC<HistoryPageProps> = ({ meta }) => {
  const [items, setItems] = useState<InspectionRecord[]>([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState('')
  const [verdict, setVerdict] = useState('all')
  const [engine, setEngine] = useState('all')
  const [defectClass, setDefectClass] = useState('all')
  const [selectedId, setSelectedId] = useState<string | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const res = await api.getInspections(search, verdict, engine, defectClass)
      setItems(res.items)
    } finally {
      setLoading(false)
    }
  }, [search, verdict, engine, defectClass])

  useEffect(() => {
    load()
  }, [load])

  const remove = async (id: string) => {
    await api.deleteInspection(id)
    setItems((prev) => prev.filter((x) => x.id !== id))
    if (selectedId === id) setSelectedId(null)
  }

  const selectedIndex = selectedId ? items.findIndex((x) => x.id === selectedId) : -1
  const selectedRecord = selectedIndex >= 0 ? items[selectedIndex] : null

  if (selectedRecord) {
    return (
      <InspectionDetailView
        record={selectedRecord}
        meta={meta}
        backLabel={`Quay lại Lịch sử (${items.length} phiếu)`}
        onBack={() => setSelectedId(null)}
        index={selectedIndex}
        total={items.length}
        onPrev={selectedIndex > 0 ? () => setSelectedId(items[selectedIndex - 1].id) : undefined}
        onNext={
          selectedIndex < items.length - 1
            ? () => setSelectedId(items[selectedIndex + 1].id)
            : undefined
        }
      />
    )
  }

  return (
    <div className="aoi-card p-5 space-y-4">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-extrabold flex items-center gap-2">
            <History className="w-5 h-5 text-teal-600" />
            Lịch sử kiểm tra bo mạch PCB
          </h2>
          <p className="text-xs text-slate-500">
            Lưu trữ riêng biệt tại <code className="font-mono">results/pcb_app/inspections.db</code>. Bấm xem để mở chi tiết mà không làm mất dữ liệu các tab khác.
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-400" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Tìm ảnh / mã..."
              className="pl-8 pr-3 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            />
          </div>
          <select value={verdict} onChange={(e) => setVerdict(e.target.value)} className="px-2.5 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
            <option value="all">Mọi kết luận</option>
            <option value="PASS">PASS</option>
            <option value="WARNING">WARNING</option>
            <option value="FAIL">FAIL (NG)</option>
          </select>
          <select value={engine} onChange={(e) => setEngine(e.target.value)} className="px-2.5 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
            <option value="all">Mọi mô hình</option>
            {meta.engines.map((e) => (
              <option key={e.id} value={e.id}>{e.id}</option>
            ))}
          </select>
          <select value={defectClass} onChange={(e) => setDefectClass(e.target.value)} className="px-2.5 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700">
            <option value="all">Mọi loại lỗi</option>
            {meta.defects.map((d) => (
              <option key={d.id} value={d.name}>{d.name}</option>
            ))}
          </select>
          <a
            href="/api/inspections/export/csv"
            className="px-3 py-1.5 rounded-lg bg-emerald-600/15 text-emerald-700 dark:text-emerald-300 font-semibold flex items-center gap-1"
          >
            <FileSpreadsheet className="w-3.5 h-3.5" /> CSV
          </a>
        </div>
      </div>

      {loading ? (
        <div className="py-12 flex justify-center">
          <Loader2 className="w-6 h-6 animate-spin text-teal-600" />
        </div>
      ) : items.length === 0 ? (
        <div className="py-12 text-center text-xs text-slate-500">Chưa có bản ghi kiểm tra nào.</div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 uppercase tracking-wider text-slate-500 whitespace-nowrap">
                <th className="py-2 px-2 text-left">Ảnh</th>
                <th className="py-2 px-2 text-left">Tên / Mã</th>
                <th className="py-2 px-2 text-left">Thời gian</th>
                <th className="py-2 px-2 text-center">Kết luận</th>
                <th className="py-2 px-2 text-left">Engine</th>
                <th className="py-2 px-2 text-right">Lỗi</th>
                <th className="py-2 px-2 text-right">Conf TB</th>
                <th className="py-2 px-2 text-right">Độ trễ</th>
                <th className="py-2 px-2 text-right">Thao tác</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70 num">
              {items.map((r) => (
                <tr key={r.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                  <td className="py-2 px-2">
                    {r.annotated_url && (
                      <button onClick={() => setSelectedId(r.id)} className="block">
                        <img src={r.annotated_url} alt={r.source_name} className="w-10 h-10 rounded-lg object-cover bg-slate-950 hover:ring-2 hover:ring-teal-500 transition" />
                      </button>
                    )}
                  </td>
                  <td className="py-2 px-2">
                    <button onClick={() => setSelectedId(r.id)} className="font-semibold hover:text-teal-600 text-left">
                      {r.source_name}
                    </button>
                    <div className="text-[10px] font-mono text-slate-500">#{r.id}</div>
                  </td>
                  <td className="py-2 px-2 text-slate-500 whitespace-nowrap">{fmtTime(r.created_at)}</td>
                  <td className="py-2 px-2 text-center">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-bold text-white ${
                        r.verdict === 'PASS' ? 'bg-emerald-600' : r.verdict === 'WARNING' ? 'bg-amber-500' : 'bg-red-600'
                      }`}
                    >
                      {r.verdict}
                    </span>
                  </td>
                  <td className="py-2 px-2 font-mono">{r.engine}</td>
                  <td className="py-2 px-2 text-right font-bold">{r.total_defects}</td>
                  <td className="py-2 px-2 text-right">{(r.avg_confidence * 100).toFixed(1)}%</td>
                  <td className="py-2 px-2 text-right font-mono">{r.latency_ms.toFixed(1)} ms</td>
                  <td className="py-2 px-2">
                    <div className="flex items-center justify-end gap-1">
                      <button onClick={() => setSelectedId(r.id)} title="Xem chi tiết" className="p-1.5 rounded-lg bg-teal-500/10 text-teal-600 hover:bg-teal-500/20">
                        <Eye className="w-3.5 h-3.5" />
                      </button>
                      <a href={`/api/inspections/${r.id}/export/pdf`} title="Xuất PDF" className="p-1.5 rounded-lg bg-red-500/10 text-red-600 hover:bg-red-500/20">
                        <FileText className="w-3.5 h-3.5" />
                      </a>
                      <a href={`/api/inspections/${r.id}/export/json`} title="Xuất JSON" className="p-1.5 rounded-lg bg-slate-200 dark:bg-slate-800 hover:opacity-80">
                        <FileJson className="w-3.5 h-3.5" />
                      </a>
                      <button onClick={() => r.id && remove(r.id)} title="Xóa" className="p-1.5 rounded-lg bg-red-500/10 text-red-600 hover:bg-red-500/20">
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
  )
}
