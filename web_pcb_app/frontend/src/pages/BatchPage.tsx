import React, { useRef, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  FileSpreadsheet,
  Layers,
  Loader2,
  Play,
  Upload,
  XCircle,
} from 'lucide-react'
import { InspectionDetailView } from '../components/InspectionDetailView'
import { api } from '../lib/api'
import type { InspectionRecord, MetaResponse } from '../types'

interface BatchPageProps {
  meta: MetaResponse
  onDone: () => void
}

export const BatchPage: React.FC<BatchPageProps> = ({ meta, onDone }) => {
  const [engine, setEngine] = useState<'Ensemble' | 'Ensemble-TTA' | 'YOLO26n' | 'YOLOv8n' | 'YOLOv8s' | 'D-FINE-n'>('Ensemble')
  const [conf, setConf] = useState(0.35)
  const [mode, setMode] = useState<'live' | 'demo'>('live')
  const [sampleCount, setSampleCount] = useState(8)
  const [files, setFiles] = useState<File[]>([])
  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [filterVerdict, setFilterVerdict] = useState<'all' | 'PASS' | 'WARNING' | 'FAIL'>('all')
  const [selectedItemId, setSelectedItemId] = useState<string | null>(null)
  const [batchRes, setBatchRes] = useState<{
    batch_id: string
    engine: string
    total_images: number
    total_defects: number
    verdict_counts: { PASS: number; WARNING: number; FAIL: number }
    pass_rate: number
    items: InspectionRecord[]
  } | null>(null)

  const fileRef = useRef<HTMLInputElement>(null)

  const runBatch = async (useSamples: boolean) => {
    setRunning(true)
    setError(null)
    setSelectedItemId(null)
    try {
      const fd = new FormData()
      if (useSamples) {
        fd.append('sample_count', String(sampleCount))
        fd.append('sample_split', 'test')
      } else {
        files.forEach((f) => fd.append('files', f))
      }
      fd.append('engine', engine)
      fd.append('conf', String(conf))
      fd.append('iou', '0.45')
      fd.append('imgsz', '640')
      fd.append('mode', mode)
      const res = await api.batch(fd)
      setBatchRes(res)
      onDone()
    } catch (e: any) {
      setError(e.message)
    } finally {
      setRunning(false)
    }
  }

  const visibleItems =
    batchRes?.items.filter((x) => filterVerdict === 'all' || x.verdict === filterVerdict) || []

  const selectedIndex = selectedItemId
    ? visibleItems.findIndex((x) => x.id === selectedItemId)
    : -1
  const selectedRecord = selectedIndex >= 0 ? visibleItems[selectedIndex] : null

  // Inline detail view inside BatchPage — keeps all batch results intact!
  if (selectedRecord) {
    return (
      <InspectionDetailView
        record={selectedRecord}
        meta={meta}
        backLabel={`Quay lại danh sách lô (${visibleItems.length} ảnh)`}
        onBack={() => setSelectedItemId(null)}
        index={selectedIndex}
        total={visibleItems.length}
        onPrev={
          selectedIndex > 0
            ? () => setSelectedItemId(visibleItems[selectedIndex - 1].id)
            : undefined
        }
        onNext={
          selectedIndex < visibleItems.length - 1
            ? () => setSelectedItemId(visibleItems[selectedIndex + 1].id)
            : undefined
        }
      />
    )
  }

  return (
    <div className="space-y-5">
      <div className="aoi-card p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-extrabold flex items-center gap-2">
              <Layers className="w-5 h-5 text-teal-600" />
              Kiểm tra hàng loạt theo lô (Batch AOI)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Quét cùng lúc nhiều bo mạch PCB để thống kê tỷ lệ Đạt (PASS) / Cảnh báo / Lỗi (NG). Bấm vào bất kỳ ảnh nào để xem chi tiết mà không mất kết quả lô.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <select
              value={engine}
              onChange={(e) => setEngine(e.target.value as any)}
              className="px-3 py-2 rounded-xl text-xs font-semibold bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            >
              {meta.engines.map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name}
                </option>
              ))}
            </select>
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as any)}
              className="px-3 py-2 rounded-xl text-xs font-semibold bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            >
              <option value="live">Live {meta.runtime.cuda_available ? 'GPU' : 'CPU'}</option>
              <option value="demo">Demo mô phỏng</option>
            </select>
            <input
              type="number"
              min={0.1}
              max={0.9}
              step={0.05}
              value={conf}
              onChange={(e) => setConf(+e.target.value)}
              className="w-20 px-2.5 py-2 rounded-xl text-xs font-mono bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
              title="Confidence threshold"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-3 border-t border-slate-200 dark:border-slate-800">
          <div className="aoi-sub p-4 space-y-3">
            <div className="text-xs font-bold">Cách 1: Tải lên nhiều ảnh PCB</div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => fileRef.current?.click()}
                className="px-3.5 py-2 rounded-xl border border-dashed border-teal-500 text-teal-600 dark:text-teal-300 text-xs font-semibold flex items-center gap-1.5"
              >
                <Upload className="w-4 h-4" /> Chọn ảnh ({files.length})
              </button>
              <input
                ref={fileRef}
                type="file"
                accept="image/*"
                multiple
                className="hidden"
                onChange={(e) => setFiles(Array.from(e.target.files || []))}
              />
              <button
                disabled={running || files.length === 0}
                onClick={() => runBatch(false)}
                className="px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-500 disabled:opacity-40 text-white text-xs font-semibold flex items-center gap-1.5"
              >
                {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                Quét {files.length} ảnh
              </button>
            </div>
          </div>

          <div className="aoi-sub p-4 space-y-3">
            <div className="text-xs font-bold">Cách 2: Quét ngẫu nhiên từ tập TEST (PCB-IND v4)</div>
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={sampleCount}
                onChange={(e) => setSampleCount(+e.target.value)}
                className="px-3 py-2 rounded-xl text-xs bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700"
              >
                <option value={5}>5 ảnh mẫu</option>
                <option value={8}>8 ảnh mẫu</option>
                <option value={12}>12 ảnh mẫu</option>
                <option value={20}>20 ảnh mẫu</option>
              </select>
              <button
                disabled={running}
                onClick={() => runBatch(true)}
                className="px-4 py-2 rounded-xl bg-slate-900 dark:bg-teal-600 hover:opacity-90 disabled:opacity-40 text-white text-xs font-semibold flex items-center gap-1.5"
              >
                {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                Chạy lô mẫu ngay
              </button>
            </div>
          </div>
        </div>

        {error && <div className="text-xs text-red-500">{error}</div>}
      </div>

      {batchRes && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <div className="aoi-card p-4">
              <div className="text-xs text-slate-500">Tổng bo đã quét</div>
              <div className="text-2xl font-extrabold num mt-1">{batchRes.total_images}</div>
            </div>
            <div className="aoi-card p-4 border-l-4 border-l-emerald-500">
              <div className="text-xs text-slate-500 flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" /> ĐẠT (PASS)
              </div>
              <div className="text-2xl font-extrabold text-emerald-600 num mt-1">
                {batchRes.verdict_counts.PASS}{' '}
                <span className="text-xs font-normal">({batchRes.pass_rate}%)</span>
              </div>
            </div>
            <div className="aoi-card p-4 border-l-4 border-l-amber-500">
              <div className="text-xs text-slate-500 flex items-center gap-1">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-500" /> Cảnh báo
              </div>
              <div className="text-2xl font-extrabold text-amber-500 num mt-1">
                {batchRes.verdict_counts.WARNING}
              </div>
            </div>
            <div className="aoi-card p-4 border-l-4 border-l-red-500">
              <div className="text-xs text-slate-500 flex items-center gap-1">
                <XCircle className="w-3.5 h-3.5 text-red-500" /> LỖI / NG (FAIL)
              </div>
              <div className="text-2xl font-extrabold text-red-600 num mt-1">
                {batchRes.verdict_counts.FAIL}
              </div>
            </div>
          </div>

          <div className="aoi-card p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex gap-1.5 text-xs font-semibold">
                {(['all', 'FAIL', 'WARNING', 'PASS'] as const).map((v) => (
                  <button
                    key={v}
                    onClick={() => setFilterVerdict(v)}
                    className={`px-3 py-1 rounded-lg transition ${
                      filterVerdict === v
                        ? 'bg-teal-600 text-white'
                        : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                    }`}
                  >
                    {v === 'all' ? 'Tất cả' : v}
                  </button>
                ))}
              </div>
              <a
                href="/api/inspections/export/csv"
                className="px-3 py-1.5 rounded-lg bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 text-xs font-semibold flex items-center gap-1.5"
              >
                <FileSpreadsheet className="w-3.5 h-3.5" /> Xuất CSV lịch sử
              </a>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
              {visibleItems.map((item) => (
                <button
                  key={item.id}
                  onClick={() => setSelectedItemId(item.id)}
                  className="aoi-sub overflow-hidden text-left hover:border-teal-500 hover:shadow-md transition group"
                >
                  <div className="relative aspect-square bg-slate-950">
                    {item.annotated_url && (
                      <img src={item.annotated_url} alt={item.source_name} className="w-full h-full object-cover" />
                    )}
                    <span
                      className={`absolute top-1.5 right-1.5 px-2 py-0.5 rounded-full text-[10px] font-bold text-white ${
                        item.verdict === 'PASS'
                          ? 'bg-emerald-600'
                          : item.verdict === 'WARNING'
                          ? 'bg-amber-500'
                          : 'bg-red-600'
                      }`}
                    >
                      {item.verdict}
                    </span>
                  </div>
                  <div className="p-2">
                    <div className="text-[11px] font-mono font-semibold truncate group-hover:text-teal-600 dark:group-hover:text-teal-400">
                      {item.source_name}
                    </div>
                    <div className="text-[10px] text-slate-500">
                      {item.total_defects} lỗi · {item.latency_ms.toFixed(1)} ms
                    </div>
                  </div>
                </button>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  )
}
