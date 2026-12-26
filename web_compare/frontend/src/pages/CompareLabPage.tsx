import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  Brain,
  Camera,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Eye,
  FileJson,
  FileSpreadsheet,
  FileText,
  Image as ImageIcon,
  Loader2,
  Play,
  Search,
  SlidersHorizontal,
  Sparkles,
  Upload,
  Zap,
} from 'lucide-react'
import { AnnotatedCanvas } from '../components/AnnotatedCanvas'
import { api, fmtMs, fmtPct, IS_STATIC_MODE } from '../lib/api'
import { exportComparisonClient } from '../lib/staticEngine'
import {
  MODEL_COLORS,
  MODEL_ORDER,
  type ComparisonRecord,
  type ModelId,
  type OverviewData,
  type SampleItem,
} from '../types'

interface CompareLabPageProps {
  overview: OverviewData
  loadedRecord?: ComparisonRecord | null
  onClearLoaded?: () => void
  onSavedComparison?: () => void
}

export const CompareLabPage: React.FC<CompareLabPageProps> = ({
  overview,
  loadedRecord,
  onClearLoaded,
  onSavedComparison,
}) => {
  const [split, setSplit] = useState<'test' | 'val'>('test')
  const [classFilter, setClassFilter] = useState<string>('all')
  const [search, setSearch] = useState<string>('')
  const [samples, setSamples] = useState<SampleItem[]>([])
  const [sampleTotal, setSampleTotal] = useState(0)
  const [loadingSamples, setLoadingSamples] = useState(false)

  const [selectedSample, setSelectedSample] = useState<SampleItem | null>(null)
  const [uploadedFile, setUploadedFile] = useState<File | null>(null)
  const [uploadedPreviewUrl, setUploadedPreviewUrl] = useState<string | null>(null)

  const [conf, setConf] = useState(0.25)
  const [iou, setIou] = useState(0.45)
  const [imgsz, setImgsz] = useState(640)
  const [mode, setMode] = useState<'live' | 'demo'>('live')
  const [saveHistory, setSaveHistory] = useState(true)
  const [showGt, setShowGt] = useState(true)
  const [showLabels, setShowLabels] = useState(true)

  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<ComparisonRecord | null>(null)
  const [hoverIdxByModel, setHoverIdxByModel] = useState<Record<string, number | null>>({})
  const [viewFilter, setViewFilter] = useState<'all' | ModelId>('all')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [copied, setCopied] = useState(false)

  const fileInputRef = useRef<HTMLInputElement>(null)
  const cameraInputRef = useRef<HTMLInputElement>(null)

  // Support Ctrl+V clipboard paste on desktop
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items
      if (!items) return
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const f = item.getAsFile()
          if (f) {
            handleFilePick(f)
            break
          }
        }
      }
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [])

  // Load dataset samples
  const fetchSamples = useCallback(async () => {
    setLoadingSamples(true)
    try {
      const res = await api.getSamples(split, classFilter, search, 24, 0)
      setSamples(res.items)
      setSampleTotal(res.total)
      if (!selectedSample && !uploadedFile && !loadedRecord && res.items.length > 0) {
        setSelectedSample(res.items[0])
      }
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoadingSamples(false)
    }
  }, [split, classFilter, search])

  useEffect(() => {
    fetchSamples()
  }, [fetchSamples])

  // If navigated from History with a saved comparison
  useEffect(() => {
    if (loadedRecord) {
      setResult(loadedRecord)
      setConf(loadedRecord.conf_threshold)
      setIou(loadedRecord.iou_threshold)
      setImgsz(loadedRecord.imgsz)
      setMode(loadedRecord.mode)
    }
  }, [loadedRecord])

  const handleFilePick = (file: File | null) => {
    if (!file) return
    onClearLoaded?.()
    if (uploadedPreviewUrl) URL.revokeObjectURL(uploadedPreviewUrl)
    setUploadedFile(file)
    setSelectedSample(null)
    setUploadedPreviewUrl(URL.createObjectURL(file))
    setError(null)
  }

  const handleSamplePick = (s: SampleItem) => {
    onClearLoaded?.()
    if (uploadedPreviewUrl) URL.revokeObjectURL(uploadedPreviewUrl)
    setUploadedFile(null)
    setUploadedPreviewUrl(null)
    setSelectedSample(s)
    setError(null)
  }

  const runCompare = async () => {
    if (!uploadedFile && !selectedSample) {
      setError('Hãy chọn ảnh mẫu từ bộ dữ liệu hoặc tải ảnh PCB lên.')
      return
    }
    setRunning(true)
    setError(null)
    try {
      const fd = new FormData()
      if (uploadedFile) {
        fd.append('file', uploadedFile)
      } else if (selectedSample) {
        fd.append('sample_split', selectedSample.split)
        fd.append('sample_name', selectedSample.name)
      }
      fd.append('conf', String(conf))
      fd.append('iou', String(iou))
      fd.append('imgsz', String(imgsz))
      fd.append('mode', mode)
      fd.append('save_history', String(saveHistory))
      const res = await api.compare(fd)
      setResult(res)
      onSavedComparison?.()
    } catch (e: any) {
      setError(e.message || 'Lỗi không xác định khi chạy so sánh.')
    } finally {
      setRunning(false)
    }
  }

  const activeImageUrl =
    result?.original_image_url || uploadedPreviewUrl || selectedSample?.url || ''
  const activeWidth = result?.image_width || selectedSample?.width || 300
  const activeHeight = result?.image_height || selectedSample?.height || 300
  const activeGt = result?.ground_truth ?? (selectedSample ? selectedSample.ground_truth : null)

  const copyCompareSummary = async () => {
    if (!result) return
    const rows = MODEL_ORDER.map((m) => {
      const mr = result.models[m]
      return `  - ${m}: ${mr.summary.total_detections} lỗi (${mr.latency_ms.toFixed(1)} ms · Conf TB ${(mr.summary.avg_confidence * 100).toFixed(1)}%)`
    }).join('\n')
    const txt = `[PCB-IND AI Lab] ${result.source_name}\nĐồng thuận 3 mô hình: ${(result.summary.avg_pairwise_agreement * 100).toFixed(1)}% | Nhanh nhất: ${result.summary.fastest_model || '—'}\n${rows}`
    try {
      await navigator.clipboard.writeText(txt)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      // ignore
    }
  }

  return (
    <div
      className="space-y-5"
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragging(false)
        const f = e.dataTransfer.files?.[0]
        if (f && f.type.startsWith('image/')) handleFilePick(f)
      }}
    >
      {dragging && (
        <div className="fixed inset-0 z-50 bg-cyan-950/70 backdrop-blur-sm flex items-center justify-center pointer-events-none p-6">
          <div className="rounded-3xl border-2 border-dashed border-cyan-400 bg-slate-900/90 px-10 py-8 text-center text-white shadow-2xl">
            <Upload className="w-10 h-10 text-cyan-400 mx-auto mb-2 animate-bounce" />
            <div className="text-lg font-extrabold">Thả ảnh PCB vào Phòng Lab</div>
            <div className="text-xs text-slate-300 mt-1">So sánh song song 3 mô hình AI ngay lập tức</div>
          </div>
        </div>
      )}
      {/* Control Panel */}
      <div className="glass-panel p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold flex items-center gap-2">
              <Zap className="w-5 h-5 text-cyan-400" />
              Phòng Lab So Sánh Trực Tiếp 3 Mô Hình (Side-by-Side)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Chạy đồng thời YOLO26n, YOLOv8n và D-FINE-n trên cùng 1 ảnh PCB, đo độ trễ thực tế và đối chiếu nhãn gốc (Ground Truth).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {/* Mode toggle */}
            <div className="inline-flex p-1 rounded-xl bg-slate-200 dark:bg-slate-800 text-xs font-semibold">
              <button
                onClick={() => setMode('live')}
                className={`px-3 py-1.5 rounded-lg transition ${
                  mode === 'live'
                    ? 'bg-emerald-500 text-white shadow'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                Live {overview.runtime.cuda_available ? 'GPU' : 'CPU'}
              </button>
              <button
                onClick={() => setMode('demo')}
                className={`px-3 py-1.5 rounded-lg transition ${
                  mode === 'demo'
                    ? 'bg-amber-500 text-white shadow'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                Demo
              </button>
            </div>

            <button
              onClick={() => cameraInputRef.current?.click()}
              className="px-3 py-2 rounded-xl border border-violet-500/40 bg-violet-500/10 hover:bg-violet-500/20 text-violet-600 dark:text-violet-300 text-xs font-semibold flex items-center gap-1.5 transition"
              title="Chụp trực tiếp bo mạch PCB bằng camera điện thoại"
            >
              <Camera className="w-4 h-4" />
              <span>Chụp PCB</span>
            </button>
            <input
              ref={cameraInputRef}
              type="file"
              accept="image/*"
              capture="environment"
              className="hidden"
              onChange={(e) => handleFilePick(e.target.files?.[0] || null)}
            />

            <button
              onClick={() => fileInputRef.current?.click()}
              className="px-3 py-2 rounded-xl border border-dashed border-cyan-500/50 bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-600 dark:text-cyan-300 text-xs font-semibold flex items-center gap-1.5 transition"
            >
              <Upload className="w-4 h-4" />
              <span>Tải ảnh</span>
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFilePick(e.target.files?.[0] || null)}
            />

            <button
              onClick={runCompare}
              disabled={running || (!uploadedFile && !selectedSample)}
              className="w-full sm:w-auto justify-center px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-50 text-white text-sm font-bold shadow-lg shadow-cyan-500/25 flex items-center gap-2 transition"
            >
              {running ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Đang chạy 3 mô hình...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4" />
                  So sánh ngay
                </>
              )}
            </button>
          </div>
        </div>

        {/* Mobile toggle for advanced parameters */}
        <button
          onClick={() => setShowAdvanced((s) => !s)}
          className="md:hidden w-full flex items-center justify-between px-3 py-2 rounded-xl bg-slate-100 dark:bg-slate-800/70 text-xs font-semibold text-slate-600 dark:text-slate-300"
        >
          <span className="flex items-center gap-1.5">
            <SlidersHorizontal className="w-3.5 h-3.5 text-cyan-500" />
            Tùy chỉnh nâng cao (Conf {conf.toFixed(2)} · IoU {iou.toFixed(2)} · {imgsz}px)
          </span>
          {showAdvanced ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>

        {/* Sliders & toggles */}
        <div className={`${showAdvanced ? 'grid' : 'hidden'} md:grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4 pt-3 border-t border-slate-200 dark:border-slate-800`}>
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-500 flex items-center gap-1">
                <SlidersHorizontal className="w-3 h-3" /> Ngưỡng Confidence
              </span>
              <span className="font-mono font-semibold">{conf.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.05}
              max={0.9}
              step={0.05}
              value={conf}
              onChange={(e) => setConf(parseFloat(e.target.value))}
              className="w-full accent-cyan-500"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-500">Ngưỡng IoU (NMS / khớp)</span>
              <span className="font-mono font-semibold">{iou.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={iou}
              onChange={(e) => setIou(parseFloat(e.target.value))}
              className="w-full accent-violet-500"
            />
          </div>

          <div>
            <label className="block text-xs text-slate-500 mb-1">Kích thước ảnh (ImgSz)</label>
            <select
              value={imgsz}
              onChange={(e) => setImgsz(parseInt(e.target.value, 10))}
              className="w-full px-3 py-1.5 rounded-lg text-xs font-medium bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            >
              <option value={320}>320 × 320 (Rất nhanh)</option>
              <option value={480}>480 × 480</option>
              <option value={640}>640 × 640 (Chuẩn train)</option>
            </select>
          </div>

          <div className="flex items-center gap-4 text-xs pt-3 lg:pt-4">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={showGt}
                onChange={(e) => setShowGt(e.target.checked)}
                className="accent-emerald-500 rounded"
              />
              <span>Hiện nhãn GT</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={showLabels}
                onChange={(e) => setShowLabels(e.target.checked)}
                className="accent-cyan-500 rounded"
              />
              <span>Hiện nhãn box</span>
            </label>
          </div>

          <div className="flex items-center justify-between lg:justify-end gap-3 pt-2 lg:pt-4">
            <label className="inline-flex items-center gap-1.5 text-xs cursor-pointer">
              <input
                type="checkbox"
                checked={saveHistory}
                onChange={(e) => setSaveHistory(e.target.checked)}
                className="accent-cyan-500 rounded"
              />
              <span>Lưu lịch sử</span>
            </label>
            <span className="hidden xl:inline text-[11px] text-slate-400">
              Hỗ trợ dán <kbd className="px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800 font-mono text-[10px]">Ctrl+V</kbd>
            </span>
          </div>
        </div>

        {error && (
          <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-500 px-4 py-2.5 text-xs font-medium">
            {error}
          </div>
        )}
      </div>

      {/* Results Banner + Export */}
      {result && (
        <div className="glass-panel p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3 border-l-4 border-l-emerald-500">
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <div className="flex items-center gap-1.5 font-semibold">
              <CheckCircle2 className="w-4 h-4 text-emerald-500" />
              <span>{result.source_name}</span>
              <span className="px-2 py-0.5 rounded-full bg-slate-200 dark:bg-slate-800 uppercase text-[10px]">
                {result.mode}
              </span>
            </div>
            <div>
              Nhanh nhất:{' '}
              <strong style={{ color: result.summary.fastest_model ? MODEL_COLORS[result.summary.fastest_model] : undefined }}>
                {result.summary.fastest_model || '—'}
              </strong>
            </div>
            <div>
              Đồng thuận TB:{' '}
              <strong className="metric-value text-emerald-500">
                {fmtPct(result.summary.avg_pairwise_agreement, 1)}
              </strong>
            </div>
            {result.summary.best_f1_model && (
              <div>
                Khớp GT tốt nhất (F1):{' '}
                <strong style={{ color: MODEL_COLORS[result.summary.best_f1_model] }}>
                  {result.summary.best_f1_model}
                </strong>
              </div>
            )}
            {result.ground_truth && (
              <div className="text-emerald-600 dark:text-emerald-400">
                GT: {result.ground_truth.length} lỗi
              </div>
            )}
          </div>
          {result.id && (
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                onClick={copyCompareSummary}
                className="px-2.5 py-1.5 rounded-lg bg-violet-500/10 hover:bg-violet-500/20 text-violet-500 text-[11px] font-semibold flex items-center gap-1"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Đã copy' : 'Copy'}
              </button>
              {IS_STATIC_MODE ? (
                <>
                  <button
                    onClick={() => exportComparisonClient(result, 'pdf')}
                    className="px-2.5 py-1.5 rounded-lg bg-rose-500/10 hover:bg-rose-500/20 text-rose-500 text-[11px] font-semibold flex items-center gap-1"
                  >
                    <FileText className="w-3.5 h-3.5" /> PDF
                  </button>
                  <button
                    onClick={() => exportComparisonClient(result, 'md')}
                    className="px-2.5 py-1.5 rounded-lg bg-slate-200 dark:bg-slate-800 hover:bg-slate-300 dark:hover:bg-slate-700 text-[11px] font-semibold flex items-center gap-1"
                  >
                    <Download className="w-3.5 h-3.5" /> MD
                  </button>
                  <button
                    onClick={() => exportComparisonClient(result, 'csv')}
                    className="px-2.5 py-1.5 rounded-lg bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-500 text-[11px] font-semibold flex items-center gap-1"
                  >
                    <FileSpreadsheet className="w-3.5 h-3.5" /> CSV
                  </button>
                  <button
                    onClick={() => exportComparisonClient(result, 'json')}
                    className="px-2.5 py-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-500 text-[11px] font-semibold flex items-center gap-1"
                  >
                    <FileJson className="w-3.5 h-3.5" /> JSON
                  </button>
                </>
              ) : (
                <>
                  <a
                    href={`/api/comparisons/${result.id}/export/pdf`}
                    className="px-2.5 py-1.5 rounded-lg bg-rose-500/10 hover:bg-rose-500/20 text-rose-500 text-[11px] font-semibold flex items-center gap-1"
                  >
                    <FileText className="w-3.5 h-3.5" /> PDF
                  </a>
                  <a
                    href={`/api/comparisons/${result.id}/export/md`}
                    className="px-2.5 py-1.5 rounded-lg bg-slate-200 dark:bg-slate-800 hover:bg-slate-300 dark:hover:bg-slate-700 text-[11px] font-semibold flex items-center gap-1"
                  >
                    <Download className="w-3.5 h-3.5" /> MD
                  </a>
                  <a
                    href={`/api/comparisons/${result.id}/export/csv`}
                    className="px-2.5 py-1.5 rounded-lg bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-500 text-[11px] font-semibold flex items-center gap-1"
                  >
                    <FileSpreadsheet className="w-3.5 h-3.5" /> CSV
                  </a>
                  <a
                    href={`/api/comparisons/${result.id}/export/json`}
                    className="px-2.5 py-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-500 text-[11px] font-semibold flex items-center gap-1"
                  >
                    <FileJson className="w-3.5 h-3.5" /> JSON
                  </a>
                </>
              )}
            </div>
          )}
        </div>
      )}

      {/* AI Smart Auto-Insight Card */}
      {result && (() => {
        const classVotes: Record<string, number> = {}
        MODEL_ORDER.forEach((m) => {
          const seen = new Set((result.models[m]?.detections || []).map((d) => d.class_name))
          seen.forEach((cls) => {
            classVotes[cls] = (classVotes[cls] || 0) + 1
          })
        })
        const consensus = Object.entries(classVotes)
          .filter(([, cnt]) => cnt >= 2)
          .map(([c]) => c)
        const latencies = MODEL_ORDER.map((m) => ({
          m,
          ms: result.models[m]?.latency_ms || 0,
        })).filter((x) => x.ms > 0)
        const fastest = latencies.reduce((a, b) => (a.ms < b.ms ? a : b), latencies[0])
        const slowest = latencies.reduce((a, b) => (a.ms > b.ms ? a : b), latencies[0])
        const speedup = fastest && slowest && fastest.ms > 0 ? (slowest.ms / fastest.ms).toFixed(1) : '1.0'

        return (
          <div className="glass-panel p-4 bg-gradient-to-r from-cyan-500/5 via-violet-500/5 to-emerald-500/5 border border-cyan-500/20">
            <div className="flex items-start gap-3">
              <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-cyan-500 to-violet-600 flex items-center justify-center shrink-0 text-white shadow">
                <Brain className="w-4 h-4" />
              </div>
              <div className="space-y-1 text-xs flex-1">
                <div className="font-bold text-cyan-600 dark:text-cyan-300 flex items-center gap-1.5 flex-wrap">
                  Phân tích thông minh 3 mô hình
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-600 dark:text-emerald-300">
                    Đồng thuận {fmtPct(result.summary.avg_pairwise_agreement, 1)}
                  </span>
                </div>
                <p className="text-slate-600 dark:text-slate-300 leading-relaxed">
                  {consensus.length > 0 ? (
                    <>
                      Có <strong>{consensus.length} loại lỗi</strong> đạt đồng thuận cao (≥2/3 mô hình cùng phát hiện):{' '}
                      <span className="font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                        {consensus.join(', ')}
                      </span>
                      .{' '}
                    </>
                  ) : (
                    <>Các mô hình có độ phân tán dự đoán cao trên ảnh này — nên kiểm tra bằng chế độ Ensemble WBF. </>
                  )}
                  {fastest && slowest && (
                    <>
                      <strong style={{ color: MODEL_COLORS[fastest.m] }}>{fastest.m}</strong> phản hồi nhanh nhất ({fmtMs(fastest.ms)}, nhanh hơn {slowest.m} khoảng <strong>{speedup}×</strong>).
                    </>
                  )}
                  {result.summary.best_f1_model && (
                    <>
                      {' '}Đối chiếu nhãn gốc (GT),{' '}
                      <strong style={{ color: MODEL_COLORS[result.summary.best_f1_model] }}>
                        {result.summary.best_f1_model}
                      </strong>{' '}
                      đạt F1 khớp cao nhất.
                    </>
                  )}
                </p>
              </div>
            </div>
          </div>
        )
      })()}

      {/* Responsive Model View Switcher (super clean on mobile, optional focus on desktop) */}
      <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar py-0.5">
        <button
          onClick={() => setViewFilter('all')}
          className={`px-3 py-1.5 rounded-xl text-xs font-bold whitespace-nowrap transition ${
            viewFilter === 'all'
              ? 'bg-slate-900 dark:bg-white text-white dark:text-slate-950 shadow'
              : 'bg-slate-100 dark:bg-slate-800/80 text-slate-600 dark:text-slate-300'
          }`}
        >
          Tất cả 3 mô hình
        </button>
        {MODEL_ORDER.map((mid) => {
          const cnt = result?.models?.[mid]?.summary?.total_detections
          const active = viewFilter === mid
          return (
            <button
              key={mid}
              onClick={() => setViewFilter(mid)}
              className={`px-3 py-1.5 rounded-xl text-xs font-bold whitespace-nowrap flex items-center gap-1.5 transition border ${
                active
                  ? 'text-white shadow border-transparent'
                  : 'bg-slate-100 dark:bg-slate-800/80 text-slate-600 dark:text-slate-300 border-transparent hover:border-slate-300 dark:hover:border-slate-700'
              }`}
              style={active ? { backgroundColor: MODEL_COLORS[mid] } : undefined}
            >
              <span
                className="w-2 h-2 rounded-full"
                style={{ backgroundColor: active ? '#ffffff' : MODEL_COLORS[mid] }}
              />
              {mid}
              {cnt !== undefined && (
                <span className={`text-[10px] font-mono px-1.5 rounded-full ${active ? 'bg-black/20' : 'bg-slate-200 dark:bg-slate-700'}`}>
                  {cnt}
                </span>
              )}
            </button>
          )
        })}
      </div>

      {/* Side-by-Side 3 Models View */}
      <div
        className={`grid gap-4 ${
          viewFilter === 'all'
            ? 'grid-cols-1 lg:grid-cols-3'
            : 'grid-cols-1 max-w-2xl mx-auto w-full'
        }`}
      >
        {(viewFilter === 'all' ? MODEL_ORDER : [viewFilter]).map((mid: ModelId) => {
          const mRes = result?.models?.[mid]
          const gtEval = result?.summary?.gt_eval?.[mid]
          const color = MODEL_COLORS[mid]
          const isFastest = result?.summary?.fastest_model === mid
          const isBestF1 = result?.summary?.best_f1_model === mid

          return (
            <div
              key={mid}
              className="glass-panel p-4 flex flex-col gap-3 border-t-4"
              style={{ borderTopColor: color }}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: color }} />
                  <h3 className="font-bold text-base" style={{ color }}>
                    {mid}
                  </h3>
                  {isFastest && (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-400 font-semibold">
                      Nhanh nhất
                    </span>
                  )}
                  {isBestF1 && (
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-400 font-semibold">
                      Best F1
                    </span>
                  )}
                </div>
                {mRes && (
                  <span className="text-xs font-mono font-semibold text-slate-400">
                    {fmtMs(mRes.latency_ms)} · {mRes.fps} FPS
                  </span>
                )}
              </div>

              {/* Canvas */}
              {activeImageUrl ? (
                <AnnotatedCanvas
                  imageUrl={activeImageUrl}
                  width={activeWidth}
                  height={activeHeight}
                  detections={mRes?.detections || []}
                  groundTruth={activeGt}
                  showGroundTruth={showGt}
                  showLabels={showLabels}
                  classes={overview.dataset.classes}
                  accentColor={color}
                  highlightIndex={hoverIdxByModel[mid] ?? null}
                  onHoverIndex={(idx) =>
                    setHoverIdxByModel((prev) => ({ ...prev, [mid]: idx }))
                  }
                />
              ) : (
                <div className="aspect-square rounded-xl border border-dashed border-slate-300 dark:border-slate-700 flex items-center justify-center text-xs text-slate-500">
                  Chọn ảnh để bắt đầu
                </div>
              )}

              {mRes?.error && (
                <div className="text-[11px] rounded-lg bg-amber-500/10 border border-amber-500/30 text-amber-500 px-2.5 py-1.5">
                  {mRes.error}
                </div>
              )}

              {/* Metrics chips */}
              {mRes ? (
                <div className="grid grid-cols-3 gap-2 text-center text-xs">
                  <div className="rounded-lg bg-slate-100 dark:bg-slate-800/60 p-2">
                    <div className="text-[10px] text-slate-500">Phát hiện</div>
                    <div className="font-bold metric-value">{mRes.summary.total_detections}</div>
                  </div>
                  <div className="rounded-lg bg-slate-100 dark:bg-slate-800/60 p-2">
                    <div className="text-[10px] text-slate-500">Conf TB</div>
                    <div className="font-bold metric-value">{fmtPct(mRes.summary.avg_confidence, 1)}</div>
                  </div>
                  <div className="rounded-lg bg-slate-100 dark:bg-slate-800/60 p-2">
                    <div className="text-[10px] text-slate-500">{gtEval ? 'F1 (vs GT)' : 'Loại lỗi'}</div>
                    <div className="font-bold metric-value">
                      {gtEval && gtEval.f1 !== null
                        ? fmtPct(gtEval.f1, 1)
                        : mRes.summary.defect_types}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="text-center text-xs text-slate-500 py-2">
                  Nhấn <strong>So sánh ngay</strong> để xem kết quả suy luận
                </div>
              )}

              {gtEval && (
                <div className="flex items-center justify-between text-[11px] px-2.5 py-1.5 rounded-lg bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 font-mono">
                  <span>
                    TP:{gtEval.tp} FP:{gtEval.fp} FN:{gtEval.fn}
                  </span>
                  <span>
                    IoU TB: {gtEval.avg_iou !== null ? fmtPct(gtEval.avg_iou, 1) : '—'}
                  </span>
                </div>
              )}

              {/* Detection list */}
              {mRes && (
                <div className="max-h-36 overflow-y-auto space-y-1 pr-1">
                  {mRes.detections.length === 0 ? (
                    <div className="text-[11px] text-slate-500 text-center py-2">
                      Không phát hiện lỗi ở conf ≥ {conf.toFixed(2)}
                    </div>
                  ) : (
                    mRes.detections.map((d, idx) => {
                      const cls = overview.dataset.classes.find((c) => c.name === d.class_name)
                      return (
                        <div
                          key={idx}
                          onMouseEnter={() =>
                            setHoverIdxByModel((prev) => ({ ...prev, [mid]: idx }))
                          }
                          onMouseLeave={() =>
                            setHoverIdxByModel((prev) => ({ ...prev, [mid]: null }))
                          }
                          className={`flex items-center justify-between px-2.5 py-1.5 rounded-lg text-[11px] cursor-pointer transition ${
                            hoverIdxByModel[mid] === idx
                              ? 'bg-slate-200 dark:bg-slate-700'
                              : 'bg-slate-100/70 dark:bg-slate-800/40'
                          }`}
                        >
                          <span className="flex items-center gap-1.5 font-mono truncate">
                            <span
                              className="w-2 h-2 rounded-full shrink-0"
                              style={{ backgroundColor: cls?.color || color }}
                            />
                            {d.class_name}
                          </span>
                          <span className="font-mono font-semibold ml-2">
                            {(d.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                      )
                    })
                  )}
                </div>
              )}
            </div>
          )
        })}
      </div>

      {/* Pairwise Agreement & Consensus Section */}
      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="glass-panel p-5 space-y-3">
            <h3 className="text-sm font-bold flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-amber-400" />
              Ma trận đồng thuận giữa 4 mô hình (Pairwise IoU ≥ {result.iou_threshold})
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-center font-mono">
                <thead>
                  <tr className="text-slate-500">
                    <th className="p-2 text-left">Mô hình</th>
                    {MODEL_ORDER.map((m) => (
                      <th key={m} className="p-2" style={{ color: MODEL_COLORS[m] }}>
                        {m}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {MODEL_ORDER.map((rowM) => (
                    <tr key={rowM}>
                      <td className="p-2 text-left font-bold" style={{ color: MODEL_COLORS[rowM] }}>
                        {rowM}
                      </td>
                      {MODEL_ORDER.map((colM) => {
                        const val = result.summary.agreement.matrix?.[rowM]?.[colM] ?? 0
                        const alpha = 0.08 + val * 0.45
                        return (
                          <td key={colM} className="p-1">
                            <div
                              className="rounded-lg py-2.5 font-semibold"
                              style={{
                                backgroundColor: `rgba(16, 185, 129, ${alpha})`,
                              }}
                            >
                              {(val * 100).toFixed(1)}%
                            </div>
                          </td>
                        )
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-[11px] text-slate-500">
              Đồng thuận toàn bộ 4/4: <strong>{result.summary.agreement.full_agreement_count}</strong> box · Đa số (≥2/4):{' '}
              <strong>{result.summary.agreement.majority_agreement_count}</strong> /{' '}
              {result.summary.agreement.total_unique_boxes} box duy nhất.
            </p>
          </div>

          <div className="glass-panel p-5 space-y-3">
            <h3 className="text-sm font-bold flex items-center gap-2">
              <Eye className="w-4 h-4 text-emerald-400" />
              Hộp lỗi đồng thuận (Ensemble Consensus Votes)
            </h3>
            <div className="max-h-56 overflow-y-auto space-y-1.5 pr-1">
              {result.summary.agreement.consensus_boxes.length === 0 ? (
                <div className="text-xs text-slate-500 py-4 text-center">Không có box dự đoán.</div>
              ) : (
                result.summary.agreement.consensus_boxes.map((cb, idx) => (
                  <div
                    key={idx}
                    className="flex items-center justify-between px-3 py-2 rounded-xl bg-slate-100/80 dark:bg-slate-800/50 text-xs"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <span
                        className={`px-2 py-0.5 rounded-full font-mono text-[10px] font-bold ${
                          cb.vote_count === cb.total_models
                            ? 'bg-emerald-500/20 text-emerald-400'
                            : cb.vote_count >= 2
                            ? 'bg-amber-500/20 text-amber-400'
                            : 'bg-slate-500/20 text-slate-400'
                        }`}
                      >
                        {cb.vote_count}/{cb.total_models}
                      </span>
                      <span className="font-mono font-semibold truncate">{cb.class_name}</span>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      <div className="flex gap-1">
                        {cb.models.map((mn) => (
                          <span
                            key={mn}
                            className="w-2 h-2 rounded-full"
                            title={mn}
                            style={{ backgroundColor: MODEL_COLORS[mn as ModelId] || '#94a3b8' }}
                          />
                        ))}
                      </div>
                      <span className="font-mono text-[11px] font-semibold">
                        {(cb.avg_confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {/* Dataset Gallery Picker */}
      <div className="glass-panel p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-bold flex items-center gap-2">
              <ImageIcon className="w-4 h-4 text-violet-400" />
              Chọn nhanh ảnh mẫu từ bộ dữ liệu PCB-IND v4 ({sampleTotal} ảnh)
            </h3>
            <p className="text-xs text-slate-500">
              Ảnh mẫu có sẵn nhãn gốc (Ground Truth) để tính ngay TP, FP, FN, Precision, Recall, F1 và IoU TB.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex p-0.5 rounded-lg bg-slate-200 dark:bg-slate-800 text-xs font-semibold">
              {(['test', 'val'] as const).map((s) => (
                <button
                  key={s}
                  onClick={() => setSplit(s)}
                  className={`px-3 py-1 rounded-md transition ${
                    split === s
                      ? 'bg-white dark:bg-slate-900 text-cyan-500 shadow'
                      : 'text-slate-500'
                  }`}
                >
                  {s.toUpperCase()}
                </button>
              ))}
            </div>
            <select
              value={classFilter}
              onChange={(e) => setClassFilter(e.target.value)}
              className="px-2.5 py-1.5 rounded-lg text-xs bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            >
              <option value="all">Tất cả 8 loại lỗi</option>
              {overview.dataset.classes.map((c) => (
                <option key={c.id} value={c.name}>
                  {c.name} ({c.label_vi})
                </option>
              ))}
            </select>
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-400" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Tìm tên ảnh..."
                className="pl-8 pr-3 py-1.5 rounded-lg text-xs bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 w-36"
              />
            </div>
          </div>
        </div>

        {loadingSamples ? (
          <div className="py-8 flex justify-center">
            <Loader2 className="w-6 h-6 animate-spin text-cyan-500" />
          </div>
        ) : (
          <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-8 gap-2.5">
            {samples.map((s) => {
              const active = !uploadedFile && selectedSample?.name === s.name && selectedSample?.split === s.split
              return (
                <button
                  key={`${s.split}-${s.name}`}
                  onClick={() => handleSamplePick(s)}
                  className={`group relative rounded-xl overflow-hidden border-2 transition text-left ${
                    active
                      ? 'border-cyan-500 ring-2 ring-cyan-500/30'
                      : 'border-transparent hover:border-slate-400 dark:hover:border-slate-600'
                  }`}
                >
                  <img
                    src={s.url}
                    alt={s.name}
                    className="w-full aspect-square object-cover bg-slate-950"
                    loading="lazy"
                  />
                  <div className="absolute top-1 right-1 px-1.5 py-0.5 rounded bg-black/75 text-[10px] font-mono text-emerald-400 font-bold">
                    {s.gt_count} GT
                  </div>
                  <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/90 via-black/60 to-transparent px-1.5 py-1">
                    <div className="text-[9px] font-mono text-white truncate">{s.name}</div>
                  </div>
                </button>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}
