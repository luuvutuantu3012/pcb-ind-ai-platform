import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertTriangle,
  Camera,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Eye,
  EyeOff,
  FileJson,
  FileText,
  HeartPulse,
  Image as ImageIcon,
  Info,
  Loader2,
  ScanLine,
  Search,
  SlidersHorizontal,
  Sparkles,
  Upload,
  XCircle,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { DefectCanvas } from '../components/DefectCanvas'
import { api, IS_STATIC_MODE, severityBadge } from '../lib/api'
import { computeBoardHealthScore, exportInspectionClient } from '../lib/staticEngine'
import type { InspectionRecord, MetaResponse, SampleItem } from '../types'

interface InspectPageProps {
  meta: MetaResponse
  loadedRecord?: InspectionRecord | null
  onClearLoaded?: () => void
  onSaved?: () => void
}

export const InspectPage: React.FC<InspectPageProps> = ({
  meta,
  loadedRecord,
  onClearLoaded,
  onSaved,
}) => {
  const [engine, setEngine] = useState<'Ensemble' | 'Ensemble-TTA' | 'YOLO26n' | 'YOLOv8n' | 'D-FINE-n'>('Ensemble')
  const [conf, setConf] = useState(0.35)
  const [iou, setIou] = useState(0.45)
  const [mode, setMode] = useState<'live' | 'demo'>('live')
  const [showLabels, setShowLabels] = useState(true)
  const [showGt, setShowGt] = useState(false)
  const [zoomMode, setZoomMode] = useState(false)

  const [split, setSplit] = useState<'test' | 'val'>('test')
  const [classFilter, setClassFilter] = useState('all')
  const [search, setSearch] = useState('')
  const [samples, setSamples] = useState<SampleItem[]>([])
  const [selectedSample, setSelectedSample] = useState<SampleItem | null>(null)
  const [uploadedFile, setUploadedFile] = useState<File | null>(null)
  const [uploadedUrl, setUploadedUrl] = useState<string | null>(null)

  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<InspectionRecord | null>(null)
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null)
  const [showAllEngines, setShowAllEngines] = useState(false)
  const [showParams, setShowParams] = useState(false)
  const [autoScan, setAutoScan] = useState(true)
  const [showRawOnly, setShowRawOnly] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [copied, setCopied] = useState(false)
  const [scanTrigger, setScanTrigger] = useState(0)

  const fileRef = useRef<HTMLInputElement>(null)
  const cameraRef = useRef<HTMLInputElement>(null)

  const loadSamples = useCallback(async () => {
    try {
      const res = await api.getSamples(split, classFilter, search, 16)
      setSamples(res.items)
      if (!selectedSample && !uploadedFile && !loadedRecord && res.items.length > 0) {
        setSelectedSample(res.items[0])
      }
    } catch {
      // ignore
    }
  }, [split, classFilter, search])

  useEffect(() => {
    loadSamples()
  }, [loadSamples])

  useEffect(() => {
    if (loadedRecord) {
      setResult(loadedRecord)
      setSelectedIdx(loadedRecord.detections.length > 0 ? 0 : null)
    }
  }, [loadedRecord])

  // Support Ctrl+V image paste!
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items
      if (!items) return
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const f = item.getAsFile()
          if (f) {
            handleFile(f)
            break
          }
        }
      }
    }
    window.addEventListener('paste', onPaste)
    return () => window.removeEventListener('paste', onPaste)
  }, [])

  const handleFile = (f: File | null) => {
    if (!f) return
    onClearLoaded?.()
    if (uploadedUrl) URL.revokeObjectURL(uploadedUrl)
    setUploadedFile(f)
    setUploadedUrl(URL.createObjectURL(f))
    setSelectedSample(null)
    setResult(null)
    setSelectedIdx(null)
    setError(null)
    if (autoScan) setScanTrigger((n) => n + 1)
  }

  const handleSample = (s: SampleItem) => {
    onClearLoaded?.()
    if (uploadedUrl) URL.revokeObjectURL(uploadedUrl)
    setUploadedFile(null)
    setUploadedUrl(null)
    setSelectedSample(s)
    setResult(null)
    setSelectedIdx(null)
    setError(null)
    if (autoScan) setScanTrigger((n) => n + 1)
  }

  // Smooth Auto-Scan whenever user picks/uploads/pastes/drops a new PCB image
  useEffect(() => {
    if (scanTrigger > 0 && (uploadedFile || selectedSample) && !running) {
      runInspect()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scanTrigger])

  const copySummary = async () => {
    if (!result) return
    const score = computeBoardHealthScore(result)
    const detLines =
      result.detections.length > 0
        ? result.detections
            .map((d, i) => `  ${i + 1}. ${d.label_vi} (${d.class_name}) — ${(d.confidence * 100).toFixed(1)}% [${d.severity_vi}]`)
            .join('\n')
        : '  - Không phát hiện khuyết tật'
    const text = `[PCB AOI] ${result.source_name}\nPhán quyết: ${result.verdict_info.verdict_vi} | Điểm chất lượng: ${score}/100\nEngine: ${result.engine} (${result.latency_ms.toFixed(1)} ms) | Tổng lỗi: ${result.total_defects}\nChi tiết:\n${detLines}\nKhuyến nghị: ${result.verdict_info.recommendation}`
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1800)
    } catch {
      // ignore clipboard restrictions
    }
  }

  const runInspect = async () => {
    if (!uploadedFile && !selectedSample) {
      setError('Vui lòng tải ảnh PCB hoặc chọn ảnh mẫu.')
      return
    }
    setRunning(true)
    setError(null)
    setSelectedIdx(null)
    setZoomMode(false)
    try {
      const fd = new FormData()
      if (uploadedFile) {
        fd.append('file', uploadedFile)
      } else if (selectedSample) {
        fd.append('sample_split', selectedSample.split)
        fd.append('sample_name', selectedSample.name)
      }
      fd.append('engine', engine)
      fd.append('conf', String(conf))
      fd.append('iou', String(iou))
      fd.append('imgsz', '640')
      fd.append('mode', mode)
      fd.append('save_history', 'true')
      const res = await api.inspect(fd)
      setResult(res)
      if (res.detections.length > 0) setSelectedIdx(0)
      onSaved?.()
    } catch (e: any) {
      setError(e.message)
    } finally {
      setRunning(false)
    }
  }

  const activeImg = result?.original_url || uploadedUrl || selectedSample?.url || ''
  const activeW = result?.image_width || selectedSample?.width || 300
  const activeH = result?.image_height || selectedSample?.height || 300
  const activeDet = selectedIdx !== null && result ? result.detections[selectedIdx] : null
  const activeKb = activeDet ? meta.defects.find((d) => d.name === activeDet.class_name) : null

  const verdictStyle =
    result?.verdict === 'PASS'
      ? {
          bg: 'bg-emerald-500',
          soft: 'bg-emerald-50 dark:bg-emerald-950/40 border-emerald-200 dark:border-emerald-800 text-emerald-800 dark:text-emerald-200',
          icon: CheckCircle2,
        }
      : result?.verdict === 'WARNING'
      ? {
          bg: 'bg-amber-500',
          soft: 'bg-amber-50 dark:bg-amber-950/40 border-amber-200 dark:border-amber-800 text-amber-800 dark:text-amber-200',
          icon: AlertTriangle,
        }
      : {
          bg: 'bg-red-600',
          soft: 'bg-red-50 dark:bg-red-950/40 border-red-200 dark:border-red-800 text-red-800 dark:text-red-200',
          icon: XCircle,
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
        if (f && f.type.startsWith('image/')) handleFile(f)
      }}
    >
      {dragging && (
        <div className="fixed inset-0 z-50 bg-teal-950/70 backdrop-blur-sm flex items-center justify-center pointer-events-none p-6">
          <div className="rounded-3xl border-2 border-dashed border-teal-400 bg-slate-900/90 px-10 py-8 text-center text-white shadow-2xl">
            <Upload className="w-10 h-10 text-teal-400 mx-auto mb-2 animate-bounce" />
            <div className="text-lg font-extrabold">Thả ảnh bo mạch PCB vào đây</div>
            <div className="text-xs text-slate-300 mt-1">Hệ thống sẽ tự động quét AI ngay lập tức</div>
          </div>
        </div>
      )}
      {/* Top Engine & Action Bar */}
      <div className="aoi-card p-5 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-extrabold tracking-tight flex items-center gap-2">
              <ScanLine className="w-5 h-5 text-teal-600 dark:text-teal-400" />
              Kiểm tra & Phân biệt Lỗi Bo mạch PCB
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Tải ảnh, dán ảnh trực tiếp (<kbd className="px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800 font-mono text-[10px]">Ctrl+V</kbd>) hoặc chọn ảnh mẫu PCB-IND v4 để phân loại 8 loại lỗi và đánh giá PASS / NG tự động.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => cameraRef.current?.click()}
              className="px-3.5 py-2 rounded-xl border border-cyan-500/50 bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-700 dark:text-cyan-300 text-xs font-semibold flex items-center gap-1.5 transition"
              title="Chụp ảnh bo mạch trực tiếp từ camera điện thoại"
            >
              <Camera className="w-4 h-4" />
              Chụp ảnh PCB
            </button>
            <input
              ref={cameraRef}
              type="file"
              accept="image/*"
              capture="environment"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0] || null)}
            />
            <button
              onClick={() => fileRef.current?.click()}
              className="px-3.5 py-2 rounded-xl border border-dashed border-teal-500/60 bg-teal-500/5 hover:bg-teal-500/10 text-teal-700 dark:text-teal-300 text-xs font-semibold flex items-center gap-1.5 transition"
            >
              <Upload className="w-4 h-4" />
              Tải ảnh
            </button>
            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0] || null)}
            />
            <button
              onClick={runInspect}
              disabled={running || (!uploadedFile && !selectedSample)}
              className="w-full sm:w-auto justify-center px-5 py-2.5 rounded-xl bg-gradient-to-r from-teal-600 to-cyan-600 hover:from-teal-500 hover:to-cyan-500 disabled:opacity-50 text-white text-sm font-bold shadow-lg shadow-teal-600/25 flex items-center gap-2 transition"
            >
              {running ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" /> Đang quét AI...
                </>
              ) : (
                <>
                  <ScanLine className="w-4 h-4" /> Phân tích lỗi ngay
                </>
              )}
            </button>
          </div>
        </div>

        {/* Smart Quick-Preset Bar (fast 1-tap selection on Mobile & Desktop) */}
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-1.5 overflow-x-auto no-scrollbar py-0.5">
            <span className="text-[11px] font-semibold text-slate-500 flex items-center gap-1 shrink-0">
              <Sparkles className="w-3.5 h-3.5 text-teal-500" /> Chế độ nhanh:
            </span>
            {[
              { id: 'Ensemble' as const, label: 'Chuẩn nhất (WBF 3 AI)' },
              { id: 'YOLOv8n' as const, label: 'Siêu nhanh (>100 FPS)' },
              { id: 'D-FINE-n' as const, label: 'Bắt lỗi khó (D-FINE)' },
              { id: 'Ensemble-TTA' as const, label: 'Tối đa (WBF+TTA)' },
            ].map((p) => (
              <button
                key={p.id}
                onClick={() => setEngine(p.id)}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold whitespace-nowrap transition ${
                  engine === p.id
                    ? 'bg-teal-600 text-white shadow-sm'
                    : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
          <button
            onClick={() => setShowAllEngines((v) => !v)}
            className="sm:hidden text-[11px] font-semibold text-teal-600 dark:text-teal-400 flex items-center gap-1"
          >
            {showAllEngines ? 'Ẩn 5 engine' : 'Xem đủ 5 engine'}
            {showAllEngines ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>

        {/* Engine selector cards (always visible sm+, toggleable on mobile) */}
        <div className={`${showAllEngines ? 'grid' : 'hidden'} sm:grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5`}>
          {meta.engines.map((eng) => {
            const active = engine === eng.id
            return (
              <button
                key={eng.id}
                onClick={() => setEngine(eng.id)}
                className={`p-3 rounded-xl border text-left transition ${
                  active
                    ? 'border-teal-500 bg-teal-50 dark:bg-teal-950/40 ring-1 ring-teal-500/40'
                    : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold">{eng.name}</span>
                  <span className="text-[9px] font-semibold px-1.5 py-0.5 rounded-full bg-teal-600/10 text-teal-700 dark:text-teal-300 whitespace-nowrap">
                    {eng.badge}
                  </span>
                </div>
                <p className="text-[11px] text-slate-500 mt-1 line-clamp-2">{eng.desc}</p>
              </button>
            )
          })}
        </div>

        {/* Mobile toggle for sliders */}
        <button
          onClick={() => setShowParams((s) => !s)}
          className="md:hidden w-full flex items-center justify-between px-3 py-2 rounded-xl bg-slate-100 dark:bg-slate-800/70 text-xs font-semibold text-slate-600 dark:text-slate-300"
        >
          <span className="flex items-center gap-1.5">
            <SlidersHorizontal className="w-3.5 h-3.5 text-teal-500" />
            Ngưỡng AI (Conf {conf.toFixed(2)} · IoU {iou.toFixed(2)} · {mode.toUpperCase()})
          </span>
          {showParams ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>

        {/* Parameter strip */}
        <div className={`${showParams ? 'grid' : 'hidden'} md:grid grid-cols-1 md:grid-cols-4 gap-4 pt-3 border-t border-slate-200 dark:border-slate-800 text-xs`}>
          <div>
            <div className="flex justify-between mb-1">
              <span className="text-slate-500">Độ nhạy (Confidence)</span>
              <span className="font-mono font-bold">{conf.toFixed(2)}</span>
            </div>
            <input type="range" min={0.1} max={0.9} step={0.05} value={conf} onChange={(e) => setConf(+e.target.value)} className="w-full accent-teal-600" />
          </div>
          <div>
            <div className="flex justify-between mb-1">
              <span className="text-slate-500">Ngưỡng chồng lấp (IoU)</span>
              <span className="font-mono font-bold">{iou.toFixed(2)}</span>
            </div>
            <input type="range" min={0.15} max={0.85} step={0.05} value={iou} onChange={(e) => setIou(+e.target.value)} className="w-full accent-teal-600" />
          </div>
          <div className="flex items-center gap-3 flex-wrap pt-2">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={autoScan} onChange={(e) => setAutoScan(e.target.checked)} className="accent-teal-600" />
              Tự quét ảnh mới
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={showLabels} onChange={(e) => setShowLabels(e.target.checked)} className="accent-teal-600" />
              Hiện nhãn
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input type="checkbox" checked={showGt} onChange={(e) => setShowGt(e.target.checked)} className="accent-emerald-600" />
              So với GT
            </label>
          </div>
          <div className="flex items-center md:justify-end gap-1.5 pt-1">
            <div className="inline-flex p-0.5 rounded-lg bg-slate-100 dark:bg-slate-800 font-semibold">
              <button
                onClick={() => setMode('live')}
                className={`px-3 py-1 rounded-md transition ${mode === 'live' ? 'bg-emerald-600 text-white shadow' : 'text-slate-500'}`}
              >
                Live {meta.runtime.cuda_available ? 'GPU' : 'CPU'}
              </button>
              <button
                onClick={() => setMode('demo')}
                className={`px-3 py-1 rounded-md transition ${mode === 'demo' ? 'bg-amber-500 text-white shadow' : 'text-slate-500'}`}
              >
                Demo
              </button>
            </div>
          </div>
        </div>

        {error && (
          <div className="rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-800 px-4 py-2.5 text-xs text-red-600 dark:text-red-400">
            {error}
          </div>
        )}
      </div>

      {/* Verdict Banner + Smart Board Health Score */}
      {result && (() => {
        const Icon = verdictStyle.icon
        const healthScore = computeBoardHealthScore(result)
        return (
          <div className={`rounded-2xl border p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3 ${verdictStyle.soft}`}>
            <div className="flex items-start gap-3 flex-1">
              <div className={`p-2.5 rounded-xl text-white ${verdictStyle.bg} shrink-0`}>
                <Icon className="w-5 h-5" />
              </div>
              <div className="flex-1 min-w-0">
                <div className="font-extrabold text-base flex items-center gap-2 flex-wrap">
                  {result.verdict_info.verdict_vi}
                  <span className="inline-flex items-center gap-1 text-[11px] font-mono font-bold px-2 py-0.5 rounded-full bg-white/75 dark:bg-slate-900/75 border border-current/20">
                    <HeartPulse className="w-3 h-3" />
                    Chất lượng: {healthScore}/100
                  </span>
                  <span className="text-xs font-mono font-semibold opacity-75">
                    · {result.engine} · {result.latency_ms.toFixed(1)} ms · {result.total_defects} lỗi
                  </span>
                </div>
                <div className="w-full max-w-xs h-1.5 rounded-full bg-black/10 dark:bg-white/10 overflow-hidden mt-1.5">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${
                      healthScore >= 85 ? 'bg-emerald-500' : healthScore >= 55 ? 'bg-amber-500' : 'bg-red-500'
                    }`}
                    style={{ width: `${healthScore}%` }}
                  />
                </div>
                <div className="text-xs mt-1">{result.verdict_info.reason}</div>
                <div className="text-[11px] opacity-80 mt-0.5">
                  <strong>Khuyến nghị:</strong> {result.verdict_info.recommendation}
                </div>
              </div>
            </div>
            {result.id && (
              <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                <button
                  onClick={copySummary}
                  className="px-3 py-1.5 rounded-lg bg-white/85 dark:bg-slate-900/75 border border-current/20 text-xs font-semibold flex items-center gap-1 hover:opacity-90 transition"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Đã copy' : 'Copy báo cáo'}
                </button>
                <a
                  href={result.annotated_url || `/api/inspections/${result.id}/image/annotated`}
                  download={`${result.source_name}_detected.jpg`}
                  className="px-3 py-1.5 rounded-lg bg-white/85 dark:bg-slate-900/75 border border-current/20 text-xs font-semibold flex items-center gap-1"
                >
                  <Download className="w-3.5 h-3.5" /> Ảnh lỗi
                </a>
                {IS_STATIC_MODE ? (
                  <>
                    <button
                      onClick={() => exportInspectionClient(result, 'pdf')}
                      className="px-3 py-1.5 rounded-lg bg-white/85 dark:bg-slate-900/75 border border-current/20 text-xs font-semibold flex items-center gap-1"
                    >
                      <FileText className="w-3.5 h-3.5" /> In / PDF
                    </button>
                    <button
                      onClick={() => exportInspectionClient(result, 'json')}
                      className="px-3 py-1.5 rounded-lg bg-white/85 dark:bg-slate-900/75 border border-current/20 text-xs font-semibold flex items-center gap-1"
                    >
                      <FileJson className="w-3.5 h-3.5" /> JSON
                    </button>
                  </>
                ) : (
                  <>
                    <a
                      href={`/api/inspections/${result.id}/export/pdf`}
                      className="px-3 py-1.5 rounded-lg bg-white/85 dark:bg-slate-900/75 border border-current/20 text-xs font-semibold flex items-center gap-1"
                    >
                      <FileText className="w-3.5 h-3.5" /> PDF
                    </a>
                    <a
                      href={`/api/inspections/${result.id}/export/json`}
                      className="px-3 py-1.5 rounded-lg bg-white/85 dark:bg-slate-900/75 border border-current/20 text-xs font-semibold flex items-center gap-1"
                    >
                      <FileJson className="w-3.5 h-3.5" /> JSON
                    </a>
                  </>
                )}
              </div>
            )}
          </div>
        )
      })()}

      {/* Main Split Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Interactive Canvas */}
        <div className="lg:col-span-6 aoi-card p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="text-xs font-bold truncate">
              {result?.source_name || uploadedFile?.name || selectedSample?.name || 'Chưa chọn ảnh'}
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
              {result && (
                <button
                  onClick={() => setShowRawOnly((r) => !r)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold flex items-center gap-1 transition ${
                    showRawOnly
                      ? 'bg-amber-500/20 text-amber-500 border border-amber-500/30'
                      : 'bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700'
                  }`}
                  title="Bật/tắt khung phát hiện để so sánh với ảnh gốc"
                >
                  {showRawOnly ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                  {showRawOnly ? 'Hiện khung AI' : 'Xem ảnh gốc'}
                </button>
              )}
              <button
                disabled={selectedIdx === null}
                onClick={() => setZoomMode((z) => !z)}
                className="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 disabled:opacity-40 flex items-center gap-1"
              >
                {zoomMode ? <ZoomOut className="w-3.5 h-3.5" /> : <ZoomIn className="w-3.5 h-3.5" />}
                {zoomMode ? 'Thu nhỏ' : 'Phóng to lỗi'}
              </button>
            </div>
          </div>

          <div className="relative">
            {activeImg ? (
              <DefectCanvas
                imageUrl={activeImg}
                width={activeW}
                height={activeH}
                detections={showRawOnly ? [] : result?.detections || []}
                groundTruth={showRawOnly ? undefined : result?.ground_truth || selectedSample?.ground_truth}
                showLabels={showLabels}
                showGt={showGt}
                selectedIndex={selectedIdx}
                onSelectIndex={(idx) => setSelectedIdx(idx)}
                zoomToSelected={zoomMode}
              />
            ) : (
              <div className="aspect-square rounded-2xl border border-dashed border-slate-300 dark:border-slate-700 flex flex-col items-center justify-center gap-2 text-xs text-slate-500">
                <Upload className="w-6 h-6 text-teal-500/70" />
                <span>Kéo thả, dán Ctrl+V, chụp Camera hoặc chọn ảnh mẫu PCB</span>
              </div>
            )}
            {running && (
              <div className="absolute inset-0 rounded-2xl bg-slate-950/60 backdrop-blur-[2px] flex flex-col items-center justify-center gap-2 text-white">
                <Loader2 className="w-8 h-8 animate-spin text-teal-400" />
                <div className="text-xs font-bold tracking-wide">AI đang phân tích bo mạch ({engine})...</div>
                <div className="text-[10px] text-slate-300">Đang xử lý tuần tự an toàn, vui lòng chờ giây lát</div>
              </div>
            )}
          </div>

          {result?.ensemble_meta && (
            <div className="text-[11px] aoi-sub px-3 py-2 flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-teal-700 dark:text-teal-300">
                Tổng hợp Weighted Boxes Fusion (3 mô hình):
              </span>
              <span className="font-mono text-slate-500">
                YOLO26n: {result.ensemble_meta.per_model_counts.YOLO26n} · YOLOv8n:{' '}
                {result.ensemble_meta.per_model_counts.YOLOv8n} · D-FINE-n:{' '}
                {result.ensemble_meta.per_model_counts['D-FINE-n']}
              </span>
            </div>
          )}
        </div>

        {/* Right: Defect List & Vietnamese Explanation Panel */}
        <div className="lg:col-span-6 space-y-4">
          <div className="aoi-card p-4 space-y-3">
            <h2 className="text-sm font-bold flex items-center justify-between">
              <span>Danh sách lỗi phát hiện ({result?.total_defects ?? 0})</span>
              {result && (
                <span className="text-[11px] font-mono text-slate-500">
                  Conf TB: {(result.avg_confidence * 100).toFixed(1)}%
                </span>
              )}
            </h2>

            {!result ? (
              <div className="py-8 text-center text-xs text-slate-500">
                Nhấn <strong>Phân tích lỗi ngay</strong> để xem chi tiết từng lỗi trên bo mạch.
              </div>
            ) : result.detections.length === 0 ? (
              <div className="py-8 text-center text-xs text-emerald-600 dark:text-emerald-400 font-medium">
                Bo mạch sạch — không phát hiện khuyết tật nào!
              </div>
            ) : (
              <div className="max-h-56 overflow-y-auto space-y-1.5 pr-1">
                {result.detections.map((d, idx) => {
                  const badge = severityBadge(d.severity)
                  const active = selectedIdx === idx
                  return (
                    <button
                      key={idx}
                      onClick={() => setSelectedIdx(active ? null : idx)}
                      className={`w-full text-left px-3 py-2 rounded-xl border transition flex items-center justify-between gap-2 ${
                        active
                          ? 'border-teal-600 bg-teal-50 dark:bg-teal-950/35'
                          : 'border-slate-200 dark:border-slate-800 hover:bg-slate-50 dark:hover:bg-slate-800/40'
                      }`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span
                          className="w-6 h-6 rounded-lg text-white text-[11px] font-bold flex items-center justify-center shrink-0"
                          style={{ backgroundColor: d.color }}
                        >
                          {idx + 1}
                        </span>
                        <div className="min-w-0">
                          <div className="text-xs font-bold truncate">
                            {d.label_vi}{' '}
                            <span className="font-mono font-normal text-slate-400">({d.class_name})</span>
                          </div>
                          <div className="flex items-center gap-1.5 mt-0.5 flex-wrap">
                            <span className={`text-[10px] px-1.5 py-0.5 rounded border font-semibold ${badge.cls}`}>
                              {badge.label}
                            </span>
                            {d.votes && (
                              <span className="text-[10px] font-mono text-teal-600 dark:text-teal-400 font-semibold">
                                Vote {d.votes}/3
                              </span>
                            )}
                            <span className="text-[10px] text-slate-400 font-mono">
                              {d.width_px}×{d.height_px}px ({d.area_pct}%)
                            </span>
                          </div>
                        </div>
                      </div>
                      <div className="text-right shrink-0 font-mono">
                        <div className="text-xs font-bold">{(d.confidence * 100).toFixed(1)}%</div>
                      </div>
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          {/* Selected defect explanation card */}
          {activeDet && activeKb && (
            <div className="aoi-card p-4 space-y-3 border-l-4" style={{ borderLeftColor: activeKb.color }}>
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider flex items-center gap-1">
                    <Info className="w-3.5 h-3.5" /> Hướng dẫn phân biệt lỗi #{(selectedIdx ?? 0) + 1}
                  </div>
                  <h3 className="text-base font-extrabold mt-0.5" style={{ color: activeKb.color }}>
                    {activeKb.label_vi}
                  </h3>
                </div>
                <span className={`text-[10px] px-2 py-1 rounded-full border font-bold ${severityBadge(activeKb.severity).cls}`}>
                  {activeKb.severity_vi}
                </span>
              </div>
              <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">{activeKb.description}</p>
              <div className="aoi-sub p-3 text-xs space-y-1">
                <div className="font-bold text-teal-700 dark:text-teal-300">Cách phân biệt với lỗi dễ nhầm lẫn:</div>
                <div className="text-slate-600 dark:text-slate-300 leading-relaxed">{activeKb.distinguish_from}</div>
              </div>
              <div className="text-xs space-y-1">
                <div className="font-bold">Hướng xử lý / Kiểm tra đề xuất:</div>
                <div className="text-slate-600 dark:text-slate-300 leading-relaxed">{activeKb.action}</div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Dataset Quick Picker */}
      <div className="aoi-card p-4 space-y-3">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-2">
          <div className="text-xs font-bold flex items-center gap-1.5">
            <ImageIcon className="w-4 h-4 text-teal-600" />
            Thư viện ảnh mẫu PCB-IND v4
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <select
              value={split}
              onChange={(e) => setSplit(e.target.value as 'test' | 'val')}
              className="px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            >
              <option value="test">Tập TEST</option>
              <option value="val">Tập VAL</option>
            </select>
            <select
              value={classFilter}
              onChange={(e) => setClassFilter(e.target.value)}
              className="px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700"
            >
              <option value="all">Tất cả 8 loại lỗi</option>
              {meta.defects.map((d) => (
                <option key={d.id} value={d.name}>
                  {d.label_vi} ({d.name})
                </option>
              ))}
            </select>
            <div className="relative">
              <Search className="w-3.5 h-3.5 absolute left-2 top-1/2 -translate-y-1/2 text-slate-400" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Tìm tên ảnh..."
                className="pl-7 pr-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 w-32"
              />
            </div>
          </div>
        </div>
        <div className="grid grid-cols-4 sm:grid-cols-6 md:grid-cols-8 gap-2">
          {samples.map((s) => {
            const active = !uploadedFile && selectedSample?.name === s.name
            return (
              <button
                key={`${s.split}-${s.name}`}
                onClick={() => handleSample(s)}
                className={`relative rounded-xl overflow-hidden border-2 transition ${
                  active ? 'border-teal-500 ring-2 ring-teal-500/30' : 'border-transparent hover:border-slate-400'
                }`}
              >
                <img src={s.url} alt={s.name} className="w-full aspect-square object-cover bg-slate-950" loading="lazy" />
                <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 to-transparent px-1 py-0.5 text-[9px] font-mono text-white truncate">
                  {s.name}
                </div>
              </button>
            )
          })}
        </div>
      </div>
    </div>
  )
}
