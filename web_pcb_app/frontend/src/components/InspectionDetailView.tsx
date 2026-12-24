import React, { useEffect, useState } from 'react'
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Download,
  FileJson,
  FileText,
  Info,
  XCircle,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { DefectCanvas } from './DefectCanvas'
import { severityBadge } from '../lib/api'
import type { InspectionRecord, MetaResponse } from '../types'

interface InspectionDetailViewProps {
  record: InspectionRecord
  meta: MetaResponse
  backLabel: string
  onBack: () => void
  index?: number
  total?: number
  onPrev?: () => void
  onNext?: () => void
}

export const InspectionDetailView: React.FC<InspectionDetailViewProps> = ({
  record,
  meta,
  backLabel,
  onBack,
  index,
  total,
  onPrev,
  onNext,
}) => {
  const [selectedIdx, setSelectedIdx] = useState<number | null>(
    record.detections.length > 0 ? 0 : null
  )
  const [showLabels, setShowLabels] = useState(true)
  const [showGt, setShowGt] = useState(false)
  const [zoomMode, setZoomMode] = useState(false)

  // Reset box selection & zoom whenever user switches to another image
  useEffect(() => {
    setSelectedIdx(record.detections.length > 0 ? 0 : null)
    setZoomMode(false)
  }, [record.id, record.source_name])

  // Keyboard shortcuts: Esc = Back, ArrowLeft / ArrowRight = Prev / Next
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onBack()
      } else if (e.key === 'ArrowLeft' && onPrev) {
        onPrev()
      } else if (e.key === 'ArrowRight' && onNext) {
        onNext()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onBack, onPrev, onNext])

  const activeDet = selectedIdx !== null ? record.detections[selectedIdx] : null
  const activeKb = activeDet ? meta.defects.find((d) => d.name === activeDet.class_name) : null
  const imgUrl = record.original_url || record.annotated_url || ''

  const verdictStyle =
    record.verdict === 'PASS'
      ? {
          bg: 'bg-emerald-500',
          soft: 'bg-emerald-50 dark:bg-emerald-950/40 border-emerald-200 dark:border-emerald-800 text-emerald-800 dark:text-emerald-200',
          icon: CheckCircle2,
        }
      : record.verdict === 'WARNING'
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

  const VerdictIcon = verdictStyle.icon

  return (
    <div className="space-y-4">
      {/* Top sticky navigation bar with Back & Prev/Next */}
      <div className="aoi-card p-3.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <button
            onClick={onBack}
            className="px-3.5 py-2 rounded-xl bg-slate-900 dark:bg-teal-600 hover:opacity-90 text-white text-xs font-bold flex items-center gap-1.5 shadow-sm transition"
          >
            <ArrowLeft className="w-4 h-4" />
            {backLabel}
          </button>
          <div className="min-w-0">
            <div className="text-sm font-extrabold font-mono truncate">{record.source_name}</div>
            <div className="text-[11px] text-slate-500">
              {record.engine} · {record.latency_ms.toFixed(1)} ms · Conf ≥ {record.conf_threshold}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {typeof index === 'number' && typeof total === 'number' && total > 1 && (
            <div className="inline-flex items-center gap-1 bg-slate-100 dark:bg-slate-800 rounded-xl p-1">
              <button
                onClick={onPrev}
                disabled={!onPrev}
                className="px-2.5 py-1 rounded-lg hover:bg-white dark:hover:bg-slate-700 disabled:opacity-35 text-xs font-semibold flex items-center gap-1 transition"
                title="Ảnh trước (←)"
              >
                <ChevronLeft className="w-4 h-4" /> Trước
              </button>
              <span className="px-2 text-xs font-mono font-bold text-slate-600 dark:text-slate-300">
                {index + 1} / {total}
              </span>
              <button
                onClick={onNext}
                disabled={!onNext}
                className="px-2.5 py-1 rounded-lg hover:bg-white dark:hover:bg-slate-700 disabled:opacity-35 text-xs font-semibold flex items-center gap-1 transition"
                title="Ảnh tiếp theo (→)"
              >
                Sau <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          )}

          {record.id && (
            <div className="flex items-center gap-1.5">
              <a
                href={`/api/inspections/${record.id}/image/annotated`}
                download={`${record.source_name}_detected.jpg`}
                className="px-2.5 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-xs font-semibold flex items-center gap-1"
              >
                <Download className="w-3.5 h-3.5" /> Ảnh lỗi
              </a>
              <a
                href={`/api/inspections/${record.id}/export/pdf`}
                className="px-2.5 py-1.5 rounded-lg bg-red-500/10 hover:bg-red-500/20 text-red-600 dark:text-red-400 text-xs font-semibold flex items-center gap-1"
              >
                <FileText className="w-3.5 h-3.5" /> PDF
              </a>
              <a
                href={`/api/inspections/${record.id}/export/json`}
                className="px-2.5 py-1.5 rounded-lg bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 text-xs font-semibold flex items-center gap-1"
              >
                <FileJson className="w-3.5 h-3.5" /> JSON
              </a>
            </div>
          )}
        </div>
      </div>

      {/* Verdict banner */}
      <div className={`rounded-2xl border p-4 flex items-start gap-3 ${verdictStyle.soft}`}>
        <div className={`p-2.5 rounded-xl text-white ${verdictStyle.bg} shrink-0`}>
          <VerdictIcon className="w-5 h-5" />
        </div>
        <div>
          <div className="font-extrabold text-base flex items-center gap-2 flex-wrap">
            {record.verdict_info?.verdict_vi || record.verdict}
            <span className="text-xs font-mono font-semibold opacity-75">
              · {record.total_defects} lỗi · Conf TB {(record.avg_confidence * 100).toFixed(1)}%
            </span>
          </div>
          {record.verdict_info?.reason && (
            <div className="text-xs mt-0.5">{record.verdict_info.reason}</div>
          )}
          {record.verdict_info?.recommendation && (
            <div className="text-[11px] opacity-85 mt-0.5">
              <strong>Khuyến nghị:</strong> {record.verdict_info.recommendation}
            </div>
          )}
        </div>
      </div>

      {/* Split Workspace: Canvas + Defect list & Vietnamese QA explanation */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 aoi-card p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-3">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showLabels}
                  onChange={(e) => setShowLabels(e.target.checked)}
                  className="accent-teal-600"
                />
                Hiện nhãn
              </label>
              {record.ground_truth && record.ground_truth.length > 0 && (
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showGt}
                    onChange={(e) => setShowGt(e.target.checked)}
                    className="accent-emerald-600"
                  />
                  So với GT ({record.ground_truth.length})
                </label>
              )}
            </div>
            <button
              disabled={selectedIdx === null}
              onClick={() => setZoomMode((z) => !z)}
              className="px-2.5 py-1 rounded-lg text-[11px] font-semibold bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 disabled:opacity-40 flex items-center gap-1"
            >
              {zoomMode ? <ZoomOut className="w-3.5 h-3.5" /> : <ZoomIn className="w-3.5 h-3.5" />}
              {zoomMode ? 'Thu nhỏ' : 'Phóng to lỗi'}
            </button>
          </div>

          <DefectCanvas
            imageUrl={imgUrl}
            width={record.image_width || 300}
            height={record.image_height || 300}
            detections={record.detections}
            groundTruth={record.ground_truth}
            showLabels={showLabels}
            showGt={showGt}
            selectedIndex={selectedIdx}
            onSelectIndex={setSelectedIdx}
            zoomToSelected={zoomMode}
          />
        </div>

        <div className="lg:col-span-6 space-y-4">
          <div className="aoi-card p-4 space-y-3">
            <h3 className="text-sm font-bold flex items-center justify-between">
              <span>Danh sách lỗi phát hiện ({record.total_defects})</span>
              <span className="text-[11px] font-mono text-slate-500">
                {record.image_width}×{record.image_height}px
              </span>
            </h3>

            {record.detections.length === 0 ? (
              <div className="py-8 text-center text-xs text-emerald-600 dark:text-emerald-400 font-medium">
                Bo mạch đạt chuẩn — không phát hiện khuyết tật nào!
              </div>
            ) : (
              <div className="max-h-60 overflow-y-auto space-y-1.5 pr-1">
                {record.detections.map((d, idx) => {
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
                            <span className="font-mono font-normal text-slate-400">
                              ({d.class_name})
                            </span>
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
                      <div className="text-right shrink-0 font-mono text-xs font-bold">
                        {(d.confidence * 100).toFixed(1)}%
                      </div>
                    </button>
                  )
                })}
              </div>
            )}
          </div>

          {activeDet && activeKb && (
            <div className="aoi-card p-4 space-y-3 border-l-4" style={{ borderLeftColor: activeKb.color }}>
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider flex items-center gap-1">
                    <Info className="w-3.5 h-3.5" /> Hướng dẫn phân biệt lỗi #{(selectedIdx ?? 0) + 1}
                  </div>
                  <h4 className="text-base font-extrabold mt-0.5" style={{ color: activeKb.color }}>
                    {activeKb.label_vi}
                  </h4>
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
    </div>
  )
}
