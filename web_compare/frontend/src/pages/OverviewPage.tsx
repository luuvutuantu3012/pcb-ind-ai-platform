import React, { useState } from 'react'
import {
  Activity,
  ArrowUpRight,
  Award,
  Brain,
  Cpu,
  Database,
  Download,
  Gauge,
  Layers,
  ShieldCheck,
  Sparkles,
  Trophy,
  Zap,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fmtMs, fmtParams, fmtPct, fmtTime } from '../lib/api'
import { MODEL_COLORS, MODEL_ORDER, type ModelId, type OverviewData } from '../types'

interface OverviewPageProps {
  data: OverviewData
  onNavigate: (tab: string) => void
}

export const OverviewPage: React.FC<OverviewPageProps> = ({ data, onNavigate }) => {
  const [split, setSplit] = useState<'test' | 'val'>('test')
  const [scenario, setScenario] = useState<'accuracy' | 'speed' | 'edge' | 'hard_defects'>('accuracy')

  const bench = data.benchmark
  const splitData = bench?.splits?.[split] || bench?.splits?.test || bench?.splits?.val
  const activeSplitName = bench?.splits?.[split] ? split : bench?.splits?.test ? 'test' : 'val'
  const ensembleWbf = bench?.ensemble_wbf?.[activeSplitName] || null

  // Determine winners cleanly
  const bestMap5095: ModelId | null = splitData
    ? MODEL_ORDER.reduce<ModelId | null>(
        (best, m) =>
          !splitData[m]
            ? best
            : !best || splitData[m].map50_95 > splitData[best].map50_95
            ? m
            : best,
        null
      )
    : MODEL_ORDER.reduce<ModelId | null>((best, m) => {
        const v = data.training[m]?.best_map50_95 ?? -1
        return !best || v > (data.training[best]?.best_map50_95 ?? -1) ? m : best
      }, null)

  const fastestModel: ModelId | null = splitData
    ? MODEL_ORDER.reduce<ModelId | null>(
        (best, m) =>
          !splitData[m]
            ? best
            : !best || splitData[m].latency_ms_mean < splitData[best].latency_ms_mean
            ? m
            : best,
        null
      )
    : null

  const bestF1Model: ModelId | null = splitData
    ? MODEL_ORDER.reduce<ModelId | null>(
        (best, m) =>
          !splitData[m]
            ? best
            : !best || splitData[m].metrics_best_f1.f1 > splitData[best].metrics_best_f1.f1
            ? m
            : best,
        null
      )
    : null

  // Build radar chart data
  const radarData = splitData
    ? (() => {
        const maxFps = Math.max(...MODEL_ORDER.map((m) => splitData[m]?.fps || 1))
        return [
          {
            metric: 'mAP@50',
            YOLO26n: +(splitData.YOLO26n.map50 * 100).toFixed(1),
            YOLOv8n: +(splitData.YOLOv8n.map50 * 100).toFixed(1),
            YOLOv8s: +(splitData.YOLOv8s.map50 * 100).toFixed(1),
            'D-FINE-n': +(splitData['D-FINE-n'].map50 * 100).toFixed(1),
          },
          {
            metric: 'mAP@50:95',
            YOLO26n: +(splitData.YOLO26n.map50_95 * 100).toFixed(1),
            YOLOv8n: +(splitData.YOLOv8n.map50_95 * 100).toFixed(1),
            YOLOv8s: +(splitData.YOLOv8s.map50_95 * 100).toFixed(1),
            'D-FINE-n': +(splitData['D-FINE-n'].map50_95 * 100).toFixed(1),
          },
          {
            metric: 'mAP@75',
            YOLO26n: +(splitData.YOLO26n.map75 * 100).toFixed(1),
            YOLOv8n: +(splitData.YOLOv8n.map75 * 100).toFixed(1),
            YOLOv8s: +(splitData.YOLOv8s.map75 * 100).toFixed(1),
            'D-FINE-n': +(splitData['D-FINE-n'].map75 * 100).toFixed(1),
          },
          {
            metric: 'AR@100',
            YOLO26n: +(splitData.YOLO26n.ar100 * 100).toFixed(1),
            YOLOv8n: +(splitData.YOLOv8n.ar100 * 100).toFixed(1),
            YOLOv8s: +(splitData.YOLOv8s.ar100 * 100).toFixed(1),
            'D-FINE-n': +(splitData['D-FINE-n'].ar100 * 100).toFixed(1),
          },
          {
            metric: 'Best F1',
            YOLO26n: +(splitData.YOLO26n.metrics_best_f1.f1 * 100).toFixed(1),
            YOLOv8n: +(splitData.YOLOv8n.metrics_best_f1.f1 * 100).toFixed(1),
            YOLOv8s: +(splitData.YOLOv8s.metrics_best_f1.f1 * 100).toFixed(1),
            'D-FINE-n': +(splitData['D-FINE-n'].metrics_best_f1.f1 * 100).toFixed(1),
          },
          {
            metric: 'Tốc độ',
            YOLO26n: +((splitData.YOLO26n.fps / maxFps) * 100).toFixed(1),
            YOLOv8n: +((splitData.YOLOv8n.fps / maxFps) * 100).toFixed(1),
            YOLOv8s: +((splitData.YOLOv8s.fps / maxFps) * 100).toFixed(1),
            'D-FINE-n': +((splitData['D-FINE-n'].fps / maxFps) * 100).toFixed(1),
          },
        ]
      })()
    : []

  const coreBarData = splitData
    ? [
        {
          name: 'mAP@50',
          YOLO26n: +(splitData.YOLO26n.map50 * 100).toFixed(2),
          YOLOv8n: +(splitData.YOLOv8n.map50 * 100).toFixed(2),
          YOLOv8s: +(splitData.YOLOv8s.map50 * 100).toFixed(2),
          'D-FINE-n': +(splitData['D-FINE-n'].map50 * 100).toFixed(2),
          ...(ensembleWbf ? { 'Ensemble-WBF': +(ensembleWbf.map50 * 100).toFixed(2) } : {}),
        },
        {
          name: 'mAP@50:95',
          YOLO26n: +(splitData.YOLO26n.map50_95 * 100).toFixed(2),
          YOLOv8n: +(splitData.YOLOv8n.map50_95 * 100).toFixed(2),
          YOLOv8s: +(splitData.YOLOv8s.map50_95 * 100).toFixed(2),
          'D-FINE-n': +(splitData['D-FINE-n'].map50_95 * 100).toFixed(2),
          ...(ensembleWbf ? { 'Ensemble-WBF': +(ensembleWbf.map50_95 * 100).toFixed(2) } : {}),
        },
        {
          name: 'mAP@75',
          YOLO26n: +(splitData.YOLO26n.map75 * 100).toFixed(2),
          YOLOv8n: +(splitData.YOLOv8n.map75 * 100).toFixed(2),
          YOLOv8s: +(splitData.YOLOv8s.map75 * 100).toFixed(2),
          'D-FINE-n': +(splitData['D-FINE-n'].map75 * 100).toFixed(2),
          ...(ensembleWbf ? { 'Ensemble-WBF': +(ensembleWbf.map75 * 100).toFixed(2) } : {}),
        },
        {
          name: 'AR@100',
          YOLO26n: +(splitData.YOLO26n.ar100 * 100).toFixed(2),
          YOLOv8n: +(splitData.YOLOv8n.ar100 * 100).toFixed(2),
          YOLOv8s: +(splitData.YOLOv8s.ar100 * 100).toFixed(2),
          'D-FINE-n': +(splitData['D-FINE-n'].map50 ? splitData['D-FINE-n'].ar100 * 100 : 0).toFixed(2),
          ...(ensembleWbf ? { 'Ensemble-WBF': +(ensembleWbf.ar100 * 100).toFixed(2) } : {}),
        },
        {
          name: 'Best F1',
          YOLO26n: +(splitData.YOLO26n.metrics_best_f1.f1 * 100).toFixed(2),
          YOLOv8n: +(splitData.YOLOv8n.metrics_best_f1.f1 * 100).toFixed(2),
          YOLOv8s: +(splitData.YOLOv8s.metrics_best_f1.f1 * 100).toFixed(2),
          'D-FINE-n': +(splitData['D-FINE-n'].metrics_best_f1.f1 * 100).toFixed(2),
          ...(ensembleWbf ? { 'Ensemble-WBF': +(ensembleWbf.metrics_best_f1.f1 * 100).toFixed(2) } : {}),
        },
      ]
    : []

  const totalImages =
    data.dataset.splits.train + data.dataset.splits.val + data.dataset.splits.test

  return (
    <div className="space-y-6">
      {/* Hero header */}
      <div className="glass-panel p-6 relative overflow-hidden">
        <div className="absolute -right-16 -top-16 w-72 h-72 rounded-full bg-cyan-500/10 blur-3xl pointer-events-none" />
        <div className="absolute right-32 -bottom-20 w-72 h-72 rounded-full bg-violet-500/10 blur-3xl pointer-events-none" />
        <div className="relative flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-2 max-w-2xl">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold bg-cyan-500/10 text-cyan-600 dark:text-cyan-300 border border-cyan-500/20">
              <Sparkles className="w-3.5 h-3.5" />
              PCB-IND v4 · So sánh hợp nhất 4 mô hình Object Detection thực tế
            </div>
            <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight">
              YOLO26n <span className="text-slate-400 font-normal">·</span> YOLOv8n{' '}
              <span className="text-slate-400 font-normal">·</span> YOLOv8s{' '}
              <span className="text-slate-400 font-normal">·</span> D-FINE-n
            </h1>
            <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
              Đánh giá công bằng trên cùng bộ dữ liệu lỗi bo mạch công nghiệp{' '}
              <strong className="text-slate-800 dark:text-slate-200">
                {totalImages.toLocaleString()} ảnh ({data.dataset.num_classes} lớp lỗi)
              </strong>
              , cùng kích thước đầu vào 640×640 và cùng giao thức{' '}
              <code className="font-mono text-xs px-1.5 py-0.5 rounded bg-slate-200 dark:bg-slate-800">
                faster-coco-eval
              </code>
              .
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={() => onNavigate('lab')}
              className="px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white text-sm font-semibold shadow-lg shadow-cyan-500/20 transition flex items-center gap-2"
            >
              <Zap className="w-4 h-4" />
              Chạy so sánh trực tiếp
            </button>
            {bench && (
              <a
                href="/api/benchmark/export/md"
                className="px-4 py-2.5 rounded-xl border border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 text-sm font-medium transition flex items-center gap-2"
              >
                <Download className="w-4 h-4" />
                Xuất báo cáo MD
              </a>
            )}
          </div>
        </div>
      </div>

      {/* Top KPI strip (2x2 compact on mobile, 4-col on desktop) */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 sm:gap-4">
        <div className="glass-card p-3.5 sm:p-4">
          <div className="flex items-center justify-between text-[11px] sm:text-xs text-slate-500 dark:text-slate-400 mb-1.5 sm:mb-2">
            <span className="truncate">Dẫn đầu mAP@50:95</span>
            <Trophy className="w-4 h-4 text-amber-400 shrink-0" />
          </div>
          <div className="text-lg sm:text-2xl font-extrabold metric-value" style={{ color: bestMap5095 ? MODEL_COLORS[bestMap5095] : undefined }}>
            {bestMap5095 || '—'}
          </div>
          <div className="text-[11px] sm:text-xs text-slate-500 mt-1 metric-value">
            {splitData && bestMap5095
              ? `${fmtPct(splitData[bestMap5095].map50_95)} · ${fmtPct(splitData[bestMap5095].map50)}`
              : bestMap5095
              ? `${fmtPct(data.training[bestMap5095].best_map50_95)} (val)`
              : 'Chưa có dữ liệu'}
          </div>
        </div>

        <div className="glass-card p-3.5 sm:p-4">
          <div className="flex items-center justify-between text-[11px] sm:text-xs text-slate-500 dark:text-slate-400 mb-1.5 sm:mb-2">
            <span className="truncate">Nhanh nhất</span>
            <Gauge className="w-4 h-4 text-cyan-400 shrink-0" />
          </div>
          <div className="text-lg sm:text-2xl font-extrabold metric-value" style={{ color: fastestModel ? MODEL_COLORS[fastestModel] : undefined }}>
            {fastestModel || '—'}
          </div>
          <div className="text-[11px] sm:text-xs text-slate-500 mt-1 metric-value">
            {splitData && fastestModel
              ? `${fmtMs(splitData[fastestModel].latency_ms_mean)} (${splitData[fastestModel].fps.toFixed(0)} FPS)`
              : '—'}
          </div>
        </div>

        <div className="glass-card p-3.5 sm:p-4">
          <div className="flex items-center justify-between text-[11px] sm:text-xs text-slate-500 dark:text-slate-400 mb-1.5 sm:mb-2">
            <span className="truncate">Best F1 đơn</span>
            <Award className="w-4 h-4 text-emerald-400 shrink-0" />
          </div>
          <div className="text-lg sm:text-2xl font-extrabold metric-value" style={{ color: bestF1Model ? MODEL_COLORS[bestF1Model] : undefined }}>
            {bestF1Model || '—'}
          </div>
          <div className="text-[11px] sm:text-xs text-slate-500 mt-1 metric-value">
            {splitData && bestF1Model
              ? `${fmtPct(splitData[bestF1Model].metrics_best_f1.f1)} (@${splitData[bestF1Model].metrics_best_f1.conf_thresh})`
              : '—'}
          </div>
        </div>

        <div className="glass-card p-3.5 sm:p-4">
          <div className="flex items-center justify-between text-[11px] sm:text-xs text-slate-500 dark:text-slate-400 mb-1.5 sm:mb-2">
            <span className="truncate">Ensemble WBF</span>
            <Database className="w-4 h-4 text-emerald-400 shrink-0" />
          </div>
          <div className="text-lg sm:text-2xl font-extrabold metric-value text-emerald-500">
            {ensembleWbf ? fmtPct(ensembleWbf.map50, 1) : `${totalImages.toLocaleString()} ảnh`}
          </div>
          <div className="text-[11px] sm:text-xs text-slate-500 mt-1 truncate metric-value">
            {ensembleWbf
              ? `mAP@50:95 ${fmtPct(ensembleWbf.map50_95, 1)} · 4 mô hình`
              : `${data.runtime.gpu_name || 'CPU'}`}
          </div>
        </div>
      </div>

      {/* Smart Interactive AI Model Advisor */}
      {splitData && (() => {
        const advisorMap = {
          accuracy: {
            label: 'Chính xác tối đa (QA / Lab)',
            winner: ensembleWbf ? 'Ensemble WBF (4 mô hình)' : 'D-FINE-n',
            accent: '#10b981',
            stat1: ensembleWbf ? `${fmtPct(ensembleWbf.map50)} mAP@50` : fmtPct(splitData['D-FINE-n'].map50),
            stat2: ensembleWbf ? `${fmtPct(ensembleWbf.map50_95)} mAP@50:95` : fmtPct(splitData['D-FINE-n'].map50_95),
            stat3: ensembleWbf ? `${fmtPct(ensembleWbf.metrics_best_f1.f1)} Best F1` : fmtPct(splitData['D-FINE-n'].metrics_best_f1.f1),
            reason:
              'Hợp nhất dự đoán từ cả 4 kiến trúc CNN + Transformer giúp loại bỏ báo động giả và đẩy mAP@50 lên cao nhất trên cả tập TEST lẫn VAL.',
            ctaLabel: data.pcb_app_url ? 'Chạy Ensemble ở Web AOI' : 'Mở Phòng Lab',
            ctaHref: data.pcb_app_url || null,
          },
          speed: {
            label: 'Dây chuyền tốc độ cao (>100 FPS)',
            winner: 'YOLOv8n Opt V2',
            accent: MODEL_COLORS.YOLOv8n,
            stat1: `${splitData.YOLOv8n.fps.toFixed(1)} FPS`,
            stat2: `${fmtPct(splitData.YOLOv8n.metrics_best_f1.f1)} Best F1`,
            stat3: `${fmtPct(splitData.YOLOv8n.map50)} mAP@50`,
            reason:
              'Cân bằng vàng cho dây chuyền AOI thời gian thực: độ trễ dưới 10 ms/ảnh, F1 mô hình đơn cao nhất và tổng quát hóa TEST rất ổn định.',
            ctaLabel: 'So sánh tốc độ trực tiếp',
            ctaHref: null,
          },
          edge: {
            label: 'Thiết bị biên / Nhẹ nhất',
            winner: 'YOLO26n Opt V2',
            accent: MODEL_COLORS.YOLO26n,
            stat1: `${splitData.YOLO26n.weights_size_mb} MB`,
            stat2: `${fmtParams(splitData.YOLO26n.n_parameters)} params`,
            stat3: `${fmtPct(splitData.YOLO26n.metrics_best_f1.f1)} Best F1`,
            reason:
              'Kiến trúc End-to-End không cần bước NMS, trọng số chỉ 5.24 MB — tối ưu nhất để đóng gói lên Jetson Nano, Raspberry Pi hoặc CPU công nghiệp.',
            ctaLabel: 'Kiểm thử YOLO26n',
            ctaHref: null,
          },
          hard_defects: {
            label: 'Bắt lỗi khó (Stain & Open)',
            winner: 'D-FINE-n Opt V2',
            accent: MODEL_COLORS['D-FINE-n'],
            stat1: `${fmtPct(splitData['D-FINE-n'].ar100)} AR@100`,
            stat2: `${fmtPct(splitData['D-FINE-n'].map50)} mAP@50`,
            stat3: `${fmtPct(splitData['D-FINE-n'].map50_95)} mAP@50:95`,
            reason:
              'Cơ chế Transformer toàn cục nhìn rộng ngữ cảnh bo mạch, đạt độ phủ Recall (AR@100) cao vượt trội với vết ố lớn (stain) và khe đứt mạch mảnh (open).',
            ctaLabel: 'Xem biểu đồ 8 lỗi',
            ctaHref: null,
          },
        }
        const rec = advisorMap[scenario]
        return (
          <div className="glass-panel p-4 sm:p-5 relative overflow-hidden border-l-4" style={{ borderLeftColor: rec.accent }}>
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
              <div className="space-y-3 flex-1">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-bold bg-gradient-to-r from-cyan-500/15 to-violet-500/15 text-cyan-600 dark:text-cyan-300 border border-cyan-500/25">
                    <Brain className="w-3.5 h-3.5" />
                    Trợ lý AI gợi ý chọn mô hình
                  </span>
                  <span className="text-[11px] text-slate-500">Chọn bài toán triển khai của bạn:</span>
                </div>

                {/* Scenario selector pills */}
                <div className="flex flex-wrap gap-1.5">
                  {(Object.keys(advisorMap) as Array<keyof typeof advisorMap>).map((k) => (
                    <button
                      key={k}
                      onClick={() => setScenario(k)}
                      className={`px-3 py-1.5 rounded-xl text-xs font-semibold transition-all ${
                        scenario === k
                          ? 'bg-slate-900 dark:bg-white text-white dark:text-slate-950 shadow-md'
                          : 'bg-slate-100 dark:bg-slate-800/80 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
                      }`}
                    >
                      {advisorMap[k].label}
                    </button>
                  ))}
                </div>

                <div className="pt-1 space-y-1.5">
                  <div className="flex items-center gap-2 flex-wrap">
                    <ShieldCheck className="w-4 h-4 shrink-0" style={{ color: rec.accent }} />
                    <span className="text-xs text-slate-500">Đề xuất tối ưu:</span>
                    <span className="text-sm sm:text-base font-extrabold" style={{ color: rec.accent }}>
                      {rec.winner}
                    </span>
                  </div>
                  <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 leading-relaxed max-w-3xl">
                    {rec.reason}
                  </p>
                </div>
              </div>

              <div className="flex flex-col sm:flex-row lg:flex-col items-stretch sm:items-center lg:items-end justify-between gap-3 shrink-0">
                <div className="flex flex-wrap gap-1.5">
                  {[rec.stat1, rec.stat2, rec.stat3].map((st) => (
                    <span
                      key={st}
                      className="px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800/90 border border-slate-200 dark:border-slate-700 text-[11px] font-mono font-bold metric-value"
                    >
                      {st}
                    </span>
                  ))}
                </div>
                {rec.ctaHref ? (
                  <a
                    href={rec.ctaHref}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl text-xs font-bold text-white shadow-md transition hover:opacity-90"
                    style={{ backgroundColor: rec.accent }}
                  >
                    {rec.ctaLabel}
                    <ArrowUpRight className="w-3.5 h-3.5" />
                  </a>
                ) : (
                  <button
                    onClick={() => onNavigate(scenario === 'hard_defects' ? 'perclass' : 'lab')}
                    className="inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-xl text-xs font-bold text-white shadow-md transition hover:opacity-90"
                    style={{ backgroundColor: rec.accent }}
                  >
                    {rec.ctaLabel}
                    <ArrowUpRight className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            </div>
          </div>
        )
      })()}

      {/* 4 Model Podium Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {data.models.map((spec) => {
          const mid = spec.id
          const tr = data.training[mid]
          const bm = splitData?.[mid]
          const badges: string[] = []
          if (bestMap5095 === mid) badges.push('Best mAP@50:95')
          if (fastestModel === mid) badges.push('Nhanh nhất')
          if (bestF1Model === mid) badges.push('Best F1')

          return (
            <div
              key={mid}
              className="glass-panel p-5 flex flex-col gap-4 border-t-4 transition hover:-translate-y-0.5"
              style={{ borderTopColor: spec.accent_color }}
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <h3 className="text-lg font-bold" style={{ color: spec.accent_color }}>
                      {spec.name}
                    </h3>
                    {badges.map((b) => (
                      <span
                        key={b}
                        className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 border border-emerald-500/25"
                      >
                        {b}
                      </span>
                    ))}
                  </div>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">{spec.architecture}</p>
                </div>
                <span
                  className={`text-[11px] font-medium px-2 py-0.5 rounded-full border ${
                    spec.weights_exists
                      ? 'bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/20'
                      : 'bg-rose-500/10 text-rose-500 border-rose-500/20'
                  }`}
                >
                  {spec.weights_exists ? 'Sẵn sàng' : 'Thiếu weights'}
                </span>
              </div>

              <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                {spec.description}
              </p>

              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="rounded-lg bg-slate-100 dark:bg-slate-800/60 p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-slate-500">mAP@50</div>
                  <div className="text-base font-bold metric-value mt-0.5">
                    {bm ? fmtPct(bm.map50, 1) : fmtPct(tr?.best_map50, 1)}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-100 dark:bg-slate-800/60 p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-slate-500">mAP@50:95</div>
                  <div className="text-base font-bold metric-value mt-0.5">
                    {bm ? fmtPct(bm.map50_95, 1) : fmtPct(tr?.best_map50_95, 1)}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-100 dark:bg-slate-800/60 p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-slate-500">FPS / Trễ</div>
                  <div className="text-base font-bold metric-value mt-0.5">
                    {bm ? `${bm.fps}` : '—'}
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-between text-[11px] text-slate-500 border-t border-slate-200 dark:border-slate-800 pt-3">
                <span className="flex items-center gap-1">
                  <Cpu className="w-3.5 h-3.5" />
                  {bm ? `${fmtParams(bm.n_parameters)} · ${bm.weights_size_mb} MB` : `${tr?.weights_size_mb ?? '—'} MB`}
                </span>
                <span className="flex items-center gap-1">
                  <Layers className="w-3.5 h-3.5" />
                  {tr?.epochs_completed ?? '—'}/{tr?.target_epochs ?? 100} ep
                  {tr?.status === 'early_stopped' ? ' (ES)' : ''}
                </span>
              </div>
            </div>
          )
        })}
      </div>

      {/* Unified Benchmark Table + Split Switch */}
      <div className="glass-panel p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold flex items-center gap-2">
              <Activity className="w-4 h-4 text-cyan-400" />
              Bảng chỉ số Benchmark hợp nhất (Unified COCO Eval)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              {bench
                ? `Cập nhật: ${fmtTime(bench.generated_at)} · ${bench.gpu_name} · ${bench.protocol}`
                : 'Chưa có file benchmark hợp nhất — nhấn tab Benchmark để chạy hoặc chờ tác vụ nền hoàn tất.'}
            </p>
          </div>
          {bench && (
            <div className="inline-flex p-1 rounded-xl bg-slate-200/80 dark:bg-slate-800/80 text-xs font-semibold">
              {(['test', 'val'] as const).map((s) => (
                <button
                  key={s}
                  disabled={!bench.splits[s]}
                  onClick={() => setSplit(s)}
                  className={`px-3.5 py-1.5 rounded-lg transition ${
                    activeSplitName === s
                      ? 'bg-white dark:bg-slate-900 shadow text-cyan-600 dark:text-cyan-400'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 disabled:opacity-40'
                  }`}
                >
                  Tập {s.toUpperCase()} ({bench.splits[s]?.YOLO26n?.num_images ?? 0} ảnh)
                </button>
              ))}
            </div>
          )}
        </div>

        {splitData ? (
          <>
            {/* Mobile Compact Benchmark Cards (<md) */}
            <div className="md:hidden space-y-2.5">
              {MODEL_ORDER.map((mid) => {
                const m = splitData[mid]
                if (!m) return null
                return (
                  <div
                    key={mid}
                    className="rounded-xl p-3 bg-slate-50 dark:bg-slate-900/70 border border-slate-200 dark:border-slate-800 space-y-2"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-sm flex items-center gap-2">
                        <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: MODEL_COLORS[mid] }} />
                        {mid}
                      </span>
                      <span className="text-[11px] font-mono text-slate-500">
                        {m.fps.toFixed(1)} FPS · {m.weights_size_mb} MB
                      </span>
                    </div>
                    <div className="grid grid-cols-4 gap-1.5 text-center metric-value">
                      <div className="rounded-lg bg-white dark:bg-slate-800/70 p-1.5">
                        <div className="text-[9px] text-slate-500">mAP@50</div>
                        <div className="text-xs font-bold">{fmtPct(m.map50, 1)}</div>
                      </div>
                      <div className="rounded-lg bg-white dark:bg-slate-800/70 p-1.5">
                        <div className="text-[9px] text-slate-500">50:95</div>
                        <div className="text-xs font-bold">{fmtPct(m.map50_95, 1)}</div>
                      </div>
                      <div className="rounded-lg bg-white dark:bg-slate-800/70 p-1.5">
                        <div className="text-[9px] text-slate-500">Best F1</div>
                        <div className="text-xs font-bold">{fmtPct(m.metrics_best_f1.f1, 1)}</div>
                      </div>
                      <div className="rounded-lg bg-white dark:bg-slate-800/70 p-1.5">
                        <div className="text-[9px] text-slate-500">AR@100</div>
                        <div className="text-xs font-bold">{fmtPct(m.ar100, 1)}</div>
                      </div>
                    </div>
                  </div>
                )
              })}
              {ensembleWbf && (
                <div className="rounded-xl p-3 bg-emerald-500/10 border border-emerald-500/35 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-extrabold text-sm text-emerald-500 flex items-center gap-2">
                      <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
                      Ensemble WBF (4 models)
                    </span>
                    <span className="text-[11px] font-mono text-emerald-600 dark:text-emerald-300">
                      {fmtMs(ensembleWbf.latency_ms_mean)}
                    </span>
                  </div>
                  <div className="grid grid-cols-4 gap-1.5 text-center metric-value">
                    <div className="rounded-lg bg-white/80 dark:bg-slate-900/70 p-1.5">
                      <div className="text-[9px] text-slate-500">mAP@50</div>
                      <div className="text-xs font-extrabold text-emerald-500">{fmtPct(ensembleWbf.map50, 1)}</div>
                    </div>
                    <div className="rounded-lg bg-white/80 dark:bg-slate-900/70 p-1.5">
                      <div className="text-[9px] text-slate-500">50:95</div>
                      <div className="text-xs font-extrabold text-emerald-500">{fmtPct(ensembleWbf.map50_95, 1)}</div>
                    </div>
                    <div className="rounded-lg bg-white/80 dark:bg-slate-900/70 p-1.5">
                      <div className="text-[9px] text-slate-500">Best F1</div>
                      <div className="text-xs font-extrabold text-emerald-500">{fmtPct(ensembleWbf.metrics_best_f1.f1, 1)}</div>
                    </div>
                    <div className="rounded-lg bg-white/80 dark:bg-slate-900/70 p-1.5">
                      <div className="text-[9px] text-slate-500">AR@100</div>
                      <div className="text-xs font-bold">{fmtPct(ensembleWbf.ar100, 1)}</div>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Desktop Full Unified COCO Table (md+) */}
            <div className="hidden md:block overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-200 dark:border-slate-800 text-xs uppercase tracking-wider text-slate-500">
                  <th className="py-2.5 px-3 text-left">Mô hình</th>
                  <th className="py-2.5 px-3 text-right">mAP@50</th>
                  <th className="py-2.5 px-3 text-right">mAP@50:95</th>
                  <th className="py-2.5 px-3 text-right">mAP@75</th>
                  <th className="py-2.5 px-3 text-right">AR@100</th>
                  <th className="py-2.5 px-3 text-right">P / R (0.25)</th>
                  <th className="py-2.5 px-3 text-right">F1@0.25</th>
                  <th className="py-2.5 px-3 text-right">Best F1</th>
                  <th className="py-2.5 px-3 text-right">Latency TB</th>
                  <th className="py-2.5 px-3 text-right">FPS</th>
                  <th className="py-2.5 px-3 text-right">Params / MB</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70 metric-value">
                {MODEL_ORDER.map((mid) => {
                  const m = splitData[mid]
                  if (!m) return null
                  return (
                    <tr key={mid} className="hover:bg-slate-50 dark:hover:bg-slate-800/40 transition">
                      <td className="py-3 px-3 font-bold flex items-center gap-2">
                        <span
                          className="w-2.5 h-2.5 rounded-full"
                          style={{ backgroundColor: MODEL_COLORS[mid] }}
                        />
                        {mid}
                      </td>
                      <td className={`py-3 px-3 text-right ${m.map50 === Math.max(...MODEL_ORDER.map((x) => splitData[x].map50)) ? 'font-bold text-emerald-500' : ''}`}>
                        {fmtPct(m.map50)}
                      </td>
                      <td className={`py-3 px-3 text-right ${m.map50_95 === Math.max(...MODEL_ORDER.map((x) => splitData[x].map50_95)) ? 'font-bold text-emerald-500' : ''}`}>
                        {fmtPct(m.map50_95)}
                      </td>
                      <td className="py-3 px-3 text-right">{fmtPct(m.map75)}</td>
                      <td className="py-3 px-3 text-right">{fmtPct(m.ar100)}</td>
                      <td className="py-3 px-3 text-right text-xs text-slate-500 dark:text-slate-400">
                        {fmtPct(m.metrics_conf_025.precision, 1)} / {fmtPct(m.metrics_conf_025.recall, 1)}
                      </td>
                      <td className="py-3 px-3 text-right">{fmtPct(m.metrics_conf_025.f1)}</td>
                      <td className={`py-3 px-3 text-right ${m.metrics_best_f1.f1 === Math.max(...MODEL_ORDER.map((x) => splitData[x].metrics_best_f1.f1)) ? 'font-bold text-emerald-500' : ''}`}>
                        {fmtPct(m.metrics_best_f1.f1)}
                      </td>
                      <td className={`py-3 px-3 text-right ${fastestModel === mid ? 'font-bold text-cyan-400' : ''}`}>
                        {fmtMs(m.latency_ms_mean)}
                      </td>
                      <td className="py-3 px-3 text-right">{m.fps.toFixed(1)}</td>
                      <td className="py-3 px-3 text-right text-xs text-slate-500">
                        {fmtParams(m.n_parameters)} / {m.weights_size_mb} MB
                      </td>
                    </tr>
                  )
                })}
                {ensembleWbf && (
                  <tr className="bg-emerald-500/10 hover:bg-emerald-500/15 border-t-2 border-emerald-500/40 transition">
                    <td className="py-3 px-3 font-extrabold flex items-center gap-2 text-emerald-600 dark:text-emerald-400">
                      <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
                      Ensemble WBF
                      <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-600 dark:text-emerald-300">
                        4 models
                      </span>
                    </td>
                    <td className="py-3 px-3 text-right font-extrabold text-emerald-600 dark:text-emerald-400">
                      {fmtPct(ensembleWbf.map50)}
                    </td>
                    <td className="py-3 px-3 text-right font-extrabold text-emerald-600 dark:text-emerald-400">
                      {fmtPct(ensembleWbf.map50_95)}
                    </td>
                    <td className="py-3 px-3 text-right font-bold text-emerald-600 dark:text-emerald-400">
                      {fmtPct(ensembleWbf.map75)}
                    </td>
                    <td className="py-3 px-3 text-right font-semibold">{fmtPct(ensembleWbf.ar100)}</td>
                    <td className="py-3 px-3 text-right text-xs text-slate-600 dark:text-slate-300">
                      {fmtPct(ensembleWbf.metrics_conf_025.precision, 1)} / {fmtPct(ensembleWbf.metrics_conf_025.recall, 1)}
                    </td>
                    <td className="py-3 px-3 text-right font-semibold">{fmtPct(ensembleWbf.metrics_conf_025.f1)}</td>
                    <td className="py-3 px-3 text-right font-extrabold text-emerald-600 dark:text-emerald-400">
                      {fmtPct(ensembleWbf.metrics_best_f1.f1)}
                    </td>
                    <td className="py-3 px-3 text-right">{fmtMs(ensembleWbf.latency_ms_mean)}</td>
                    <td className="py-3 px-3 text-right">{ensembleWbf.fps.toFixed(1)}</td>
                    <td className="py-3 px-3 text-right text-xs text-slate-500">
                      {fmtParams(ensembleWbf.n_parameters)} / {ensembleWbf.weights_size_mb} MB
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          </>
        ) : (
          <div className="rounded-xl border border-dashed border-slate-300 dark:border-slate-700 p-8 text-center text-sm text-slate-500">
            Chưa có kết quả benchmark hợp nhất. Chuyển sang mục <strong>Benchmark & Hệ thống</strong> để chạy đánh giá hoặc chờ hoàn tất.
          </div>
        )}
      </div>

      {/* Charts Row: Radar + Bar */}
      {splitData && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="glass-panel p-5">
            <h3 className="text-sm font-bold mb-1">Biểu đồ Radar đa chiều ({activeSplitName.toUpperCase()})</h3>
            <p className="text-xs text-slate-500 mb-3">Tốc độ được chuẩn hóa theo mô hình FPS cao nhất = 100.</p>
            <div className="h-[320px]">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart data={radarData}>
                  <PolarGrid stroke="#334155" strokeOpacity={0.45} />
                  <PolarAngleAxis dataKey="metric" tick={{ fill: '#94a3b8', fontSize: 12 }} />
                  <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: '#64748b', fontSize: 10 }} />
                  <Radar name="YOLO26n" dataKey="YOLO26n" stroke={MODEL_COLORS.YOLO26n} fill={MODEL_COLORS.YOLO26n} fillOpacity={0.14} strokeWidth={2} />
                  <Radar name="YOLOv8n" dataKey="YOLOv8n" stroke={MODEL_COLORS.YOLOv8n} fill={MODEL_COLORS.YOLOv8n} fillOpacity={0.14} strokeWidth={2} />
                  <Radar name="YOLOv8s" dataKey="YOLOv8s" stroke={MODEL_COLORS.YOLOv8s} fill={MODEL_COLORS.YOLOv8s} fillOpacity={0.14} strokeWidth={2} />
                  <Radar name="D-FINE-n" dataKey="D-FINE-n" stroke={MODEL_COLORS['D-FINE-n']} fill={MODEL_COLORS['D-FINE-n']} fillOpacity={0.14} strokeWidth={2} />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
                  />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="glass-panel p-5">
            <h3 className="text-sm font-bold mb-1">So sánh các chỉ số độ chính xác chính (%)</h3>
            <p className="text-xs text-slate-500 mb-3">Cùng giao thức đánh giá COCO trên {splitData.YOLO26n.num_images} ảnh {activeSplitName}.</p>
            <div className="h-[320px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={coreBarData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" strokeOpacity={0.3} />
                  <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 12 }} />
                  <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    formatter={(v: number) => `${v.toFixed(2)}%`}
                    contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Bar dataKey="YOLO26n" fill={MODEL_COLORS.YOLO26n} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="YOLOv8n" fill={MODEL_COLORS.YOLOv8n} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="YOLOv8s" fill={MODEL_COLORS.YOLOv8s} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="D-FINE-n" fill={MODEL_COLORS['D-FINE-n']} radius={[4, 4, 0, 0]} />
                  {ensembleWbf && (
                    <Bar dataKey="Ensemble-WBF" name="Ensemble WBF" fill="#10b981" radius={[5, 5, 0, 0]} />
                  )}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* Dataset Classes Summary */}
      <div className="glass-panel p-5">
        <h3 className="text-sm font-bold mb-3">Phân chia dữ liệu & 8 lớp lỗi PCB-IND v4</h3>
        <div className="flex flex-wrap gap-2 mb-4 text-xs">
          <span className="px-3 py-1 rounded-full bg-slate-100 dark:bg-slate-800 font-medium">
            Train: <strong>{data.dataset.splits.train.toLocaleString()}</strong> ảnh
          </span>
          <span className="px-3 py-1 rounded-full bg-slate-100 dark:bg-slate-800 font-medium">
            Val: <strong>{data.dataset.splits.val.toLocaleString()}</strong> ảnh
          </span>
          <span className="px-3 py-1 rounded-full bg-slate-100 dark:bg-slate-800 font-medium">
            Test: <strong>{data.dataset.splits.test.toLocaleString()}</strong> ảnh
          </span>
          <span className="px-3 py-1 rounded-full bg-slate-100 dark:bg-slate-800 font-medium">
            Độ phân giải: <strong>{data.dataset.resolution}</strong>
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
          {data.dataset.classes.map((cls) => (
            <div
              key={cls.id}
              className="flex items-center gap-2.5 px-3 py-2 rounded-xl bg-slate-100/80 dark:bg-slate-800/50 border border-slate-200 dark:border-slate-700/60"
            >
              <span className="w-3 h-3 rounded-full shrink-0" style={{ backgroundColor: cls.color }} />
              <div className="min-w-0">
                <div className="text-xs font-semibold font-mono truncate">{cls.name}</div>
                <div className="text-[11px] text-slate-500 truncate">{cls.label_vi}</div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
