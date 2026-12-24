import React, { useState } from 'react'
import { BarChart3, Layers, Trophy } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fmtPct } from '../lib/api'
import { MODEL_COLORS, MODEL_ORDER, type ModelId, type OverviewData } from '../types'

interface PerClassPageProps {
  data: OverviewData
}

export const PerClassPage: React.FC<PerClassPageProps> = ({ data }) => {
  const [split, setSplit] = useState<'test' | 'val'>('test')
  const [metric, setMetric] = useState<'ap50' | 'ap50_95' | 'ap75'>('ap50')

  const bench = data.benchmark
  const splitData = bench?.splits?.[split] || bench?.splits?.test || bench?.splits?.val
  const activeSplit = bench?.splits?.[split] ? split : bench?.splits?.test ? 'test' : 'val'
  const ensembleWbf = bench?.ensemble_wbf?.[activeSplit] || null

  if (!splitData) {
    return (
      <div className="glass-panel p-8 text-center text-sm text-slate-500">
        Chưa có dữ liệu benchmark theo từng lớp lỗi. Hãy chạy benchmark hợp nhất trước.
      </div>
    )
  }

  const classes = splitData.YOLO26n?.per_class || []

  const chartData = classes.map((c, idx) => ({
    name: c.class_name,
    label_vi: c.label_vi,
    gt_count: c.gt_count,
    YOLO26n: +((splitData.YOLO26n.per_class[idx]?.[metric] || 0) * 100).toFixed(2),
    YOLOv8n: +((splitData.YOLOv8n.per_class[idx]?.[metric] || 0) * 100).toFixed(2),
    YOLOv8s: +((splitData.YOLOv8s.per_class[idx]?.[metric] || 0) * 100).toFixed(2),
    'D-FINE-n': +((splitData['D-FINE-n'].per_class[idx]?.[metric] || 0) * 100).toFixed(2),
    ...(ensembleWbf
      ? { 'Ensemble-WBF': +((ensembleWbf.per_class[idx]?.[metric] || 0) * 100).toFixed(2) }
      : {}),
  }))

  const scaleData = [
    {
      scale: 'Small (<32²)',
      YOLO26n: +(splitData.YOLO26n.map_small * 100).toFixed(2),
      YOLOv8n: +(splitData.YOLOv8n.map_small * 100).toFixed(2),
      YOLOv8s: +(splitData.YOLOv8s.map_small * 100).toFixed(2),
      'D-FINE-n': +(splitData['D-FINE-n'].map_small * 100).toFixed(2),
    },
    {
      scale: 'Medium (32²–96²)',
      YOLO26n: +(splitData.YOLO26n.map_medium * 100).toFixed(2),
      YOLOv8n: +(splitData.YOLOv8n.map_medium * 100).toFixed(2),
      YOLOv8s: +(splitData.YOLOv8s.map_medium * 100).toFixed(2),
      'D-FINE-n': +(splitData['D-FINE-n'].map_medium * 100).toFixed(2),
    },
    {
      scale: 'Large (>96²)',
      YOLO26n: +(splitData.YOLO26n.map_large * 100).toFixed(2),
      YOLOv8n: +(splitData.YOLOv8n.map_large * 100).toFixed(2),
      YOLOv8s: +(splitData.YOLOv8s.map_large * 100).toFixed(2),
      'D-FINE-n': +(splitData['D-FINE-n'].map_large * 100).toFixed(2),
    },
  ]

  const metricLabel =
    metric === 'ap50' ? 'AP@50' : metric === 'ap50_95' ? 'AP@50:95' : 'AP@75'

  return (
    <div className="space-y-5">
      <div className="glass-panel p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold flex items-center gap-2">
              <BarChart3 className="w-5 h-5 text-cyan-400" />
              Phân tích chi tiết theo từng loại lỗi PCB (8 lớp)
            </h2>
            <p className="text-xs text-slate-500">
              So sánh điểm mạnh/yếu của từng mô hình trên từng khuyết tật bo mạch trên tập{' '}
              <strong>{activeSplit.toUpperCase()}</strong>.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <div className="inline-flex p-1 rounded-xl bg-slate-200 dark:bg-slate-800 text-xs font-semibold">
              {(['test', 'val'] as const).map((s) => (
                <button
                  key={s}
                  disabled={!bench?.splits?.[s]}
                  onClick={() => setSplit(s)}
                  className={`px-3 py-1 rounded-lg transition ${
                    activeSplit === s ? 'bg-white dark:bg-slate-900 text-cyan-500 shadow' : 'text-slate-500'
                  }`}
                >
                  {s.toUpperCase()}
                </button>
              ))}
            </div>
            <div className="inline-flex p-1 rounded-xl bg-slate-200 dark:bg-slate-800 text-xs font-semibold">
              {(['ap50', 'ap50_95', 'ap75'] as const).map((m) => (
                <button
                  key={m}
                  onClick={() => setMetric(m)}
                  className={`px-3 py-1 rounded-lg transition ${
                    metric === m ? 'bg-white dark:bg-slate-900 text-violet-500 shadow' : 'text-slate-500'
                  }`}
                >
                  {m === 'ap50' ? 'AP@50' : m === 'ap50_95' ? 'AP@50:95' : 'AP@75'}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="h-[370px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 16, left: -10, bottom: 25 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" strokeOpacity={0.3} />
              <XAxis
                dataKey="name"
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                angle={-15}
                textAnchor="end"
              />
              <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip
                formatter={(v: number) => `${v.toFixed(2)}%`}
                contentStyle={{
                  backgroundColor: '#0f172a',
                  border: '1px solid #334155',
                  borderRadius: 10,
                  fontSize: 12,
                }}
              />
              <Legend wrapperStyle={{ fontSize: 12, paddingTop: 10 }} />
              {MODEL_ORDER.map((mid) => (
                <Bar key={mid} dataKey={mid} fill={MODEL_COLORS[mid]} radius={[4, 4, 0, 0]} />
              ))}
              {ensembleWbf && (
                <Bar dataKey="Ensemble-WBF" name="Ensemble WBF" fill="#10b981" radius={[4, 4, 0, 0]} />
              )}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Per-class table */}
      <div className="glass-panel p-5 space-y-3">
        <h3 className="text-sm font-bold flex items-center gap-2">
          <Trophy className="w-4 h-4 text-amber-400" />
          Bảng so sánh {metricLabel} theo từng lớp & mô hình dẫn đầu
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 text-xs uppercase tracking-wider text-slate-500">
                <th className="py-2.5 px-3 text-left">Lớp lỗi</th>
                <th className="py-2.5 px-3 text-left">Tên tiếng Việt</th>
                <th className="py-2.5 px-3 text-right">Số box GT</th>
                {MODEL_ORDER.map((m) => (
                  <th key={m} className="py-2.5 px-3 text-right" style={{ color: MODEL_COLORS[m] }}>
                    {m}
                  </th>
                ))}
                {ensembleWbf && (
                  <th className="py-2.5 px-3 text-right text-emerald-500">Ensemble WBF</th>
                )}
                <th className="py-2.5 px-3 text-center">Dẫn đầu (đơn)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70 metric-value">
              {classes.map((cls, idx) => {
                const vals = MODEL_ORDER.map((m) => ({
                  m,
                  v: splitData[m].per_class[idx]?.[metric] || 0,
                }))
                const winner = vals.reduce((a, b) => (b.v > a.v ? b : a)).m as ModelId
                const meta = data.dataset.classes.find((c) => c.name === cls.class_name)
                return (
                  <tr key={cls.class_name} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="py-2.5 px-3 font-mono text-xs font-semibold flex items-center gap-2">
                      <span
                        className="w-2.5 h-2.5 rounded-full"
                        style={{ backgroundColor: meta?.color || '#94a3b8' }}
                      />
                      {cls.class_name}
                    </td>
                    <td className="py-2.5 px-3 text-xs text-slate-500">{cls.label_vi}</td>
                    <td className="py-2.5 px-3 text-right text-xs text-slate-500">{cls.gt_count}</td>
                    {MODEL_ORDER.map((m) => {
                      const val = splitData[m].per_class[idx]?.[metric] || 0
                      return (
                        <td
                          key={m}
                          className={`py-2.5 px-3 text-right ${
                            winner === m ? 'font-bold text-emerald-500' : ''
                          }`}
                        >
                          {fmtPct(val)}
                        </td>
                      )
                    })}
                    {ensembleWbf && (
                      <td className="py-2.5 px-3 text-right font-bold text-emerald-500">
                        {fmtPct(ensembleWbf.per_class[idx]?.[metric] || 0)}
                      </td>
                    )}
                    <td className="py-2.5 px-3 text-center">
                      <span
                        className="text-[11px] font-bold px-2.5 py-0.5 rounded-full"
                        style={{
                          color: MODEL_COLORS[winner],
                          backgroundColor: `${MODEL_COLORS[winner]}22`,
                        }}
                      >
                        {winner}
                      </span>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Object Scale Breakdown */}
      <div className="glass-panel p-5 space-y-3">
        <h3 className="text-sm font-bold flex items-center gap-2">
          <Layers className="w-4 h-4 text-violet-400" />
          Hiệu năng theo kích thước khuyết tật (COCO mAP@50:95 — Small / Medium / Large)
        </h3>
        <div className="h-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={scaleData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#334155" strokeOpacity={0.3} />
              <XAxis dataKey="scale" tick={{ fill: '#94a3b8', fontSize: 12 }} />
              <YAxis domain={[0, 75]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip
                formatter={(v: number) => `${v.toFixed(2)}%`}
                contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
              />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {MODEL_ORDER.map((m) => (
                <Bar key={m} dataKey={m} fill={MODEL_COLORS[m]} radius={[5, 5, 0, 0]} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}
