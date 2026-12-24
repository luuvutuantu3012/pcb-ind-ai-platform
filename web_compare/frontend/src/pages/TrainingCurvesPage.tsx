import React, { useMemo, useState } from 'react'
import { Image as ImageIcon, TrendingUp } from 'lucide-react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { MODEL_COLORS, MODEL_ORDER, type OverviewData } from '../types'

interface TrainingCurvesPageProps {
  data: OverviewData
}

export const TrainingCurvesPage: React.FC<TrainingCurvesPageProps> = ({ data }) => {
  const [metricView, setMetricView] = useState<'map' | 'pr' | 'loss' | 'lr'>('map')
  const [selectedArtifactKey, setSelectedArtifactKey] = useState<string>('confusion_matrix_normalized.svg')

  // Merge history by epoch 1..100
  const merged = useMemo(() => {
    const map = new Map<number, Record<string, any>>()
    for (let ep = 1; ep <= 100; ep++) {
      map.set(ep, { epoch: ep })
    }
    for (const mid of MODEL_ORDER) {
      for (const row of data.training[mid]?.history || []) {
        const entry = map.get(row.epoch) || { epoch: row.epoch }
        if (row.map50 !== null && row.map50 !== undefined) entry[`${mid}_map50`] = +(row.map50 * 100).toFixed(2)
        if (row.map50_95 !== null && row.map50_95 !== undefined) entry[`${mid}_map50_95`] = +(row.map50_95 * 100).toFixed(2)
        if (row.precision !== null && row.precision !== undefined) entry[`${mid}_precision`] = +(row.precision * 100).toFixed(2)
        if (row.recall !== null && row.recall !== undefined) entry[`${mid}_recall`] = +(row.recall * 100).toFixed(2)
        if (row.f1 !== null && row.f1 !== undefined) entry[`${mid}_f1`] = +(row.f1 * 100).toFixed(2)
        if (row.train_loss !== null && row.train_loss !== undefined) entry[`${mid}_loss`] = +row.train_loss.toFixed(4)
        if (row.lr !== null && row.lr !== undefined) entry[`${mid}_lr`] = row.lr
        map.set(row.epoch, entry)
      }
    }
    return Array.from(map.values()).sort((a, b) => a.epoch - b.epoch)
  }, [data.training])

  const plotOptions = [
    { key: 'confusion_matrix_normalized.svg', label: 'Confusion Matrix (Normalized)' },
    { key: 'BoxPR_curve.svg', label: 'PR Curve' },
    { key: 'BoxF1_curve.svg', label: 'F1 Curve' },
    { key: 'results.svg', label: 'Ultralytics Summary' },
  ]

  return (
    <div className="space-y-5">
      <div className="glass-panel p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold flex items-center gap-2">
              <TrendingUp className="w-5 h-5 text-cyan-400" />
              Đường cong huấn luyện 4 mô hình (Epoch 1 → 100)
            </h2>
            <p className="text-xs text-slate-500">
              Dữ liệu đọc trực tiếp từ <code className="font-mono">results.csv</code> (YOLO26n, YOLOv8n, YOLOv8s) và{' '}
              <code className="font-mono">log.txt</code> (D-FINE-n).
            </p>
          </div>
          <div className="inline-flex p-1 rounded-xl bg-slate-200 dark:bg-slate-800 text-xs font-semibold">
            {[
              { id: 'map', label: 'mAP@50 & mAP@50:95' },
              { id: 'pr', label: 'Precision / Recall / F1' },
              { id: 'loss', label: 'Training Loss' },
              { id: 'lr', label: 'Learning Rate' },
            ].map((t) => (
              <button
                key={t.id}
                onClick={() => setMetricView(t.id as any)}
                className={`px-3 py-1.5 rounded-lg transition ${
                  metricView === t.id
                    ? 'bg-white dark:bg-slate-900 text-cyan-500 shadow'
                    : 'text-slate-500'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        {/* mAP view */}
        {metricView === 'map' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="glass-card p-4">
              <h3 className="text-sm font-bold mb-2">Tiến trình mAP@50 (%)</h3>
              <div className="h-[340px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={merged}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" strokeOpacity={0.3} />
                    <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <Tooltip
                      formatter={(v: any) => `${Number(v).toFixed(2)}%`}
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    {MODEL_ORDER.map((m) => (
                      <Line
                        key={m}
                        type="monotone"
                        dataKey={`${m}_map50`}
                        name={m}
                        stroke={MODEL_COLORS[m]}
                        dot={false}
                        strokeWidth={2.2}
                        connectNulls
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-card p-4">
              <h3 className="text-sm font-bold mb-2">Tiến trình mAP@50:95 (%)</h3>
              <div className="h-[340px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={merged}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" strokeOpacity={0.3} />
                    <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <YAxis domain={[0, 75]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <Tooltip
                      formatter={(v: any) => `${Number(v).toFixed(2)}%`}
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    {MODEL_ORDER.map((m) => (
                      <Line
                        key={m}
                        type="monotone"
                        dataKey={`${m}_map50_95`}
                        name={m}
                        stroke={MODEL_COLORS[m]}
                        dot={false}
                        strokeWidth={2.2}
                        connectNulls
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}

        {/* Precision / Recall / F1 view */}
        {metricView === 'pr' && (
          <div className="space-y-3">
            <div className="glass-card p-4">
              <h3 className="text-sm font-bold mb-1">F1-score theo Epoch (%) — YOLO26n · YOLOv8n · YOLOv8s</h3>
              <p className="text-xs text-slate-500 mb-2">
                Log huấn luyện gốc của D-FINE-n chỉ ghi COCO AP/AR; xem F1 hợp nhất của cả 4 mô hình ở trang Tổng quan.
              </p>
              <div className="h-[320px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={merged}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" strokeOpacity={0.3} />
                    <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <YAxis domain={[20, 95]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <Tooltip
                      formatter={(v: any) => `${Number(v).toFixed(2)}%`}
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Line type="monotone" dataKey="YOLO26n_f1" name="YOLO26n F1" stroke={MODEL_COLORS.YOLO26n} dot={false} strokeWidth={2.2} connectNulls />
                    <Line type="monotone" dataKey="YOLOv8n_f1" name="YOLOv8n F1" stroke={MODEL_COLORS.YOLOv8n} dot={false} strokeWidth={2.2} connectNulls />
                    <Line type="monotone" dataKey="YOLOv8s_f1" name="YOLOv8s F1" stroke={MODEL_COLORS.YOLOv8s} dot={false} strokeWidth={2.2} connectNulls />
                    <Line type="monotone" dataKey="YOLO26n_precision" name="YOLO26n P" stroke="#38bdf8" strokeDasharray="4 3" dot={false} strokeWidth={1.3} connectNulls />
                    <Line type="monotone" dataKey="YOLOv8n_precision" name="YOLOv8n P" stroke="#c084fc" strokeDasharray="4 3" dot={false} strokeWidth={1.3} connectNulls />
                    <Line type="monotone" dataKey="YOLOv8s_precision" name="YOLOv8s P" stroke="#f472b6" strokeDasharray="4 3" dot={false} strokeWidth={1.3} connectNulls />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}

        {/* Loss view */}
        {metricView === 'loss' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="glass-card p-4">
              <h3 className="text-sm font-bold mb-1">Tổng Training Loss — YOLO26n · YOLOv8n · YOLOv8s</h3>
              <p className="text-xs text-slate-500 mb-2">Giảm đột ngột khi tắt Mosaic Augmentation ở các epoch cuối (`close_mosaic: 15`).</p>
              <div className="h-[320px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={merged}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" strokeOpacity={0.3} />
                    <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Line type="monotone" dataKey="YOLO26n_loss" name="YOLO26n Loss" stroke={MODEL_COLORS.YOLO26n} dot={false} strokeWidth={2.2} connectNulls />
                    <Line type="monotone" dataKey="YOLOv8n_loss" name="YOLOv8n Loss" stroke={MODEL_COLORS.YOLOv8n} dot={false} strokeWidth={2.2} connectNulls />
                    <Line type="monotone" dataKey="YOLOv8s_loss" name="YOLOv8s Loss" stroke={MODEL_COLORS.YOLOv8s} dot={false} strokeWidth={2.2} connectNulls />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-card p-4">
              <h3 className="text-sm font-bold mb-1">Training Loss — D-FINE-n (Multi-auxiliary DETR Loss)</h3>
              <p className="text-xs text-slate-500 mb-2">Thang đo riêng do tổng hợp VFL + BBox + GIoU + FGL + DDF của nhiều tầng decoder.</p>
              <div className="h-[320px]">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={merged}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#334155" strokeOpacity={0.3} />
                    <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 12 }} />
                    <Line type="monotone" dataKey="D-FINE-n_loss" name="D-FINE-n Loss" stroke={MODEL_COLORS['D-FINE-n']} dot={false} strokeWidth={2.2} connectNulls />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}

        {/* LR view */}
        {metricView === 'lr' && (
          <div className="glass-card p-4">
            <h3 className="text-sm font-bold mb-2">Lịch trình Learning Rate</h3>
            <div className="h-[340px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={merged}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" strokeOpacity={0.3} />
                  <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0f172a', border: '1px solid #334155', borderRadius: 10, fontSize: 12 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  {MODEL_ORDER.map((m) => (
                    <Line key={m} type="monotone" dataKey={`${m}_lr`} name={m} stroke={MODEL_COLORS[m]} dot={false} strokeWidth={2.2} connectNulls />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>

      {/* Original SVG Plots Gallery (side-by-side YOLO26n vs YOLOv8n) */}
      <div className="glass-panel p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <h3 className="text-sm font-bold flex items-center gap-2">
            <ImageIcon className="w-4 h-4 text-violet-400" />
            Biểu đồ gốc từ quá trình huấn luyện (Ultralytics SVG)
          </h3>
          <div className="flex flex-wrap gap-1.5">
            {plotOptions.map((opt) => (
              <button
                key={opt.key}
                onClick={() => setSelectedArtifactKey(opt.key)}
                className={`px-3 py-1 rounded-lg text-xs font-medium transition ${
                  selectedArtifactKey === opt.key
                    ? 'bg-cyan-500 text-white'
                    : 'bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {(['YOLO26n', 'YOLOv8n', 'YOLOv8s'] as const).map((mid) => {
            const art = (data.artifacts[mid] || []).find(
              (a) => a.key === `val_${selectedArtifactKey}`
            )
            return (
              <div key={mid} className="glass-card p-3 space-y-2">
                <div className="text-xs font-bold flex items-center gap-2" style={{ color: MODEL_COLORS[mid] }}>
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: MODEL_COLORS[mid] }} />
                  {mid} — [VAL] {selectedArtifactKey}
                </div>
                {art ? (
                  <div className="bg-white rounded-xl p-2 overflow-hidden">
                    <img src={art.url} alt={`${mid} ${selectedArtifactKey}`} className="w-full h-auto" />
                  </div>
                ) : (
                  <div className="text-xs text-slate-500 py-8 text-center">Không có biểu đồ</div>
                )}
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
