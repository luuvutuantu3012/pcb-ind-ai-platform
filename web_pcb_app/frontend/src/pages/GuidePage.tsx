import React, { useEffect, useState } from 'react'
import { AlertCircle, BookOpen, CheckCircle2, Loader2, ShieldAlert } from 'lucide-react'
import { api, severityBadge } from '../lib/api'
import type { DefectInfo } from '../types'

export const GuidePage: React.FC = () => {
  const [items, setItems] = useState<DefectInfo[]>([])
  const [loading, setLoading] = useState(true)
  const [activeId, setActiveId] = useState<number>(0)

  useEffect(() => {
    api
      .getGuide()
      .then((res) => setItems(res.items))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="py-20 flex justify-center">
        <Loader2 className="w-7 h-7 animate-spin text-teal-600" />
      </div>
    )
  }

  const active = items.find((x) => x.id === activeId) || items[0]
  if (!active) return null
  const badge = severityBadge(active.severity)

  return (
    <div className="space-y-5">
      <div className="aoi-card p-5 space-y-4">
        <div>
          <h2 className="text-lg font-extrabold flex items-center gap-2">
            <BookOpen className="w-5 h-5 text-teal-600" />
            Cẩm nang phân biệt 8 loại lỗi bo mạch PCB
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Tài liệu tra cứu trực quan kèm ảnh thực tế từ bộ dữ liệu PCB-IND v4, giúp kỹ thuật viên phân biệt rõ các lỗi dễ nhầm lẫn.
          </p>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {items.map((d) => {
            const sel = d.id === active.id
            return (
              <button
                key={d.id}
                onClick={() => setActiveId(d.id)}
                className={`p-3 rounded-xl border text-left transition ${
                  sel
                    ? 'border-teal-600 bg-teal-50 dark:bg-teal-950/40 shadow-sm'
                    : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-700'
                }`}
              >
                <div className="flex items-center gap-2">
                  <span className="w-3 h-3 rounded-full shrink-0" style={{ backgroundColor: d.color }} />
                  <span className="text-xs font-mono font-bold truncate">{d.name}</span>
                </div>
                <div className="text-[11px] text-slate-500 mt-1 truncate">{d.label_vi}</div>
              </button>
            )
          })}
        </div>
      </div>

      {/* Selected defect detail */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 aoi-card p-6 space-y-5 border-t-4" style={{ borderTopColor: active.color }}>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <span className="font-mono text-xs font-semibold text-slate-500">CLASS #{active.id} · {active.name}</span>
              <h3 className="text-2xl font-extrabold mt-0.5" style={{ color: active.color }}>
                {active.label_vi}
              </h3>
            </div>
            <span className={`px-3 py-1 rounded-full text-xs font-bold border ${badge.cls}`}>
              {active.severity_vi}
            </span>
          </div>

          <p className="text-sm text-slate-700 dark:text-slate-300 leading-relaxed">{active.description}</p>

          <div className="aoi-sub p-4 space-y-1.5 border-l-4 border-l-teal-500">
            <div className="text-xs font-bold text-teal-700 dark:text-teal-300 flex items-center gap-1.5">
              <AlertCircle className="w-4 h-4" /> Cách phân biệt với lỗi dễ nhầm lẫn
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
              {active.distinguish_from}
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <div className="text-xs font-bold uppercase tracking-wider text-slate-500">Dấu hiệu nhận dạng</div>
              <ul className="space-y-1.5 text-xs text-slate-600 dark:text-slate-300">
                {active.visual_signs.map((s, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <CheckCircle2 className="w-3.5 h-3.5 text-teal-600 shrink-0 mt-0.5" />
                    <span>{s}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="space-y-2">
              <div className="text-xs font-bold uppercase tracking-wider text-slate-500">Nguyên nhân thường gặp</div>
              <ul className="space-y-1.5 text-xs text-slate-600 dark:text-slate-300">
                {active.root_causes.map((r, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <ShieldAlert className="w-3.5 h-3.5 text-amber-500 shrink-0 mt-0.5" />
                    <span>{r}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>

          <div className="rounded-xl bg-slate-900 dark:bg-slate-800 text-white p-4 text-xs">
            <div className="font-bold text-teal-300 mb-1">Quy trình xử lý / Đề xuất QA</div>
            <p className="leading-relaxed opacity-90">{active.action}</p>
          </div>
        </div>

        {/* Real dataset sample gallery */}
        <div className="lg:col-span-5 aoi-card p-5 space-y-3">
          <h4 className="text-sm font-bold">Ảnh thực tế trong bộ dữ liệu ({active.name})</h4>
          <p className="text-xs text-slate-500">Vị trí nhãn gốc Ground Truth được khoanh màu tương ứng.</p>
          <div className="grid grid-cols-2 gap-3">
            {(active.examples || []).map((ex) => (
              <div key={`${ex.split}-${ex.name}`} className="space-y-1">
                <div className="aspect-square rounded-xl overflow-hidden bg-slate-950 border border-slate-200 dark:border-slate-800">
                  <svg viewBox={`0 0 ${ex.width} ${ex.height}`} className="w-full h-full block">
                    <image href={ex.url} x="0" y="0" width={ex.width} height={ex.height} />
                    {ex.boxes.map((b, i) => (
                      <rect
                        key={i}
                        x={b.bbox[0]}
                        y={b.bbox[1]}
                        width={Math.max(1, b.bbox[2] - b.bbox[0])}
                        height={Math.max(1, b.bbox[3] - b.bbox[1])}
                        fill={`${active.color}22`}
                        stroke={active.color}
                        strokeWidth={2.5}
                      />
                    ))}
                  </svg>
                </div>
                <div className="text-[10px] font-mono text-slate-500 text-center">
                  [{ex.split.toUpperCase()}] {ex.name}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
