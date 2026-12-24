import React, { useEffect, useState } from 'react'
import { BarChart3, CheckCircle2, Gauge, Loader2, XCircle } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../lib/api'
import type { AnalyticsResponse } from '../types'

export const AnalyticsPage: React.FC = () => {
  const [data, setData] = useState<AnalyticsResponse | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api
      .getAnalytics()
      .then(setData)
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="py-20 flex justify-center">
        <Loader2 className="w-7 h-7 animate-spin text-teal-600" />
      </div>
    )
  }

  if (!data || data.total_boards === 0) {
    return (
      <div className="aoi-card p-10 text-center space-y-2">
        <BarChart3 className="w-8 h-8 mx-auto text-slate-400" />
        <div className="font-bold">Chưa có dữ liệu thống kê QA</div>
        <p className="text-xs text-slate-500">
          Hãy chạy kiểm tra 1 ảnh hoặc kiểm tra hàng loạt để hệ thống tự động thống kê Pareto & tỷ lệ PASS/NG.
        </p>
      </div>
    )
  }

  const verdictPie = [
    { name: 'PASS (Đạt)', value: data.verdict_counts.PASS, color: '#10b981' },
    { name: 'WARNING (Nhẹ)', value: data.verdict_counts.WARNING, color: '#f59e0b' },
    { name: 'FAIL (NG)', value: data.verdict_counts.FAIL, color: '#ef4444' },
  ].filter((x) => x.value > 0)

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <div className="aoi-card p-4">
          <div className="text-xs text-slate-500">Tổng bo đã kiểm tra</div>
          <div className="text-2xl font-extrabold num mt-1">{data.total_boards}</div>
          <div className="text-[11px] text-slate-500 mt-0.5">{data.total_defects} lỗi phát hiện</div>
        </div>
        <div className="aoi-card p-4 border-l-4 border-l-emerald-500">
          <div className="text-xs text-slate-500 flex items-center gap-1">
            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" /> Tỷ lệ Đạt (PASS)
          </div>
          <div className="text-2xl font-extrabold text-emerald-600 num mt-1">{data.pass_rate}%</div>
          <div className="text-[11px] text-slate-500 mt-0.5">{data.verdict_counts.PASS} bo mạch</div>
        </div>
        <div className="aoi-card p-4 border-l-4 border-l-red-500">
          <div className="text-xs text-slate-500 flex items-center gap-1">
            <XCircle className="w-3.5 h-3.5 text-red-500" /> Tỷ lệ NG (FAIL)
          </div>
          <div className="text-2xl font-extrabold text-red-600 num mt-1">{data.fail_rate}%</div>
          <div className="text-[11px] text-slate-500 mt-0.5">{data.verdict_counts.FAIL} bo mạch</div>
        </div>
        <div className="aoi-card p-4">
          <div className="text-xs text-slate-500 flex items-center gap-1">
            <Gauge className="w-3.5 h-3.5 text-teal-600" /> Độ trễ TB
          </div>
          <div className="text-2xl font-extrabold num mt-1">{data.avg_latency_ms} ms</div>
          <div className="text-[11px] text-slate-500 mt-0.5">TB {data.avg_defects_per_board} lỗi / bo</div>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 aoi-card p-5">
          <h3 className="text-sm font-bold mb-1">Biểu đồ Pareto — Phân bố 8 loại lỗi PCB</h3>
          <p className="text-xs text-slate-500 mb-3">Sắp xếp giảm dần theo tần suất lỗi để ưu tiên xử lý gốc rễ.</p>
          <div className="h-[320px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.defect_pareto} margin={{ top: 10, right: 16, left: -10, bottom: 25 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.25} />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} angle={-18} textAnchor="end" />
                <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" name="Số lỗi" radius={[6, 6, 0, 0]}>
                  {data.defect_pareto.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 aoi-card p-5">
          <h3 className="text-sm font-bold mb-1">Tỷ trọng kết luận kiểm tra (PASS / WARNING / FAIL)</h3>
          <p className="text-xs text-slate-500 mb-3">Phân loại theo mức độ nghiêm trọng của lỗi.</p>
          <div className="h-[320px]">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={verdictPie}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={62}
                  outerRadius={105}
                  paddingAngle={3}
                  label
                >
                  {verdictPie.map((entry, idx) => (
                    <Cell key={idx} fill={entry.color} />
                  ))}
                </Pie>
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Tooltip />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="aoi-card p-5">
        <h3 className="text-sm font-bold mb-3">Thống kê theo mô hình AI đã sử dụng</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 uppercase tracking-wider text-slate-500">
                <th className="py-2 px-3 text-left">Engine</th>
                <th className="py-2 px-3 text-right">Số bo đã quét</th>
                <th className="py-2 px-3 text-right">Tổng lỗi</th>
                <th className="py-2 px-3 text-right">Số bo NG (FAIL)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70 num">
              {data.by_engine.map((e) => (
                <tr key={e.engine}>
                  <td className="py-2.5 px-3 font-bold">{e.engine}</td>
                  <td className="py-2.5 px-3 text-right">{e.boards}</td>
                  <td className="py-2.5 px-3 text-right">{e.defects}</td>
                  <td className="py-2.5 px-3 text-right text-red-600 font-semibold">{e.fails}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
