import React, { useEffect, useState } from 'react'
import { CheckCircle2, Cpu, Download, Loader2, Play, RefreshCw, Server, Zap } from 'lucide-react'
import { api, fmtParams, fmtTime } from '../lib/api'
import { MODEL_COLORS, MODEL_ORDER, type OverviewData } from '../types'

interface BenchmarkPageProps {
  data: OverviewData
  onRefreshOverview: () => void
}

export const BenchmarkPage: React.FC<BenchmarkPageProps> = ({ data, onRefreshOverview }) => {
  const [job, setJob] = useState<{
    running: boolean
    progress: number
    message: string
    error: string | null
  }>({ running: false, progress: 0, message: '', error: null })

  useEffect(() => {
    let timer: number | undefined
    const poll = async () => {
      try {
        const res = await api.getBenchmark()
        setJob(res.job)
        if (res.job.running) {
          timer = window.setTimeout(poll, 2000)
        } else if (res.job.progress === 1) {
          onRefreshOverview()
        }
      } catch {
        // ignore
      }
    }
    poll()
    return () => {
      if (timer) window.clearTimeout(timer)
    }
  }, [])

  const startBenchmark = async () => {
    try {
      const res = await api.runBenchmark('test,val')
      setJob(res.job)
      const poll = async () => {
        const cur = await api.getBenchmark()
        setJob(cur.job)
        if (cur.job.running) {
          setTimeout(poll, 2000)
        } else {
          onRefreshOverview()
        }
      }
      setTimeout(poll, 1500)
    } catch (e: any) {
      setJob({ running: false, progress: 0, message: e.message, error: e.message })
    }
  }

  return (
    <div className="space-y-5">
      {/* Environment Card */}
      <div className="glass-panel p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold flex items-center gap-2">
              <Server className="w-5 h-5 text-cyan-400" />
              Môi trường chạy & Benchmark hợp nhất
            </h2>
            <p className="text-xs text-slate-500">
              Kiểm tra phần cứng, trạng thái nạp mô hình PyTorch và chạy lại đánh giá COCO hợp nhất trên tập TEST & VAL.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={startBenchmark}
              disabled={job.running}
              className="px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 disabled:opacity-50 text-white text-xs font-semibold flex items-center gap-2 shadow-lg shadow-cyan-500/20"
            >
              {job.running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              {job.running ? 'Đang chạy benchmark...' : 'Chạy lại Benchmark (TEST + VAL)'}
            </button>
            <a
              href="/api/benchmark/export/json"
              className="px-3 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-xs font-semibold flex items-center gap-1.5 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <Download className="w-3.5 h-3.5" /> JSON
            </a>
            <a
              href="/api/benchmark/export/md"
              className="px-3 py-2 rounded-xl border border-slate-300 dark:border-slate-700 text-xs font-semibold flex items-center gap-1.5 hover:bg-slate-100 dark:hover:bg-slate-800"
            >
              <Download className="w-3.5 h-3.5" /> Markdown
            </a>
          </div>
        </div>

        {(job.running || job.progress > 0) && (
          <div className="rounded-xl bg-slate-100 dark:bg-slate-800/60 p-4 space-y-2">
            <div className="flex justify-between text-xs font-medium">
              <span>{job.message}</span>
              <span className="font-mono">{Math.round(job.progress * 100)}%</span>
            </div>
            <div className="w-full h-2 rounded-full bg-slate-300 dark:bg-slate-700 overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-cyan-500 to-emerald-500 transition-all duration-300"
                style={{ width: `${Math.round(job.progress * 100)}%` }}
              />
            </div>
            {job.error && <div className="text-xs text-rose-500">{job.error}</div>}
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div className="glass-card p-3">
            <div className="text-slate-500 mb-1 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-cyan-400" /> Thiết bị tăng tốc
            </div>
            <div className="font-bold text-sm">{data.runtime.gpu_name || 'CPU'}</div>
            <div className="text-emerald-500 font-medium mt-0.5">
              {data.runtime.cuda_available ? 'CUDA Enabled' : 'CPU Mode'}
            </div>
          </div>
          <div className="glass-card p-3">
            <div className="text-slate-500 mb-1 flex items-center gap-1.5">
              <Zap className="w-3.5 h-3.5 text-violet-400" /> PyTorch
            </div>
            <div className="font-bold text-sm font-mono">{data.runtime.torch_version}</div>
            <div className="text-slate-500 mt-0.5">FastAPI + React/Vite</div>
          </div>
          <div className="glass-card p-3">
            <div className="text-slate-500 mb-1 flex items-center gap-1.5">
              <RefreshCw className="w-3.5 h-3.5 text-amber-400" /> Benchmark gần nhất
            </div>
            <div className="font-bold text-sm">
              {data.benchmark ? fmtTime(data.benchmark.generated_at) : 'Chưa có'}
            </div>
            <div className="text-slate-500 mt-0.5">faster-coco-eval</div>
          </div>
          <div className="glass-card p-3">
            <div className="text-slate-500 mb-1 flex items-center gap-1.5">
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" /> Trọng số 3 mô hình
            </div>
            <div className="font-bold text-sm">
              {data.models.filter((m) => m.weights_exists).length} / {data.models.length} sẵn sàng
            </div>
            <div className="text-slate-500 mt-0.5">Nạp lười (lazy load) khi suy luận</div>
          </div>
        </div>
      </div>

      {/* Architecture comparison matrix */}
      <div className="glass-panel p-5 space-y-3">
        <h3 className="text-sm font-bold">Bảng so sánh kiến trúc & thông số kỹ thuật</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-slate-800 uppercase tracking-wider text-slate-500">
                <th className="py-2.5 px-3 text-left">Thuộc tính</th>
                {MODEL_ORDER.map((m) => (
                  <th key={m} className="py-2.5 px-3 text-left" style={{ color: MODEL_COLORS[m] }}>
                    {m}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
              <tr>
                <td className="py-2.5 px-3 font-semibold text-slate-500">Họ mô hình</td>
                {data.models.map((m) => (
                  <td key={m.id} className="py-2.5 px-3">{m.family}</td>
                ))}
              </tr>
              <tr>
                <td className="py-2.5 px-3 font-semibold text-slate-500">Kiến trúc</td>
                {data.models.map((m) => (
                  <td key={m.id} className="py-2.5 px-3">{m.architecture}</td>
                ))}
              </tr>
              <tr>
                <td className="py-2.5 px-3 font-semibold text-slate-500">Framework</td>
                {data.models.map((m) => (
                  <td key={m.id} className="py-2.5 px-3">{m.framework}</td>
                ))}
              </tr>
              <tr>
                <td className="py-2.5 px-3 font-semibold text-slate-500">Số tham số (Params)</td>
                {MODEL_ORDER.map((mid) => {
                  const p = data.benchmark?.splits?.test?.[mid]?.n_parameters ?? data.training[mid]?.n_parameters
                  return (
                    <td key={mid} className="py-2.5 px-3 font-mono font-semibold">
                      {fmtParams(p)}
                    </td>
                  )
                })}
              </tr>
              <tr>
                <td className="py-2.5 px-3 font-semibold text-slate-500">Dung lượng checkpoint</td>
                {MODEL_ORDER.map((mid) => {
                  const sz = data.benchmark?.splits?.test?.[mid]?.weights_size_mb ?? data.training[mid]?.weights_size_mb
                  return (
                    <td key={mid} className="py-2.5 px-3 font-mono">
                      {sz ? `${sz} MB` : '—'}
                    </td>
                  )
                })}
              </tr>
              <tr>
                <td className="py-2.5 px-3 font-semibold text-slate-500">Epoch đã train</td>
                {MODEL_ORDER.map((mid) => {
                  const tr = data.training[mid]
                  return (
                    <td key={mid} className="py-2.5 px-3 font-mono">
                      {tr?.epochs_completed ?? '—'} / {tr?.target_epochs ?? 100}
                      {tr?.status === 'early_stopped' ? ' (early stop)' : ''}
                    </td>
                  )
                })}
              </tr>
              <tr>
                <td className="py-2.5 px-3 font-semibold text-slate-500">Thời gian train</td>
                {MODEL_ORDER.map((mid) => {
                  const s = data.training[mid]?.training_time_s
                  return (
                    <td key={mid} className="py-2.5 px-3 font-mono">
                      {s ? `${(s / 60).toFixed(1)} phút` : 'Chưa ghi log thời gian'}
                    </td>
                  )
                })}
              </tr>
              <tr>
                <td className="py-2.5 px-3 font-semibold text-slate-500">Trạng thái nạp live</td>
                {MODEL_ORDER.map((mid) => {
                  const st = data.runtime.models[mid]
                  return (
                    <td key={mid} className="py-2.5 px-3">
                      <span
                        className={`px-2 py-0.5 rounded-full text-[10px] font-bold ${
                          st?.loaded
                            ? 'bg-emerald-500/15 text-emerald-500'
                            : st?.weights_exists
                            ? 'bg-cyan-500/15 text-cyan-500'
                            : 'bg-rose-500/15 text-rose-500'
                        }`}
                      >
                        {st?.loaded ? 'Đã nạp RAM/VRAM' : st?.weights_exists ? 'Sẵn sàng nạp' : 'Thiếu file'}
                      </span>
                    </td>
                  )
                })}
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
