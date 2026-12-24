import React, { useCallback, useEffect, useState } from 'react'
import {
  BarChart3,
  Cpu,
  ExternalLink,
  History,
  LayoutDashboard,
  Loader2,
  Moon,
  Server,
  Sun,
  TrendingUp,
  Zap,
} from 'lucide-react'
import { api } from './lib/api'
import { BenchmarkPage } from './pages/BenchmarkPage'
import { CompareLabPage } from './pages/CompareLabPage'
import { HistoryPage } from './pages/HistoryPage'
import { OverviewPage } from './pages/OverviewPage'
import { PerClassPage } from './pages/PerClassPage'
import { TrainingCurvesPage } from './pages/TrainingCurvesPage'
import type { ComparisonRecord, OverviewData } from './types'

const NAV_ITEMS = [
  { id: 'overview', label: 'Tổng quan', icon: LayoutDashboard },
  { id: 'lab', label: 'So sánh trực tiếp', icon: Zap },
  { id: 'training', label: 'Huấn luyện & Curves', icon: TrendingUp },
  { id: 'perclass', label: 'Phân tích 8 lỗi', icon: BarChart3 },
  { id: 'history', label: 'Lịch sử & Xuất', icon: History },
  { id: 'benchmark', label: 'Benchmark & Hệ thống', icon: Server },
]

export function App() {
  const [tab, setTab] = useState<string>('overview')
  const [dark, setDark] = useState<boolean>(true)
  const [data, setData] = useState<OverviewData | null>(null)
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)
  const [loadedRecord, setLoadedRecord] = useState<ComparisonRecord | null>(null)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
  }, [dark])

  const loadOverview = useCallback(async () => {
    try {
      const res = await api.getOverview()
      setData(res)
      setError(null)
    } catch (e: any) {
      setError(e.message || 'Không thể kết nối Backend FastAPI.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadOverview()
  }, [loadOverview])

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-200 dark:border-slate-800/80 bg-white/85 dark:bg-[#070b14]/85 backdrop-blur-xl">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 shrink-0">
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-cyan-500 via-violet-500 to-amber-500 p-[2px] shadow-md">
              <div className="w-full h-full rounded-[10px] bg-slate-950 flex items-center justify-center">
                <Cpu className="w-4 h-4 text-cyan-400" />
              </div>
            </div>
            <div>
              <div className="text-sm font-extrabold tracking-tight leading-none">
                PCB-IND <span className="text-cyan-500">AI Compare</span>
              </div>
              <div className="text-[10px] text-slate-500 font-mono mt-0.5">
                YOLO26n · YOLOv8n · YOLOv8s · D-FINE-n
              </div>
            </div>
          </div>

          {/* Nav tabs */}
          <nav className="hidden lg:flex items-center gap-1 p-1 rounded-xl bg-slate-100 dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon
              const active = tab === item.id
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                    active
                      ? 'bg-white dark:bg-slate-800 text-cyan-600 dark:text-cyan-400 shadow-sm'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {item.label}
                </button>
              )
            })}
          </nav>

          {/* Right status & theme toggle */}
          <div className="flex items-center gap-2 shrink-0">
            {data && (
              <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                {data.runtime.cuda_available ? data.runtime.gpu_name?.replace('NVIDIA GeForce ', '') : 'CPU'}
              </div>
            )}
            {data?.pcb_app_url && (
              <a
                href={data.pcb_app_url}
                target="_blank"
                rel="noreferrer"
                className="hidden md:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-[11px] font-semibold bg-teal-500/10 text-teal-600 dark:text-teal-400 border border-teal-500/25 hover:bg-teal-500/20 transition"
                title="Mở Ứng dụng Kiểm tra lỗi PCB AOI"
              >
                Ứng dụng AOI
                <ExternalLink className="w-3 h-3" />
              </a>
            )}
            <button
              onClick={() => setDark((d) => !d)}
              className="p-2 rounded-xl border border-slate-200 dark:border-slate-800 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
              title="Đổi giao diện Sáng / Tối"
            >
              {dark ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-slate-600" />}
            </button>
          </div>
        </div>

        {/* Mobile/tablet scrollable nav */}
        <div className="lg:hidden overflow-x-auto border-t border-slate-200 dark:border-slate-800 px-3 py-2 flex gap-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = tab === item.id
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap ${
                  active
                    ? 'bg-cyan-500 text-white'
                    : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {item.label}
              </button>
            )
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-6">
        {loading ? (
          <div className="flex flex-col items-center justify-center py-24 gap-3 text-slate-500">
            <Loader2 className="w-8 h-8 animate-spin text-cyan-500" />
            <div className="text-sm font-medium">Đang tải dữ liệu 3 mô hình AI...</div>
          </div>
        ) : error || !data ? (
          <div className="glass-panel p-8 text-center space-y-3">
            <div className="text-rose-500 font-bold">Không thể kết nối Backend API</div>
            <div className="text-xs text-slate-500">{error}</div>
            <button
              onClick={loadOverview}
              className="px-4 py-2 rounded-xl bg-cyan-500 text-white text-xs font-semibold"
            >
              Thử lại
            </button>
          </div>
        ) : (
          <>
            {tab === 'overview' && <OverviewPage data={data} onNavigate={setTab} />}
            {tab === 'lab' && (
              <CompareLabPage
                overview={data}
                loadedRecord={loadedRecord}
                onClearLoaded={() => setLoadedRecord(null)}
                onSavedComparison={loadOverview}
              />
            )}
            {tab === 'training' && <TrainingCurvesPage data={data} />}
            {tab === 'perclass' && <PerClassPage data={data} />}
            {tab === 'history' && (
              <HistoryPage
                legacyCount={data.stats.legacy_inspections}
                onOpenRecord={(rec) => {
                  setLoadedRecord(rec)
                  setTab('lab')
                }}
                onChanged={loadOverview}
              />
            )}
            {tab === 'benchmark' && (
              <BenchmarkPage data={data} onRefreshOverview={loadOverview} />
            )}
          </>
        )}
      </main>

      <footer className="border-t border-slate-200 dark:border-slate-800/70 py-4 px-6 text-center text-[11px] text-slate-500">
        PCB-IND v4 AI Model Comparison Lab · FastAPI + PyTorch CUDA + React/Vite/Recharts · 4 mô hình thực tế: YOLO26n · YOLOv8n · YOLOv8s · D-FINE-n
      </footer>
    </div>
  )
}

export default App
