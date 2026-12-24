import React, { useCallback, useEffect, useMemo, useState } from 'react'
import {
  ArrowRight,
  BarChart3,
  Command,
  Cpu,
  ExternalLink,
  History,
  LayoutDashboard,
  Loader2,
  Moon,
  Search,
  Server,
  Sparkles,
  Sun,
  TrendingUp,
  X,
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
  { id: 'overview', label: 'Tổng quan', short: 'Tổng quan', icon: LayoutDashboard, desc: 'Bảng điều khiển, Trợ lý AI & Benchmark' },
  { id: 'lab', label: 'So sánh trực tiếp', short: 'Lab 4 AI', icon: Zap, desc: 'Chạy 4 mô hình song song & chụp ảnh PCB' },
  { id: 'training', label: 'Huấn luyện & Curves', short: 'Curves', icon: TrendingUp, desc: 'Biểu đồ hội tụ Loss, mAP & Confusion Matrix' },
  { id: 'perclass', label: 'Phân tích 8 lỗi', short: '8 Lỗi', icon: BarChart3, desc: 'Chi tiết AP@50 từng lớp lỗi PCB' },
  { id: 'history', label: 'Lịch sử & Xuất', short: 'Lịch sử', icon: History, desc: 'Xem lại phiên so sánh & xuất PDF/CSV' },
  { id: 'benchmark', label: 'Benchmark & Hệ thống', short: 'Hệ thống', icon: Server, desc: 'Chạy đánh giá COCO & thông số GPU' },
]

export function App() {
  const [tab, setTab] = useState<string>('overview')
  const [dark, setDark] = useState<boolean>(true)
  const [data, setData] = useState<OverviewData | null>(null)
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)
  const [loadedRecord, setLoadedRecord] = useState<ComparisonRecord | null>(null)
  const [cmdOpen, setCmdOpen] = useState<boolean>(false)
  const [cmdQuery, setCmdQuery] = useState<string>('')

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
  }, [dark])

  // Global Ctrl+K / Cmd+K shortcut for smart command palette
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setCmdOpen((o) => !o)
      } else if (e.key === 'Escape') {
        setCmdOpen(false)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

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

  const switchTab = (next: string) => {
    setTab(next)
    setCmdOpen(false)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const filteredCommands = useMemo(() => {
    const q = cmdQuery.trim().toLowerCase()
    const base = NAV_ITEMS.map((item) => ({
      id: `nav-${item.id}`,
      title: item.label,
      subtitle: item.desc,
      icon: item.icon,
      action: () => switchTab(item.id),
    }))
    if (data?.pcb_app_url) {
      base.push({
        id: 'ext-aoi',
        title: 'Mở Ứng dụng Kiểm định PCB AOI',
        subtitle: 'Phân loại lỗi công nghiệp 6 engine (Ensemble WBF + TTA)',
        icon: ExternalLink,
        action: () => {
          window.open(data.pcb_app_url, '_blank', 'noopener,noreferrer')
          setCmdOpen(false)
        },
      })
    }
    base.push({
      id: 'toggle-theme',
      title: dark ? 'Chuyển sang giao diện Sáng (Light Mode)' : 'Chuyển sang giao diện Tối (Dark Mode)',
      subtitle: 'Tối ưu hiển thị ngày / đêm',
      icon: dark ? Sun : Moon,
      action: () => {
        setDark((d) => !d)
        setCmdOpen(false)
      },
    })
    if (!q) return base
    return base.filter(
      (c) => c.title.toLowerCase().includes(q) || c.subtitle.toLowerCase().includes(q)
    )
  }, [cmdQuery, data?.pcb_app_url, dark])

  return (
    <div className="min-h-screen flex flex-col">
      {/* Modern Floating Glass Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-slate-200/80 dark:border-slate-800/80 bg-white/80 dark:bg-[#060a14]/80 backdrop-blur-2xl">
        <div className="max-w-[1440px] mx-auto px-3 sm:px-6 h-14 sm:h-16 flex items-center justify-between gap-2 sm:gap-4">
          {/* Brand */}
          <button
            onClick={() => switchTab('overview')}
            className="flex items-center gap-2.5 shrink-0 text-left group"
          >
            <div className="w-8 h-8 sm:w-9 sm:h-9 rounded-xl bg-gradient-to-br from-cyan-400 via-violet-500 to-fuchsia-500 p-[2px] shadow-md shadow-cyan-500/20 group-hover:scale-105 transition">
              <div className="w-full h-full rounded-[10px] bg-slate-950 flex items-center justify-center">
                <Cpu className="w-4 h-4 text-cyan-400" />
              </div>
            </div>
            <div>
              <div className="text-xs sm:text-sm font-extrabold tracking-tight leading-none flex items-center gap-1.5">
                PCB-IND <span className="bg-gradient-to-r from-cyan-400 to-violet-400 bg-clip-text text-transparent">AI Lab</span>
              </div>
              <div className="text-[10px] text-slate-500 font-mono mt-0.5 hidden xs:block sm:block">
                4 Models · Ensemble WBF
              </div>
            </div>
          </button>

          {/* Desktop Nav Tabs */}
          <nav className="hidden lg:flex items-center gap-1 p-1 rounded-2xl bg-slate-100/90 dark:bg-slate-900/90 border border-slate-200/80 dark:border-slate-800">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon
              const active = tab === item.id
              return (
                <button
                  key={item.id}
                  onClick={() => switchTab(item.id)}
                  className={`px-3 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition-all ${
                    active
                      ? 'bg-white dark:bg-gradient-to-r dark:from-cyan-500/20 dark:to-blue-500/20 text-cyan-600 dark:text-cyan-300 shadow-sm dark:ring-1 dark:ring-cyan-500/30'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 hover:bg-white/60 dark:hover:bg-slate-800/60'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {item.label}
                </button>
              )
            })}
          </nav>

          {/* Right Smart Controls */}
          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            <button
              onClick={() => {
                setCmdQuery('')
                setCmdOpen(true)
              }}
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-100/80 dark:bg-slate-900/80 hover:border-cyan-500/40 text-xs text-slate-500 dark:text-slate-400 transition"
              title="Tìm nhanh tính năng (Ctrl+K)"
            >
              <Search className="w-3.5 h-3.5 text-cyan-500" />
              <span className="hidden xl:inline">Tìm nhanh...</span>
              <kbd className="hidden md:inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 font-mono text-[10px]">
                <Command className="w-2.5 h-2.5" />K
              </kbd>
            </button>

            {data && (
              <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-[11px] font-mono bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse" />
                {data.runtime.cuda_available
                  ? data.runtime.gpu_name?.replace('NVIDIA GeForce ', '')
                  : 'CPU'}
              </div>
            )}

            {data?.pcb_app_url && (
              <a
                href={data.pcb_app_url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl text-[11px] font-semibold bg-gradient-to-r from-teal-500/15 to-cyan-500/15 text-teal-600 dark:text-teal-300 border border-teal-500/30 hover:from-teal-500/25 hover:to-cyan-500/25 transition"
                title="Mở Ứng dụng Kiểm định PCB AOI"
              >
                <span className="hidden sm:inline">Ứng dụng</span> AOI
                <ExternalLink className="w-3 h-3" />
              </a>
            )}

            <button
              onClick={() => setDark((d) => !d)}
              className="p-2 rounded-xl border border-slate-200 dark:border-slate-800 bg-white/70 dark:bg-slate-900/70 hover:bg-slate-100 dark:hover:bg-slate-800 transition"
              title="Đổi giao diện Sáng / Tối"
              aria-label="Đổi giao diện Sáng / Tối"
            >
              {dark ? (
                <Sun className="w-4 h-4 text-amber-400" />
              ) : (
                <Moon className="w-4 h-4 text-slate-600" />
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content (bottom padding on mobile for native tab bar) */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-3 sm:px-6 py-4 sm:py-6 pb-24 lg:pb-8">
        {loading ? (
          <div className="flex flex-col items-center justify-center py-24 gap-3 text-slate-500">
            <div className="relative">
              <Loader2 className="w-9 h-9 animate-spin text-cyan-500" />
              <Sparkles className="w-4 h-4 text-violet-400 absolute -top-1 -right-1 animate-pulse" />
            </div>
            <div className="text-sm font-medium">Đang tải dữ liệu 4 mô hình AI & Benchmark...</div>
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
            {tab === 'overview' && <OverviewPage data={data} onNavigate={switchTab} />}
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
                  switchTab('lab')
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

      {/* Desktop Footer */}
      <footer className="hidden lg:block border-t border-slate-200/80 dark:border-slate-800/80 py-4 text-center text-[11px] text-slate-500">
        PCB-IND v4 AI Comparison Platform · YOLO26n · YOLOv8n · YOLOv8s · D-FINE-n · Ensemble WBF (4 Models)
      </footer>

      {/* Mobile / Tablet Native Bottom Navigation Bar */}
      <nav className="lg:hidden fixed bottom-0 inset-x-0 z-50 border-t border-slate-200/90 dark:border-slate-800/90 bg-white/92 dark:bg-[#070d1c]/92 backdrop-blur-2xl pb-safe shadow-[0_-8px_30px_rgba(0,0,0,0.12)]">
        <div className="grid grid-cols-6 gap-0.5 px-1.5 pt-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = tab === item.id
            return (
              <button
                key={item.id}
                onClick={() => switchTab(item.id)}
                className={`flex flex-col items-center justify-center py-1.5 px-0.5 rounded-xl transition-all ${
                  active
                    ? 'text-cyan-600 dark:text-cyan-400 bg-cyan-500/10'
                    : 'text-slate-500 dark:text-slate-400 hover:text-slate-800 dark:hover:text-slate-200'
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? 'scale-110' : ''} transition-transform`} />
                <span className="text-[10px] font-semibold mt-1 truncate max-w-full leading-none">
                  {item.short}
                </span>
              </button>
            )
          })}
        </div>
      </nav>

      {/* Smart Command Palette Modal (Ctrl+K) */}
      {cmdOpen && (
        <div
          className="fixed inset-0 z-[60] bg-slate-950/60 backdrop-blur-sm flex items-start justify-center pt-16 sm:pt-24 px-3"
          onClick={() => setCmdOpen(false)}
        >
          <div
            className="w-full max-w-lg rounded-2xl bg-white dark:bg-[#0d1629] border border-slate-200 dark:border-slate-700/80 shadow-2xl overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-2.5 px-4 py-3 border-b border-slate-200 dark:border-slate-800">
              <Search className="w-4 h-4 text-cyan-500 shrink-0" />
              <input
                autoFocus
                value={cmdQuery}
                onChange={(e) => setCmdQuery(e.target.value)}
                placeholder="Tìm trang, công cụ AI, chế độ hiển thị..."
                className="flex-1 bg-transparent text-sm outline-none placeholder:text-slate-400"
              />
              <button
                onClick={() => setCmdOpen(false)}
                className="p-1 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-slate-400"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="max-h-80 overflow-y-auto p-2 space-y-1">
              {filteredCommands.map((cmd) => {
                const Icon = cmd.icon
                return (
                  <button
                    key={cmd.id}
                    onClick={cmd.action}
                    className="w-full flex items-center justify-between gap-3 px-3 py-2.5 rounded-xl hover:bg-cyan-500/10 text-left transition group"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div className="w-8 h-8 rounded-lg bg-slate-100 dark:bg-slate-800 group-hover:bg-cyan-500/20 flex items-center justify-center shrink-0">
                        <Icon className="w-4 h-4 text-cyan-500" />
                      </div>
                      <div className="min-w-0">
                        <div className="text-xs font-bold truncate">{cmd.title}</div>
                        <div className="text-[11px] text-slate-500 truncate">{cmd.subtitle}</div>
                      </div>
                    </div>
                    <ArrowRight className="w-3.5 h-3.5 text-slate-400 group-hover:text-cyan-400 shrink-0" />
                  </button>
                )
              })}
              {filteredCommands.length === 0 && (
                <div className="py-8 text-center text-xs text-slate-500">
                  Không tìm thấy lệnh phù hợp.
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
