import React, { useEffect, useState } from 'react'
import {
  BarChart3,
  BookOpen,
  CircuitBoard,
  ExternalLink,
  History,
  Layers,
  Loader2,
  Moon,
  ScanLine,
  Sun,
} from 'lucide-react'
import { api } from './lib/api'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { BatchPage } from './pages/BatchPage'
import { GuidePage } from './pages/GuidePage'
import { HistoryPage } from './pages/HistoryPage'
import { InspectPage } from './pages/InspectPage'
import type { MetaResponse } from './types'

const TABS = [
  { id: 'inspect', label: 'Kiểm tra 1 ảnh', short: 'Quét PCB', icon: ScanLine },
  { id: 'batch', label: 'Kiểm tra hàng loạt', short: 'Theo lô', icon: Layers },
  { id: 'guide', label: 'Cẩm nang 8 lỗi', short: '8 Lỗi', icon: BookOpen },
  { id: 'analytics', label: 'Thống kê QA', short: 'Thống kê', icon: BarChart3 },
  { id: 'history', label: 'Lịch sử', short: 'Lịch sử', icon: History },
]

export function App() {
  const [tab, setTab] = useState('inspect')
  const [dark, setDark] = useState(true)
  const [meta, setMeta] = useState<MetaResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [historyRefreshKey, setHistoryRefreshKey] = useState(0)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
  }, [dark])

  useEffect(() => {
    api
      .getMeta()
      .then(setMeta)
      .catch((e) => setError(e.message))
  }, [])

  const switchTab = (next: string) => {
    setTab(next)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <div className="min-h-screen flex flex-col">
      {/* Sleek Industrial Glass Header */}
      <header className="sticky top-0 z-40 bg-[#0b1322]/90 text-white border-b border-slate-800/90 backdrop-blur-2xl shadow-sm">
        <div className="max-w-[1400px] mx-auto px-3 sm:px-6 h-14 sm:h-16 flex items-center justify-between gap-2 sm:gap-4">
          <button
            onClick={() => switchTab('inspect')}
            className="flex items-center gap-2.5 shrink-0 text-left group"
          >
            <div className="w-8 h-8 sm:w-9 sm:h-9 rounded-xl bg-gradient-to-br from-teal-400 to-cyan-600 flex items-center justify-center shadow-md shadow-teal-500/20 group-hover:scale-105 transition">
              <CircuitBoard className="w-4 h-4 sm:w-5 sm:h-5 text-white" />
            </div>
            <div>
              <div className="text-xs sm:text-sm font-extrabold tracking-tight leading-none">
                PCB AOI <span className="text-teal-400">Inspector</span>
              </div>
              <div className="text-[10px] text-slate-400 mt-0.5 hidden sm:block">
                AI Kiểm định 8 loại lỗi bo mạch · 6 Engines
              </div>
            </div>
          </button>

          {/* Desktop Navigation */}
          <nav className="hidden lg:flex items-center gap-1 p-1 rounded-2xl bg-slate-900/90 border border-slate-800">
            {TABS.map((t) => {
              const Icon = t.icon
              const active = tab === t.id
              return (
                <button
                  key={t.id}
                  onClick={() => switchTab(t.id)}
                  className={`px-3 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition-all ${
                    active
                      ? 'bg-gradient-to-r from-teal-600 to-cyan-600 text-white shadow-md shadow-teal-600/20'
                      : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {t.label}
                </button>
              )
            })}
          </nav>

          {/* Right Action Controls (mobile & desktop) */}
          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            {meta && (
              <div className="hidden md:flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-[11px] font-mono bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                {meta.runtime.cuda_available
                  ? meta.runtime.gpu_name?.replace('NVIDIA GeForce ', '')
                  : 'CPU'}
              </div>
            )}
            <a
              href={meta?.compare_app_url || 'http://127.0.0.1:8000'}
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-slate-800/90 hover:bg-slate-700 text-[11px] font-semibold text-cyan-300 border border-cyan-500/25 transition"
              title="Mở Web So sánh 4 mô hình AI"
            >
              <span className="hidden sm:inline">Web</span> So sánh AI
              <ExternalLink className="w-3 h-3" />
            </a>
            <button
              onClick={() => setDark((d) => !d)}
              className="p-2 rounded-xl bg-slate-800/90 hover:bg-slate-700 border border-slate-700/80 transition"
              title="Đổi giao diện Sáng / Tối"
              aria-label="Đổi giao diện Sáng / Tối"
            >
              {dark ? (
                <Sun className="w-4 h-4 text-amber-400" />
              ) : (
                <Moon className="w-4 h-4 text-slate-300" />
              )}
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-[1400px] w-full mx-auto px-3 sm:px-6 py-4 sm:py-6 pb-24 lg:pb-8">
        {error ? (
          <div className="aoi-card p-8 text-center text-red-500 text-sm font-semibold">
            Không thể kết nối Backend PCB AOI: {error}
          </div>
        ) : !meta ? (
          <div className="py-24 flex flex-col items-center gap-3 text-slate-500">
            <Loader2 className="w-8 h-8 animate-spin text-teal-500" />
            <div className="text-xs font-medium">Đang khởi động hệ thống AOI 6 Engines...</div>
          </div>
        ) : (
          <>
            <div className={tab === 'inspect' ? '' : 'hidden'}>
              <InspectPage
                meta={meta}
                onSaved={() => setHistoryRefreshKey((k) => k + 1)}
              />
            </div>
            <div className={tab === 'batch' ? '' : 'hidden'}>
              <BatchPage
                meta={meta}
                onDone={() => setHistoryRefreshKey((k) => k + 1)}
              />
            </div>
            {tab === 'guide' && <GuidePage />}
            {tab === 'analytics' && <AnalyticsPage key={historyRefreshKey} />}
            {tab === 'history' && <HistoryPage key={historyRefreshKey} meta={meta} />}
          </>
        )}
      </main>

      <footer className="hidden lg:block border-t border-slate-200 dark:border-slate-800 py-4 text-center text-[11px] text-slate-500">
        PCB AOI Inspector · Ứng dụng phân biệt 8 loại lỗi PCB (Ensemble WBF 4 Mô hình) · Hỗ trợ kiểm tra quang học AOI.
      </footer>

      {/* Mobile / Tablet Native Bottom Navigation Bar */}
      <nav className="lg:hidden fixed bottom-0 inset-x-0 z-50 border-t border-slate-200/90 dark:border-slate-800/90 bg-white/95 dark:bg-[#09121e]/95 backdrop-blur-2xl pb-safe shadow-[0_-8px_30px_rgba(0,0,0,0.16)]">
        <div className="grid grid-cols-5 gap-0.5 px-1.5 pt-1.5">
          {TABS.map((t) => {
            const Icon = t.icon
            const active = tab === t.id
            return (
              <button
                key={t.id}
                onClick={() => switchTab(t.id)}
                className={`flex flex-col items-center justify-center py-1.5 px-1 rounded-xl transition-all ${
                  active
                    ? 'text-teal-600 dark:text-teal-400 bg-teal-500/12'
                    : 'text-slate-500 dark:text-slate-400'
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? 'scale-110' : ''} transition-transform`} />
                <span className="text-[10px] font-semibold mt-1 truncate max-w-full leading-none">
                  {t.short}
                </span>
              </button>
            )
          })}
        </div>
      </nav>
    </div>
  )
}

export default App
