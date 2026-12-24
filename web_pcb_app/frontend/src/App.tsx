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
  { id: 'inspect', label: 'Kiểm tra 1 ảnh', icon: ScanLine },
  { id: 'batch', label: 'Kiểm tra hàng loạt', icon: Layers },
  { id: 'guide', label: 'Cẩm nang 8 lỗi', icon: BookOpen },
  { id: 'analytics', label: 'Thống kê QA', icon: BarChart3 },
  { id: 'history', label: 'Lịch sử', icon: History },
]

export function App() {
  const [tab, setTab] = useState('inspect')
  const [dark, setDark] = useState(false)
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

  return (
    <div className="min-h-screen flex flex-col">
      {/* Crisp dark slate industrial header */}
      <header className="sticky top-0 z-40 bg-[#0f172a] text-white border-b border-slate-800 shadow-sm">
        <div className="max-w-[1400px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 shrink-0">
            <div className="w-9 h-9 rounded-xl bg-teal-600 flex items-center justify-center shadow">
              <CircuitBoard className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="text-sm font-extrabold tracking-tight leading-none">
                PCB AOI <span className="text-teal-400">Inspector</span>
              </div>
              <div className="text-[10px] text-slate-400 mt-0.5">
                Ứng dụng phân biệt 8 loại lỗi PCB
              </div>
            </div>
          </div>

          <nav className="hidden lg:flex items-center gap-1">
            {TABS.map((t) => {
              const Icon = t.icon
              const active = tab === t.id
              return (
                <button
                  key={t.id}
                  onClick={() => setTab(t.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition ${
                    active ? 'bg-teal-600 text-white shadow' : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {t.label}
                </button>
              )
            })}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            <a
              href={meta?.compare_app_url || 'http://127.0.0.1:8000'}
              target="_blank"
              rel="noreferrer"
              className="hidden sm:flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-cyan-300 border border-slate-700 transition"
              title="Mở web so sánh 3 mô hình AI (cổng 8000)"
            >
              Web so sánh AI
              <ExternalLink className="w-3 h-3" />
            </a>
            <button
              onClick={() => setDark((d) => !d)}
              className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 transition"
              title="Đổi giao diện Sáng / Tối"
            >
              {dark ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-slate-300" />}
            </button>
          </div>
        </div>

        {/* Mobile nav */}
        <div className="lg:hidden overflow-x-auto px-3 py-2 flex gap-1.5 border-t border-slate-800">
          {TABS.map((t) => {
            const Icon = t.icon
            const active = tab === t.id
            return (
              <button
                key={t.id}
                onClick={() => setTab(t.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-1.5 whitespace-nowrap ${
                  active ? 'bg-teal-600 text-white' : 'bg-slate-800 text-slate-300'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {t.label}
              </button>
            )
          })}
        </div>
      </header>

      <main className="flex-1 max-w-[1400px] w-full mx-auto px-4 sm:px-6 py-6">
        {error ? (
          <div className="aoi-card p-8 text-center text-red-500 text-sm font-semibold">
            Không thể kết nối Backend PCB AOI: {error}
          </div>
        ) : !meta ? (
          <div className="py-24 flex flex-col items-center gap-3 text-slate-500">
            <Loader2 className="w-7 h-7 animate-spin text-teal-600" />
            <div className="text-xs font-medium">Đang khởi động ứng dụng AOI...</div>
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

      <footer className="border-t border-slate-200 dark:border-slate-800 py-4 text-center text-[11px] text-slate-500">
        PCB AOI Inspector · Ứng dụng phân biệt 8 loại lỗi PCB · Lưu ý: Kết quả hỗ trợ kiểm tra quang học AOI, không thay thế kiểm tra điện (E-Test).
      </footer>
    </div>
  )
}

export default App
