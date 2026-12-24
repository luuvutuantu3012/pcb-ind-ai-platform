import React from 'react'
import type { DetectionItem } from '../types'

interface DefectCanvasProps {
  imageUrl: string
  width: number
  height: number
  detections: DetectionItem[]
  groundTruth?: { class_id: number; class_name: string; bbox: [number, number, number, number] }[] | null
  showLabels?: boolean
  showGt?: boolean
  selectedIndex: number | null
  onSelectIndex: (idx: number | null) => void
  zoomToSelected?: boolean
}

export const DefectCanvas: React.FC<DefectCanvasProps> = ({
  imageUrl,
  width,
  height,
  detections,
  groundTruth,
  showLabels = true,
  showGt = false,
  selectedIndex,
  onSelectIndex,
  zoomToSelected = false,
}) => {
  const w = width || 300
  const h = height || 300

  let viewBox = `0 0 ${w} ${h}`
  if (zoomToSelected && selectedIndex !== null && detections[selectedIndex]) {
    const [x1, y1, x2, y2] = detections[selectedIndex].bbox
    const pad = Math.max(24, Math.max(x2 - x1, y2 - y1) * 0.75)
    const vx = Math.max(0, x1 - pad)
    const vy = Math.max(0, y1 - pad)
    const vw = Math.min(w - vx, x2 - x1 + pad * 2)
    const vh = Math.min(h - vy, y2 - y1 + pad * 2)
    const size = Math.max(vw, vh, 60)
    const cx = vx + vw / 2
    const cy = vy + vh / 2
    const sx = Math.max(0, Math.min(w - size, cx - size / 2))
    const sy = Math.max(0, Math.min(h - size, cy - size / 2))
    viewBox = `${sx} ${sy} ${Math.min(size, w)} ${Math.min(size, h)}`
  }

  return (
    <div className="relative w-full aspect-square rounded-2xl overflow-hidden bg-slate-950 border border-slate-200 dark:border-slate-800 shadow-inner select-none">
      <svg viewBox={viewBox} className="w-full h-full block transition-all duration-300">
        <image href={imageUrl} x="0" y="0" width={w} height={h} preserveAspectRatio="xMidYMid meet" />

        {/* Optional Ground Truth dashed overlay */}
        {showGt &&
          groundTruth?.map((gt, idx) => {
            const [x1, y1, x2, y2] = gt.bbox
            return (
              <rect
                key={`gt-${idx}`}
                x={x1}
                y={y1}
                width={Math.max(1, x2 - x1)}
                height={Math.max(1, y2 - y1)}
                fill="rgba(16,185,129,0.06)"
                stroke="#10b981"
                strokeWidth={1.8}
                strokeDasharray="4 3"
              />
            )
          })}

        {/* Predicted defect boxes */}
        {detections.map((d, idx) => {
          const [x1, y1, x2, y2] = d.bbox
          const bw = Math.max(1, x2 - x1)
          const bh = Math.max(1, y2 - y1)
          const isSel = selectedIndex === idx
          const dimmed = selectedIndex !== null && !isSel
          const label = `#${idx + 1} ${d.class_name} ${(d.confidence * 100).toFixed(0)}%`
          const lw = Math.max(54, label.length * 5.2 + 8)
          const ly = y1 > 14 ? y1 - 13 : y2 + 1
          const lx = Math.max(0, Math.min(w - lw, x1))

          return (
            <g
              key={idx}
              style={{ opacity: dimmed ? 0.3 : 1, cursor: 'pointer', transition: 'opacity 150ms' }}
              onClick={() => onSelectIndex(isSel ? null : idx)}
            >
              <rect
                x={x1}
                y={y1}
                width={bw}
                height={bh}
                fill={isSel ? `${d.color}30` : `${d.color}15`}
                stroke={d.color}
                strokeWidth={isSel ? 3 : 2}
                rx={2}
              />
              {showLabels && (
                <g>
                  <rect x={lx} y={ly} width={lw} height={12.5} rx={2} fill={d.color} />
                  <text
                    x={lx + 3.5}
                    y={ly + 9}
                    fill="#ffffff"
                    fontSize={8}
                    fontWeight={700}
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {label}
                  </text>
                </g>
              )}
            </g>
          )
        })}
      </svg>
    </div>
  )
}
