import React, { useState } from 'react'
import type { Detection, GroundTruthBox, PcbClass } from '../types'

interface AnnotatedCanvasProps {
  imageUrl: string
  width: number
  height: number
  detections: Detection[]
  groundTruth?: GroundTruthBox[] | null
  showGroundTruth?: boolean
  showLabels?: boolean
  classes: PcbClass[]
  accentColor: string
  highlightIndex?: number | null
  onHoverIndex?: (idx: number | null) => void
}

export const AnnotatedCanvas: React.FC<AnnotatedCanvasProps> = ({
  imageUrl,
  width,
  height,
  detections,
  groundTruth,
  showGroundTruth = false,
  showLabels = true,
  classes,
  accentColor,
  highlightIndex = null,
  onHoverIndex,
}) => {
  const [internalHover, setInternalHover] = useState<number | null>(null)
  const activeHover = highlightIndex !== null ? highlightIndex : internalHover

  const colorFor = (name: string) => classes.find((c) => c.name === name)?.color || accentColor
  const w = width || 300
  const h = height || 300

  return (
    <div className="relative w-full overflow-hidden rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-950 aspect-square select-none">
      <img
        src={imageUrl}
        alt="PCB ROI"
        className="w-full h-full object-contain block"
        draggable={false}
      />
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="absolute inset-0 w-full h-full pointer-events-none"
        preserveAspectRatio="xMidYMid meet"
      >
        {/* Ground truth dashed boxes */}
        {showGroundTruth &&
          groundTruth?.map((gt, idx) => {
            const [x1, y1, x2, y2] = gt.bbox
            const bw = Math.max(1, x2 - x1)
            const bh = Math.max(1, y2 - y1)
            const ly = y1 > 16 ? y1 - 3 : Math.min(h - 3, y2 + 11)
            return (
              <g key={`gt-${idx}`}>
                <rect
                  x={x1}
                  y={y1}
                  width={bw}
                  height={bh}
                  fill="rgba(16, 185, 129, 0.08)"
                  stroke="#10b981"
                  strokeWidth={2}
                  strokeDasharray="5 3"
                />
                {showLabels && (
                  <text
                    x={x1 + 2}
                    y={ly}
                    fill="#34d399"
                    fontSize={9.5}
                    fontWeight={700}
                    fontFamily="JetBrains Mono, monospace"
                    style={{ textShadow: '0 1px 2px rgba(0,0,0,0.95)' }}
                  >
                    GT: {gt.class_name}
                  </text>
                )}
              </g>
            )
          })}

        {/* Predicted boxes */}
        {detections.map((det, idx) => {
          const [x1, y1, x2, y2] = det.bbox
          const bw = Math.max(1, x2 - x1)
          const bh = Math.max(1, y2 - y1)
          const col = colorFor(det.class_name)
          const isHot = activeHover === idx
          const label = `${det.class_name} ${(det.confidence * 100).toFixed(0)}%`
          const estW = Math.max(48, label.length * 5.6 + 8)
          const labelY = y1 > 14 ? y1 - 13 : y2 + 1
          const clampedX = Math.max(0, Math.min(w - estW, x1))

          return (
            <g
              key={`det-${idx}`}
              style={{
                opacity: activeHover === null || isHot ? 1 : 0.35,
                transition: 'opacity 140ms ease',
              }}
              className="pointer-events-auto cursor-pointer"
              onMouseEnter={() => {
                setInternalHover(idx)
                onHoverIndex?.(idx)
              }}
              onMouseLeave={() => {
                setInternalHover(null)
                onHoverIndex?.(null)
              }}
            >
              <rect
                x={x1}
                y={y1}
                width={bw}
                height={bh}
                fill={isHot ? `${col}33` : `${col}18`}
                stroke={col}
                strokeWidth={isHot ? 3 : 2}
                rx={2}
              />
              {showLabels && (
                <g>
                  <rect x={clampedX} y={labelY} width={estW} height={13} rx={2} fill={col} />
                  <text
                    x={clampedX + 4}
                    y={labelY + 9.5}
                    fill="#020617"
                    fontSize={8.5}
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
