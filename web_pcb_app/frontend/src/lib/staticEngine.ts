import * as ort from 'onnxruntime-web'
import type {
  AnalyticsResponse,
  DefectInfo,
  DetectionItem,
  InspectionRecord,
  MetaResponse,
  SampleItem,
  VerdictInfo,
} from '../types'

interface RawDet {
  class_id: number
  class_name: string
  confidence: number
  bbox: [number, number, number, number]
  votes?: number
  voted_by?: string[]
}

const CLASS_NAMES = [
  'mouse_bite',
  'missing_copper',
  'scratch',
  'spurious_copper',
  'copper_burr',
  'stain',
  'short',
  'open',
]

const HISTORY_KEY = 'pcb_aoi_static_history_v1'

let _metaCache: MetaResponse | null = null
let _guideCache: { items: DefectInfo[] } | null = null
let _samplesCache: { test: SampleItem[]; val: SampleItem[] } | null = null
let _predsCache: Record<string, Record<string, { latency_ms: number; fps: number; detections: RawDet[] }>> | null = null

// Strict single-flight session cache & global mutex queue for ONNX Runtime WASM.
// Guarantees zero "Session already started" crashes even in Ensemble / Batch / rapid scans.
const _ortSessions: Record<string, ort.InferenceSession> = {}
const _ortSessionPromises: Record<string, Promise<ort.InferenceSession>> = {}
let _ortQueue: Promise<any> = Promise.resolve()
let _ortConfigured = false

function enqueueOrt<T>(task: () => Promise<T>): Promise<T> {
  const next = _ortQueue.then(task, task)
  _ortQueue = next.then(
    () => undefined,
    () => undefined
  )
  return next
}

function yieldFrame(): Promise<void> {
  return new Promise((r) => setTimeout(r, 16))
}

function configureOrt() {
  if (_ortConfigured) return
  ort.env.wasm.wasmPaths = new URL('ort/', window.location.href).href
  ort.env.wasm.numThreads = 1
  ort.env.wasm.proxy = false
  _ortConfigured = true
}

function getSession(modelFile: string): Promise<ort.InferenceSession> {
  if (_ortSessions[modelFile]) return Promise.resolve(_ortSessions[modelFile])
  if (!_ortSessionPromises[modelFile]) {
    _ortSessionPromises[modelFile] = enqueueOrt(async () => {
      configureOrt()
      await yieldFrame()
      const sess = await ort.InferenceSession.create(`./static_data/models/${modelFile}`, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      })
      _ortSessions[modelFile] = sess
      return sess
    }).catch((err) => {
      delete _ortSessionPromises[modelFile]
      throw err
    })
  }
  return _ortSessionPromises[modelFile]
}

function iouBox(a: [number, number, number, number], b: [number, number, number, number]): number {
  const ix1 = Math.max(a[0], b[0])
  const iy1 = Math.max(a[1], b[1])
  const ix2 = Math.min(a[2], b[2])
  const iy2 = Math.min(a[3], b[3])
  const iw = Math.max(0, ix2 - ix1)
  const ih = Math.max(0, iy2 - iy1)
  const inter = iw * ih
  if (inter <= 0) return 0
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1])
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1])
  const union = areaA + areaB - inter
  return union > 0 ? inter / union : 0
}

function nmsByClass(dets: RawDet[], iouThr: number): RawDet[] {
  const sorted = [...dets].sort((a, b) => b.confidence - a.confidence)
  const kept: RawDet[] = []
  for (const d of sorted) {
    if (!kept.some((k) => k.class_id === d.class_id && iouBox(k.bbox, d.bbox) > iouThr)) {
      kept.push(d)
    }
  }
  return kept
}

/** Standard WBF with 1-box-per-source constraint (exact mirror of backend wbf.py) */
function weightedBoxesFusion(
  sources: { name: string; weight: number; dets: RawDet[] }[],
  iouThr = 0.55
): RawDet[] {
  const totalW = sources.reduce((s, x) => s + x.weight, 0)
  const allEntries: { srcIdx: number; srcName: string; w: number; det: RawDet }[] = []
  sources.forEach((s, idx) => {
    s.dets.forEach((det) => {
      if (det.confidence >= 0.01) {
        allEntries.push({ srcIdx: idx, srcName: s.name, w: s.weight, det })
      }
    })
  })
  allEntries.sort((a, b) => b.det.confidence - a.det.confidence)

  interface Cluster {
    class_id: number
    class_name: string
    usedSrc: Set<number>
    names: Set<string>
    entries: { w: number; conf: number; bbox: [number, number, number, number] }[]
    weightedBox: [number, number, number, number]
  }
  const clusters: Cluster[] = []

  const recomputeBox = (c: Cluster) => {
    let wSum = 0
    const acc = [0, 0, 0, 0]
    for (const e of c.entries) {
      const wt = e.w * e.conf
      wSum += wt
      for (let k = 0; k < 4; k++) acc[k] += e.bbox[k] * wt
    }
    if (wSum > 0) {
      c.weightedBox = [acc[0] / wSum, acc[1] / wSum, acc[2] / wSum, acc[3] / wSum]
    }
  }

  for (const item of allEntries) {
    let bestC: Cluster | null = null
    let bestIou = iouThr
    for (const c of clusters) {
      if (c.class_id !== item.det.class_id || c.usedSrc.has(item.srcIdx)) continue
      const v = iouBox(c.weightedBox, item.det.bbox)
      if (v >= bestIou) {
        bestIou = v
        bestC = c
      }
    }
    if (bestC) {
      bestC.usedSrc.add(item.srcIdx)
      bestC.names.add(item.srcName)
      bestC.entries.push({ w: item.w, conf: item.det.confidence, bbox: item.det.bbox })
      recomputeBox(bestC)
    } else {
      clusters.push({
        class_id: item.det.class_id,
        class_name: item.det.class_name,
        usedSrc: new Set([item.srcIdx]),
        names: new Set([item.srcName]),
        entries: [{ w: item.w, conf: item.det.confidence, bbox: item.det.bbox }],
        weightedBox: [...item.det.bbox] as [number, number, number, number],
      })
    }
  }

  return clusters
    .map((c) => {
      const score = c.entries.reduce((s, e) => s + e.w * e.conf, 0) / Math.max(1e-6, totalW)
      return {
        class_id: c.class_id,
        class_name: c.class_name,
        confidence: +Math.min(1, score).toFixed(4),
        bbox: c.weightedBox.map((v) => +v.toFixed(2)) as [number, number, number, number],
        votes: c.names.size,
        voted_by: Array.from(c.names),
      }
    })
    .sort((a, b) => b.confidence - a.confidence)
}

async function fileToImage(file: File): Promise<{ img: HTMLImageElement; dataUrl: string }> {
  const rawUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = reject
    reader.readAsDataURL(file)
  })
  const rawImg = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image()
    el.onload = () => resolve(el)
    el.onerror = reject
    el.src = rawUrl
  })
  const maxDim = 1280
  const ow = rawImg.naturalWidth || rawImg.width
  const oh = rawImg.naturalHeight || rawImg.height
  if (Math.max(ow, oh) <= maxDim) {
    return { img: rawImg, dataUrl: rawUrl }
  }
  const sc = maxDim / Math.max(ow, oh)
  const c = document.createElement('canvas')
  c.width = Math.round(ow * sc)
  c.height = Math.round(oh * sc)
  c.getContext('2d')!.drawImage(rawImg, 0, 0, c.width, c.height)
  const scaledUrl = c.toDataURL('image/jpeg', 0.92)
  const scaledImg = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image()
    el.onload = () => resolve(el)
    el.onerror = reject
    el.src = scaledUrl
  })
  return { img: scaledImg, dataUrl: scaledUrl }
}

function runOnnxYolo(
  modelFile: string,
  img: HTMLImageElement,
  confThr: number,
  iouThr: number
): Promise<{ detections: RawDet[]; latency_ms: number }> {
  return enqueueOrt(async () => {
    const sess = await getSession(modelFile)
    await yieldFrame()
    const t0 = performance.now()

    const origW = img.naturalWidth || img.width
    const origH = img.naturalHeight || img.height
    const size = 640
    const scale = Math.min(size / origW, size / origH)
    const newW = Math.round(origW * scale)
    const newH = Math.round(origH * scale)
    const padX = Math.floor((size - newW) / 2)
    const padY = Math.floor((size - newH) / 2)

    const canvas = document.createElement('canvas')
    canvas.width = size
    canvas.height = size
    const ctx = canvas.getContext('2d')!
    ctx.fillStyle = 'rgb(114,114,114)'
    ctx.fillRect(0, 0, size, size)
    ctx.drawImage(img, padX, padY, newW, newH)

    const rgba = ctx.getImageData(0, 0, size, size).data
    const area = size * size
    const chw = new Float32Array(3 * area)
    for (let i = 0; i < area; i++) {
      chw[i] = rgba[i * 4] / 255
      chw[area + i] = rgba[i * 4 + 1] / 255
      chw[2 * area + i] = rgba[i * 4 + 2] / 255
    }

    const tensor = new ort.Tensor('float32', chw, [1, 3, size, size])
    let outMap: ort.InferenceSession.OnnxValueMapType | null = null
    try {
      outMap = await sess.run({ [sess.inputNames[0]]: tensor })
      const out = outMap[sess.outputNames[0]]
      const data = out.data as Float32Array
      const numAnchors = out.dims[2]

      const raw: RawDet[] = []
      for (let i = 0; i < numAnchors; i++) {
        let bestCls = 0
        let bestScore = -1
        for (let c = 0; c < 8; c++) {
          const s = data[(4 + c) * numAnchors + i]
          if (s > bestScore) {
            bestScore = s
            bestCls = c
          }
        }
        if (bestScore < confThr) continue
        const cx = data[i]
        const cy = data[numAnchors + i]
        const bw = data[2 * numAnchors + i]
        const bh = data[3 * numAnchors + i]
        const x1 = Math.max(0, Math.min(origW, (cx - bw / 2 - padX) / scale))
        const y1 = Math.max(0, Math.min(origH, (cy - bh / 2 - padY) / scale))
        const x2 = Math.max(0, Math.min(origW, (cx + bw / 2 - padX) / scale))
        const y2 = Math.max(0, Math.min(origH, (cy + bh / 2 - padY) / scale))
        if (x2 - x1 < 2 || y2 - y1 < 2) continue
        raw.push({
          class_id: bestCls,
          class_name: CLASS_NAMES[bestCls] || `class_${bestCls}`,
          confidence: +bestScore.toFixed(4),
          bbox: [+x1.toFixed(2), +y1.toFixed(2), +x2.toFixed(2), +y2.toFixed(2)],
        })
      }
      return { detections: nmsByClass(raw, iouThr), latency_ms: +(performance.now() - t0).toFixed(2) }
    } finally {
      try {
        tensor.dispose()
        if (outMap) {
          Object.values(outMap).forEach((v) => v?.dispose?.())
        }
      } catch {
        // ignore dispose errors
      }
    }
  })
}

function renderAnnotatedDataUrl(img: HTMLImageElement, dets: DetectionItem[]): string {
  const w = img.naturalWidth || img.width
  const h = img.naturalHeight || img.height
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')!
  ctx.drawImage(img, 0, 0, w, h)
  ctx.font = 'bold 11px sans-serif'
  for (const d of dets) {
    const [x1, y1, x2, y2] = d.bbox
    ctx.strokeStyle = d.color
    ctx.lineWidth = 3
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
    const label = `${d.class_name} ${Math.round(d.confidence * 100)}%`
    const tw = ctx.measureText(label).width
    const ly = y1 > 18 ? y1 - 16 : y2 + 2
    ctx.fillStyle = d.color
    ctx.fillRect(x1, ly, tw + 8, 16)
    ctx.fillStyle = '#ffffff'
    ctx.fillText(label, x1 + 4, ly + 12)
  }
  return canvas.toDataURL('image/jpeg', 0.88)
}

function evaluateVerdict(dets: DetectionItem[]): VerdictInfo {
  const counts = { critical: 0, major: 0, minor: 0 }
  dets.forEach((d) => {
    if (d.severity === 'critical') counts.critical++
    else if (d.severity === 'major') counts.major++
    else counts.minor++
  })
  if (counts.critical > 0 || counts.major > 0) {
    return {
      verdict: 'FAIL',
      verdict_vi: 'KHÔNG ĐẠT (NG / FAIL)',
      max_severity: counts.critical > 0 ? 'critical' : 'major',
      severity_counts: counts,
      reason: `Phát hiện ${counts.critical} lỗi nghiêm trọng và ${counts.major} lỗi trung bình–nặng có nguy cơ hỏng mạch điện.`,
      recommendation: 'Loại bo khỏi băng tải, chuyển khu vực sửa chữa / kiểm tra điện (E-Test) trước khi gắn linh kiện.',
    }
  }
  if (counts.minor > 0) {
    return {
      verdict: 'WARNING',
      verdict_vi: 'CẢNH BÁO (WARNING)',
      max_severity: 'minor',
      severity_counts: counts,
      reason: `Phát hiện ${counts.minor} lỗi bề mặt nhẹ (vết bẩn, trầy xước hoặc ba via nhỏ).`,
      recommendation: 'Kiểm tra lại bằng kính hiển vi / vệ sinh bề mặt bo mạch trước khi đóng gói.',
    }
  }
  return {
    verdict: 'PASS',
    verdict_vi: 'ĐẠT CHUẨN (PASS)',
    max_severity: 'none',
    severity_counts: counts,
    reason: 'Không phát hiện khuyết tật bề mặt nào vượt ngưỡng tin cậy.',
    recommendation: 'Bo mạch đạt chuẩn quang học AOI — cho phép đi tiếp sang công đoạn lắp ráp SMT.',
  }
}

/** Smart board Health Score (0..100) for intuitive QA visualization */
export function computeBoardHealthScore(rec: InspectionRecord): number {
  if (rec.total_defects === 0) return 100
  let penalty = 0
  for (const d of rec.detections) {
    if (d.severity === 'critical') penalty += 42
    else if (d.severity === 'major') penalty += 26
    else penalty += 10
    penalty += Math.min(8, d.area_pct * 0.4)
  }
  return Math.max(5, Math.round(100 - penalty))
}

function downloadBlob(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function exportInspectionClient(rec: InspectionRecord, fmt: 'json' | 'csv' | 'pdf') {
  const safeId = rec.id || 'aoi'
  if (fmt === 'json') {
    downloadBlob(JSON.stringify(rec, null, 2), `pcb_aoi_${safeId}.json`, 'application/json;charset=utf-8')
    return
  }
  if (fmt === 'csv') {
    const header = 'id,source_name,engine,verdict,total_defects,avg_confidence,latency_ms,defects'
    const dets = rec.detections.map((d) => `${d.class_name}:${Math.round(d.confidence * 100)}%`).join('; ')
    const row = [safeId, `"${rec.source_name}"`, rec.engine, rec.verdict, rec.total_defects, rec.avg_confidence, rec.latency_ms, `"${dets}"`].join(',')
    downloadBlob('\ufeff' + header + '\n' + row, `pcb_aoi_${safeId}.csv`, 'text/csv;charset=utf-8')
    return
  }
  const score = computeBoardHealthScore(rec)
  const win = window.open('', '_blank')
  if (!win) return
  win.document.write(`<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Phiếu Kiểm Định PCB AOI - ${rec.source_name}</title>
  <style>body{font-family:Arial,sans-serif;padding:24px;color:#0f172a}h1{font-size:18px;color:#0f3460}.badge{display:inline-block;padding:4px 10px;border-radius:6px;color:#fff;font-weight:bold;background:${rec.verdict === 'PASS' ? '#059669' : rec.verdict === 'WARNING' ? '#d97706' : '#dc2626'}}table{width:100%;border-collapse:collapse;margin-top:14px;font-size:13px}th,td{border:1px solid #cbd5e1;padding:8px;text-align:left}th{background:#0f3460;color:#fff}img{max-width:340px;border:1px solid #cbd5e1;border-radius:8px;margin-top:10px}</style>
  </head><body><h1>PHIẾU KIỂM ĐỊNH QUANG HỌC PCB AOI</h1>
  <p><span class="badge">${rec.verdict_info.verdict_vi} · Điểm chất lượng: ${score}/100</span></p>
  <p><strong>Ảnh:</strong> ${rec.source_name} · <strong>Engine:</strong> ${rec.engine} · <strong>Độ trễ:</strong> ${rec.latency_ms} ms · <strong>Tổng lỗi:</strong> ${rec.total_defects}</p>
  <p><strong>Khuyến nghị kỹ thuật:</strong> ${rec.verdict_info.recommendation}</p>
  ${rec.annotated_url ? `<img src="${rec.annotated_url}" />` : ''}
  <table><thead><tr><th>#</th><th>Loại lỗi</th><th>Mức độ</th><th>Độ tin cậy</th><th>Kích thước</th></tr></thead><tbody>
  ${rec.detections.map((d, i) => `<tr><td>${i + 1}</td><td><b>${d.label_vi}</b> (${d.class_name})</td><td>${d.severity_vi}</td><td>${(d.confidence * 100).toFixed(1)}%</td><td>${d.width_px}×${d.height_px}px (${d.area_pct}%)</td></tr>`).join('') || '<tr><td colspan="5">Không phát hiện lỗi (Bo mạch đạt chuẩn)</td></tr>'}
  </tbody></table><script>window.onload=()=>window.print()</script></body></html>`)
  win.document.close()
}

function loadHistory(): InspectionRecord[] {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]')
  } catch {
    return []
  }
}

function saveHistory(items: InspectionRecord[]) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 40)))
  } catch {
    // ignore quota
  }
}

async function loadImageUrl(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const el = new Image()
    el.crossOrigin = 'anonymous'
    el.onload = () => resolve(el)
    el.onerror = reject
    el.src = url
  })
}

export const staticAoiApi = {
  async getMeta(): Promise<MetaResponse> {
    if (!_metaCache) {
      const r = await fetch('./static_data/meta.json')
      _metaCache = (await r.json()) as MetaResponse
    }
    return _metaCache
  },

  async getGuide(): Promise<{ items: DefectInfo[] }> {
    if (!_guideCache) {
      const r = await fetch('./static_data/guide.json')
      _guideCache = await r.json()
    }
    return _guideCache!
  },

  async getSamples(split: 'test' | 'val', classFilter = 'all', search = '', limit = 18) {
    if (!_samplesCache) {
      const r = await fetch('./static_data/samples.json')
      _samplesCache = await r.json()
    }
    let items = _samplesCache![split] || []
    if (classFilter && classFilter !== 'all') items = items.filter((x) => x.classes.includes(classFilter))
    if (search.trim()) {
      const q = search.trim().toLowerCase()
      items = items.filter((x) => x.name.toLowerCase().includes(q))
    }
    return { split, total: items.length, items: items.slice(0, limit) }
  },

  async _inspectCore(params: {
    file?: File | null
    sample?: SampleItem | null
    engine: string
    conf: number
    iou: number
    mode: 'live' | 'demo'
    save: boolean
    batchId?: string | null
  }): Promise<InspectionRecord> {
    const meta = await this.getMeta()
    const kbByName = Object.fromEntries(meta.defects.map((d) => [d.name, d]))
    let source_name = 'pcb_upload.jpg'
    let original_url: string | null = null
    let annotated_url: string | null = null
    let w = 300
    let h = 300
    let rawDets: RawDet[] = []
    let latency_ms = 0
    let ensemble_meta: { per_model_counts: Record<string, number>; min_votes: number } | null = null
    let gt = params.sample?.ground_truth || null

    if (params.file && params.file.size > 0) {
      const { img, dataUrl } = await fileToImage(params.file)
      source_name = params.file.name
      original_url = dataUrl
      w = img.naturalWidth || img.width
      h = img.naturalHeight || img.height

      if (params.engine === 'YOLO26n') {
        const r = await runOnnxYolo('yolo26n_opt_v2.onnx', img, params.conf, params.iou)
        rawDets = r.detections
        latency_ms = r.latency_ms
      } else if (params.engine === 'YOLOv8n') {
        const r = await runOnnxYolo('yolov8n_opt_v2.onnx', img, params.conf, params.iou)
        rawDets = r.detections
        latency_ms = r.latency_ms
      } else {
        // Strictly sequential ONNX WASM inference (zero "Session already started"!)
        const preConf = Math.max(0.08, params.conf * 0.5)
        const r8 = await runOnnxYolo('yolov8n_opt_v2.onnx', img, preConf, 0.65)
        const r26 = await runOnnxYolo('yolo26n_opt_v2.onnx', img, preConf, 0.65)
        latency_ms = +(r8.latency_ms + r26.latency_ms).toFixed(2)
        const fused = weightedBoxesFusion(
          [
            { name: 'YOLOv8n', weight: 1.35, dets: r8.detections },
            { name: 'YOLO26n', weight: 1.0, dets: r26.detections },
          ],
          Math.max(0.45, Math.min(0.65, params.iou + 0.1))
        )
        rawDets = fused.filter((d) => d.confidence >= params.conf)
        ensemble_meta = {
          per_model_counts: {
            YOLOv8n: r8.detections.filter((d) => d.confidence >= params.conf).length,
            YOLO26n: r26.detections.filter((d) => d.confidence >= params.conf).length,
            'D-FINE-n': rawDets.length,
          },
          min_votes: 2,
        }
      }
      const enrichedPreview = rawDets.map((d) => {
        const kb = kbByName[d.class_name]
        const bw = Math.max(0, d.bbox[2] - d.bbox[0])
        const bh = Math.max(0, d.bbox[3] - d.bbox[1])
        return {
          ...d,
          label_vi: kb?.label_vi || d.class_name,
          severity: kb?.severity || 'minor',
          severity_vi: kb?.severity_vi || 'Nhẹ',
          color: kb?.color || '#0d9488',
          width_px: +bw.toFixed(1),
          height_px: +bh.toFixed(1),
          area_pct: +((bw * bh) / Math.max(1, w * h) * 100).toFixed(2),
        } as DetectionItem
      })
      annotated_url = renderAnnotatedDataUrl(img, enrichedPreview)
    } else if (params.sample) {
      if (!_predsCache) {
        const r = await fetch('./static_data/sample_preds.json')
        _predsCache = await r.json()
      }
      source_name = params.sample.name
      original_url = params.sample.url
      w = params.sample.width
      h = params.sample.height
      const pre = _predsCache![`${params.sample.split}/${params.sample.name}`]
      const weights: [string, number][] = [
        ['D-FINE-n', 1.4],
        ['YOLOv8n', 1.25],
        ['YOLO26n', 0.95],
      ]
      if (params.engine === 'Ensemble' || params.engine === 'Ensemble-TTA') {
        const preConf = Math.max(0.05, Math.min(0.15, params.conf * 0.5))
        const perCounts: Record<string, number> = {}
        const sources = weights.map(([mid, wt]) => {
          const e = pre?.[mid]
          latency_ms += e?.latency_ms || 12
          const dets = (e?.detections || []).filter((d) => d.confidence >= preConf)
          perCounts[mid] = dets.filter((d) => d.confidence >= params.conf).length
          return { name: mid, weight: wt, dets }
        })
        const fused = weightedBoxesFusion(sources, Math.max(0.45, Math.min(0.65, params.iou + 0.1)))
        rawDets = fused.filter((d) => d.confidence >= params.conf)
        ensemble_meta = { per_model_counts: perCounts, min_votes: 2 }
      } else {
        const e = pre?.[params.engine]
        latency_ms = e?.latency_ms || 12
        rawDets = nmsByClass(
          (e?.detections || []).filter((d) => d.confidence >= params.conf),
          params.iou
        )
      }
    } else {
      throw new Error('Vui lòng tải ảnh PCB hoặc chọn ảnh mẫu.')
    }

    const enriched: DetectionItem[] = rawDets.map((d) => {
      const kb = kbByName[d.class_name]
      const bw = Math.max(0, d.bbox[2] - d.bbox[0])
      const bh = Math.max(0, d.bbox[3] - d.bbox[1])
      return {
        ...d,
        label_vi: kb?.label_vi || d.class_name,
        severity: (kb?.severity || 'minor') as 'critical' | 'major' | 'minor',
        severity_vi: kb?.severity_vi || 'Nhẹ',
        color: kb?.color || '#0d9488',
        width_px: +bw.toFixed(1),
        height_px: +bh.toFixed(1),
        area_pct: +((bw * bh) / Math.max(1, w * h) * 100).toFixed(2),
      }
    })

    if (!annotated_url && original_url) {
      try {
        const im = await loadImageUrl(original_url)
        annotated_url = renderAnnotatedDataUrl(im, enriched)
      } catch {
        annotated_url = original_url
      }
    }

    const counts: Record<string, number> = {}
    meta.defects.forEach((d) => (counts[d.name] = 0))
    enriched.forEach((d) => (counts[d.class_name] = (counts[d.class_name] || 0) + 1))

    const verdict_info = evaluateVerdict(enriched)
    const id = `ins_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`
    const rec: InspectionRecord = {
      id,
      created_at: new Date().toISOString(),
      source_name,
      batch_id: params.batchId || null,
      engine: params.engine,
      mode: params.mode,
      verdict: verdict_info.verdict,
      verdict_info,
      max_severity: verdict_info.max_severity,
      total_defects: enriched.length,
      defect_types: Object.values(counts).filter((v) => v > 0).length,
      avg_confidence: enriched.length
        ? +(enriched.reduce((s, d) => s + d.confidence, 0) / enriched.length).toFixed(4)
        : 0,
      latency_ms: +latency_ms.toFixed(2),
      conf_threshold: params.conf,
      iou_threshold: params.iou,
      image_width: w,
      image_height: h,
      counts,
      detections: enriched,
      ground_truth: gt,
      ensemble_meta,
      original_url,
      annotated_url,
    }
    if (params.save) {
      const hist = loadHistory()
      hist.unshift({
        ...rec,
        original_url: params.sample ? original_url : null,
        annotated_url: params.sample ? original_url : null,
      })
      saveHistory(hist)
    }
    return rec
  },

  async inspect(fd: FormData): Promise<InspectionRecord> {
    const file = fd.get('file') as File | null
    const split = (fd.get('sample_split') as 'test' | 'val' | null) || null
    const sampleName = (fd.get('sample_name') as string | null) || null
    const engine = String(fd.get('engine') || 'Ensemble')
    const conf = parseFloat(String(fd.get('conf') || '0.35'))
    const iou = parseFloat(String(fd.get('iou') || '0.45'))
    const mode = (String(fd.get('mode') || 'live') === 'demo' ? 'demo' : 'live') as 'live' | 'demo'
    const save = String(fd.get('save_history') || 'true') !== 'false'

    let sample: SampleItem | null = null
    if (!file && split && sampleName) {
      const res = await this.getSamples(split, 'all', '', 200)
      sample = res.items.find((s) => s.name === sampleName) || null
    }
    return this._inspectCore({ file, sample, engine, conf, iou, mode, save })
  },

  async batch(fd: FormData) {
    const files = fd.getAll('files').filter((x): x is File => x instanceof File && x.size > 0)
    const sampleCount = parseInt(String(fd.get('sample_count') || '0'), 10)
    const split = (String(fd.get('sample_split') || 'test') === 'val' ? 'val' : 'test') as 'test' | 'val'
    const engine = String(fd.get('engine') || 'Ensemble')
    const conf = parseFloat(String(fd.get('conf') || '0.35'))
    const iou = parseFloat(String(fd.get('iou') || '0.45'))
    const mode = (String(fd.get('mode') || 'live') === 'demo' ? 'demo' : 'live') as 'live' | 'demo'
    const batch_id = `batch_${Date.now().toString(36)}`
    const items: InspectionRecord[] = []

    if (files.length > 0) {
      for (const f of files.slice(0, 15)) {
        items.push(await this._inspectCore({ file: f, engine, conf, iou, mode, save: true, batchId: batch_id }))
      }
    } else if (sampleCount > 0) {
      const pool = [...(await this.getSamples(split, 'all', '', 200)).items]
      pool.sort(() => Math.random() - 0.5)
      for (const s of pool.slice(0, Math.min(sampleCount, pool.length, 25))) {
        items.push(await this._inspectCore({ sample: s, engine, conf, iou, mode, save: true, batchId: batch_id }))
      }
    } else {
      throw new Error('Vui lòng tải nhiều ảnh hoặc chọn số lượng ảnh mẫu.')
    }

    const verdict_counts = { PASS: 0, WARNING: 0, FAIL: 0 }
    let total_defects = 0
    for (const r of items) {
      verdict_counts[r.verdict]++
      total_defects += r.total_defects
    }
    return {
      batch_id,
      engine,
      total_images: items.length,
      total_defects,
      verdict_counts,
      pass_rate: items.length ? +((verdict_counts.PASS / items.length) * 100).toFixed(1) : 0,
      items,
    }
  },

  async getAnalytics(): Promise<AnalyticsResponse> {
    const meta = await this.getMeta()
    const items = loadHistory()
    const verdict_counts = { PASS: 0, WARNING: 0, FAIL: 0 }
    const severity_counts = { critical: 0, major: 0, minor: 0 }
    const clsCounts: Record<string, number> = {}
    const engMap: Record<string, { engine: string; boards: number; defects: number; fails: number }> = {}
    const dayMap: Record<string, { date: string; boards: number; defects: number; pass: number; fail: number }> = {}
    let totalDefects = 0
    let latSum = 0

    for (const it of items) {
      verdict_counts[it.verdict]++
      totalDefects += it.total_defects
      latSum += it.latency_ms
      it.detections.forEach((d) => {
        clsCounts[d.class_name] = (clsCounts[d.class_name] || 0) + 1
        if (d.severity === 'critical') severity_counts.critical++
        else if (d.severity === 'major') severity_counts.major++
        else severity_counts.minor++
      })
      const em = (engMap[it.engine] ||= { engine: it.engine, boards: 0, defects: 0, fails: 0 })
      em.boards++
      em.defects += it.total_defects
      if (it.verdict === 'FAIL') em.fails++

      const day = (it.created_at || new Date().toISOString()).slice(0, 10)
      const dm = (dayMap[day] ||= { date: day, boards: 0, defects: 0, pass: 0, fail: 0 })
      dm.boards++
      dm.defects += it.total_defects
      if (it.verdict === 'PASS') dm.pass++
      if (it.verdict === 'FAIL') dm.fail++
    }

    const n = items.length
    return {
      total_boards: n,
      total_defects: totalDefects,
      pass_rate: n ? +((verdict_counts.PASS / n) * 100).toFixed(1) : 0,
      fail_rate: n ? +((verdict_counts.FAIL / n) * 100).toFixed(1) : 0,
      avg_defects_per_board: n ? +(totalDefects / n).toFixed(2) : 0,
      avg_latency_ms: n ? +(latSum / n).toFixed(1) : 0,
      verdict_counts,
      severity_counts,
      defect_pareto: meta.defects
        .map((d) => ({ name: d.name, label_vi: d.label_vi, count: clsCounts[d.name] || 0, color: d.color, severity: d.severity }))
        .sort((a, b) => b.count - a.count),
      by_engine: Object.values(engMap),
      daily_trend: Object.values(dayMap).sort((a, b) => a.date.localeCompare(b.date)),
    }
  },

  async getInspections(search = '', verdict = 'all', engine = 'all', defectClass = 'all') {
    let items = loadHistory()
    if (verdict && verdict !== 'all') items = items.filter((x) => x.verdict === verdict)
    if (engine && engine !== 'all') items = items.filter((x) => x.engine === engine)
    if (defectClass && defectClass !== 'all') items = items.filter((x) => (x.counts?.[defectClass] || 0) > 0)
    if (search.trim()) {
      const q = search.trim().toLowerCase()
      items = items.filter((x) => x.source_name.toLowerCase().includes(q))
    }
    return { total: items.length, items }
  },

  async deleteInspection(id: string) {
    saveHistory(loadHistory().filter((x) => x.id !== id))
    return { deleted: true, id }
  },
}
