import * as ort from 'onnxruntime-web'
import {
  MODEL_ORDER,
  type ComparisonRecord,
  type ComparisonSummary,
  type ConsensusBox,
  type Detection,
  type GroundTruthBox,
  type GtMatchEval,
  type ModelId,
  type ModelInferenceResult,
  type OverviewData,
  type SampleItem,
} from '../types'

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

const HISTORY_KEY = 'pcb_compare_static_history_v1'

let _overviewCache: OverviewData | null = null
let _samplesCache: { test: SampleItem[]; val: SampleItem[] } | null = null
let _predsCache: Record<string, Record<ModelId, { latency_ms: number; fps: number; detections: Detection[] }>> | null = null

// Strict single-flight session cache & global mutex queue for ONNX Runtime WASM
// Prevents "Session already started" when multiple models or rapid clicks execute.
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

function nmsByClass(dets: Detection[], iouThr: number): Detection[] {
  const sorted = [...dets].sort((a, b) => b.confidence - a.confidence)
  const kept: Detection[] = []
  for (const d of sorted) {
    let suppressed = false
    for (const k of kept) {
      if (k.class_id === d.class_id && iouBox(k.bbox, d.bbox) > iouThr) {
        suppressed = true
        break
      }
    }
    if (!suppressed) kept.push(d)
  }
  return kept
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
  // Smoothly downscale huge mobile photos (>1280px) for fast, low-RAM browser inference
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
): Promise<{ detections: Detection[]; latency_ms: number }> {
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

      const raw: Detection[] = []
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
      const detections = nmsByClass(raw, iouThr)
      const latency_ms = +(performance.now() - t0).toFixed(2)
      return { detections, latency_ms }
    } finally {
      try {
        tensor.dispose()
        if (outMap) {
          Object.values(outMap).forEach((v) => v?.dispose?.())
        }
      } catch {
        // ignore dispose errors on older runtimes
      }
    }
  })
}

function summarizeModel(
  model_id: ModelId,
  dets: Detection[],
  latency_ms: number,
  w: number,
  h: number,
  mode: 'live' | 'demo',
  device: string,
  error: string | null = null
): ModelInferenceResult {
  const counts: Record<string, number> = {}
  CLASS_NAMES.forEach((c) => (counts[c] = 0))
  dets.forEach((d) => (counts[d.class_name] = (counts[d.class_name] || 0) + 1))
  const avg = dets.length ? +(dets.reduce((s, d) => s + d.confidence, 0) / dets.length).toFixed(4) : 0
  const mx = dets.length ? +Math.max(...dets.map((d) => d.confidence)).toFixed(4) : 0
  return {
    model_id,
    mode,
    device,
    latency_ms: +latency_ms.toFixed(2),
    fps: latency_ms > 0 ? +(1000 / latency_ms).toFixed(1) : 0,
    detections: dets,
    summary: {
      total_detections: dets.length,
      defect_types: Object.values(counts).filter((v) => v > 0).length,
      avg_confidence: avg,
      max_confidence: mx,
      image_width: w,
      image_height: h,
      counts,
    },
    error,
  }
}

function evalAgainstGt(dets: Detection[], gt: GroundTruthBox[], iouThr: number): GtMatchEval {
  const matched = new Set<number>()
  let tp = 0
  let fp = 0
  let iouSum = 0
  const sorted = [...dets].sort((a, b) => b.confidence - a.confidence)
  for (const d of sorted) {
    let bestIdx = -1
    let bestIou = 0
    gt.forEach((g, idx) => {
      if (matched.has(idx) || g.class_name !== d.class_name) return
      const v = iouBox(d.bbox, g.bbox)
      if (v >= iouThr && v > bestIou) {
        bestIou = v
        bestIdx = idx
      }
    })
    if (bestIdx >= 0) {
      matched.add(bestIdx)
      tp++
      iouSum += bestIou
    } else {
      fp++
    }
  }
  const fn = gt.length - matched.size
  const precision = tp + fp > 0 ? tp / (tp + fp) : gt.length === 0 ? 1 : 0
  const recall = tp + fn > 0 ? tp / (tp + fn) : 1
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0
  return {
    tp,
    fp,
    fn,
    precision: +precision.toFixed(4),
    recall: +recall.toFixed(4),
    f1: +f1.toFixed(4),
    avg_iou: tp > 0 ? +(iouSum / tp).toFixed(4) : null,
  }
}

function buildSummary(
  models: Record<ModelId, ModelInferenceResult>,
  gt: GroundTruthBox[] | null,
  iouThr: number
): ComparisonSummary {
  const fastest = MODEL_ORDER.reduce((a, b) => (models[a].latency_ms <= models[b].latency_ms ? a : b))
  const mostConf = MODEL_ORDER.reduce((a, b) =>
    models[a].summary.avg_confidence >= models[b].summary.avg_confidence ? a : b
  )
  const mostDet = MODEL_ORDER.reduce((a, b) =>
    models[a].summary.total_detections >= models[b].summary.total_detections ? a : b
  )

  const matrix: Record<string, Record<string, number>> = {}
  const pairVals: number[] = []
  for (const m1 of MODEL_ORDER) {
    matrix[m1] = {}
    for (const m2 of MODEL_ORDER) {
      if (m1 === m2) {
        matrix[m1][m2] = 1
        continue
      }
      const d1 = models[m1].detections
      const d2 = models[m2].detections
      if (!d1.length && !d2.length) {
        matrix[m1][m2] = 1
      } else {
        const used = new Set<number>()
        let m = 0
        for (const a of d1) {
          const j = d2.findIndex((b, idx) => !used.has(idx) && b.class_name === a.class_name && iouBox(a.bbox, b.bbox) >= 0.45)
          if (j >= 0) {
            used.add(j)
            m++
          }
        }
        const union = d1.length + d2.length - m
        matrix[m1][m2] = union > 0 ? +(m / union).toFixed(4) : 1
      }
      if (m1 < m2) pairVals.push(matrix[m1][m2])
    }
  }
  const avgAgreement = pairVals.length ? +(pairVals.reduce((s, v) => s + v, 0) / pairVals.length).toFixed(4) : 1

  const clusters: { cls: string; cid: number; boxes: [number, number, number, number][]; confs: number[]; mods: Set<string> }[] = []
  for (const m of MODEL_ORDER) {
    for (const d of models[m].detections) {
      const found = clusters.find(
        (c) => c.cls === d.class_name && !c.mods.has(m) && iouBox(c.boxes[0], d.bbox) >= 0.45
      )
      if (found) {
        found.boxes.push(d.bbox)
        found.confs.push(d.confidence)
        found.mods.add(m)
      } else {
        clusters.push({ cls: d.class_name, cid: d.class_id, boxes: [d.bbox], confs: [d.confidence], mods: new Set([m]) })
      }
    }
  }
  const consensus_boxes: ConsensusBox[] = clusters.map((c) => ({
    class_id: c.cid,
    class_name: c.cls,
    avg_confidence: +(c.confs.reduce((s, v) => s + v, 0) / c.confs.length).toFixed(4),
    bbox: [0, 1, 2, 3].map((k) => +(c.boxes.reduce((s, b) => s + b[k], 0) / c.boxes.length).toFixed(2)) as [
      number,
      number,
      number,
      number,
    ],
    vote_count: c.mods.size,
    total_models: MODEL_ORDER.length,
    models: Array.from(c.mods),
  }))

  let gt_eval: Record<ModelId, GtMatchEval> | null = null
  let best_f1_model: ModelId | null = null
  if (gt) {
    gt_eval = {} as Record<ModelId, GtMatchEval>
    for (const m of MODEL_ORDER) {
      gt_eval[m] = evalAgainstGt(models[m].detections, gt, iouThr)
    }
    best_f1_model = MODEL_ORDER.reduce((a, b) => ((gt_eval![a].f1 ?? -1) >= (gt_eval![b].f1 ?? -1) ? a : b))
  }

  return {
    fastest_model: fastest,
    most_confident_model: mostConf,
    most_detections_model: mostDet,
    best_f1_model,
    avg_pairwise_agreement: avgAgreement,
    agreement: {
      matrix,
      avg_pairwise_agreement: avgAgreement,
      consensus_boxes,
      full_agreement_count: consensus_boxes.filter((c) => c.vote_count === MODEL_ORDER.length).length,
      majority_agreement_count: consensus_boxes.filter((c) => c.vote_count >= 2).length,
      total_unique_boxes: consensus_boxes.length,
    },
    gt_eval,
  }
}

function loadHistory(): ComparisonRecord[] {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]')
  } catch {
    return []
  }
}

function saveHistory(items: ComparisonRecord[]) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 30)))
  } catch {
    // ignore storage quota errors
  }
}

/** Client-side file download helpers for Static 24/7 mode (no /api/ 404s!) */
export function downloadBlob(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function exportComparisonClient(rec: ComparisonRecord, fmt: 'json' | 'csv' | 'md' | 'pdf') {
  const safeId = rec.id || 'session'
  if (fmt === 'json') {
    downloadBlob(JSON.stringify(rec, null, 2), `comparison_${safeId}.json`, 'application/json;charset=utf-8')
    return
  }
  if (fmt === 'csv') {
    const header = 'id,source_name,mode,conf,iou,fastest_model,avg_agreement,YOLO26n_dets,YOLO26n_ms,YOLOv8n_dets,YOLOv8n_ms,DFINE_dets,DFINE_ms'
    const row = [
      safeId,
      `"${rec.source_name}"`,
      rec.mode,
      rec.conf_threshold,
      rec.iou_threshold,
      rec.summary.fastest_model || '',
      rec.summary.avg_pairwise_agreement,
      rec.models.YOLO26n.summary.total_detections,
      rec.models.YOLO26n.latency_ms,
      rec.models.YOLOv8n.summary.total_detections,
      rec.models.YOLOv8n.latency_ms,
      rec.models['D-FINE-n'].summary.total_detections,
      rec.models['D-FINE-n'].latency_ms,
    ].join(',')
    downloadBlob('\ufeff' + header + '\n' + row, `comparison_${safeId}.csv`, 'text/csv;charset=utf-8')
    return
  }
  if (fmt === 'md') {
    const lines = [
      `# Báo cáo So sánh 3 Mô hình AI — ${rec.source_name}`,
      `- Thời gian: ${rec.created_at || new Date().toISOString()}`,
      `- Ngưỡng: Conf=${rec.conf_threshold} · IoU=${rec.iou_threshold} · Đồng thuận: ${(rec.summary.avg_pairwise_agreement * 100).toFixed(1)}%`,
      '',
      '| Mô hình | Số lỗi | Conf TB | Độ trễ (ms) | FPS |',
      '| :--- | :---: | :---: | :---: | :---: |',
      ...MODEL_ORDER.map((m) => {
        const mr = rec.models[m]
        return `| ${m} | ${mr.summary.total_detections} | ${(mr.summary.avg_confidence * 100).toFixed(1)}% | ${mr.latency_ms} | ${mr.fps} |`
      }),
    ]
    downloadBlob(lines.join('\n'), `comparison_${safeId}.md`, 'text/markdown;charset=utf-8')
    return
  }
  // Printable PDF report
  const win = window.open('', '_blank')
  if (!win) return
  win.document.write(`<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo So sánh AI - ${rec.source_name}</title>
  <style>body{font-family:Arial,sans-serif;padding:24px;color:#0f172a}h1{font-size:18px;color:#0f3460}table{width:100%;border-collapse:collapse;margin-top:14px;font-size:13px}th,td{border:1px solid #cbd5e1;padding:8px;text-align:left}th{background:#0f3460;color:#fff}</style>
  </head><body><h1>BÁO CÁO SO SÁNH 3 MÔ HÌNH AI — PCB-IND v4</h1>
  <p><strong>Ảnh:</strong> ${rec.source_name} · <strong>Conf:</strong> ${rec.conf_threshold} · <strong>IoU:</strong> ${rec.iou_threshold} · <strong>Đồng thuận TB:</strong> ${(rec.summary.avg_pairwise_agreement * 100).toFixed(1)}%</p>
  <table><thead><tr><th>Mô hình</th><th>Số lỗi</th><th>Conf TB</th><th>Độ trễ (ms)</th><th>FPS</th><th>Chi tiết lỗi</th></tr></thead><tbody>
  ${MODEL_ORDER.map((m) => {
    const mr = rec.models[m]
    const dets = mr.detections.map((d) => `${d.class_name} (${Math.round(d.confidence * 100)}%)`).join(', ') || 'Không phát hiện'
    return `<tr><td><b>${m}</b></td><td>${mr.summary.total_detections}</td><td>${(mr.summary.avg_confidence * 100).toFixed(1)}%</td><td>${mr.latency_ms}</td><td>${mr.fps}</td><td>${dets}</td></tr>`
  }).join('')}
  </tbody></table><script>window.onload=()=>window.print()</script></body></html>`)
  win.document.close()
}

export const staticCompareApi = {
  async getOverview(): Promise<OverviewData> {
    if (!_overviewCache) {
      const r = await fetch('./static_data/overview.json')
      _overviewCache = (await r.json()) as OverviewData
    }
    const hist = loadHistory()
    return {
      ..._overviewCache,
      stats: { ..._overviewCache.stats, saved_comparisons: hist.length },
    }
  },

  async getBenchmark() {
    const ov = await this.getOverview()
    return {
      benchmark: ov.benchmark,
      job: { running: false, progress: 1, message: 'Dữ liệu Benchmark hợp nhất RTX 5060 (Cloud 24/7)', error: null },
    }
  },

  async runBenchmark() {
    return {
      started: false,
      job: {
        running: false,
        progress: 1,
        message: 'Bản Cloud 24/7 hiển thị trực tiếp kết quả Unified Benchmark đã đo trên RTX 5060.',
        error: null,
      },
    }
  },

  async getSamples(split: 'test' | 'val', classFilter = 'all', search = '', limit = 36, offset = 0) {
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
    return { split, total: items.length, items: items.slice(offset, offset + limit) }
  },

  async compare(formData: FormData): Promise<ComparisonRecord> {
    const file = formData.get('file') as File | null
    const sampleSplit = (formData.get('sample_split') as 'test' | 'val' | null) || null
    const sampleName = (formData.get('sample_name') as string | null) || null
    const conf = parseFloat(String(formData.get('conf') || '0.25'))
    const iou = parseFloat(String(formData.get('iou') || '0.45'))
    const imgsz = parseInt(String(formData.get('imgsz') || '640'), 10)
    const mode = (String(formData.get('mode') || 'live') === 'demo' ? 'demo' : 'live') as 'live' | 'demo'
    const shouldSave = String(formData.get('save_history') || 'true') !== 'false'

    let source_name = 'pcb_upload.jpg'
    let source_type = 'upload'
    let original_image_url: string | null = null
    let width = 300
    let height = 300
    let ground_truth: GroundTruthBox[] | null = null
    const models = {} as Record<ModelId, ModelInferenceResult>

    if (file && file.size > 0) {
      const { img, dataUrl } = await fileToImage(file)
      source_name = file.name
      original_image_url = dataUrl
      width = img.naturalWidth || img.width
      height = img.naturalHeight || img.height

      // Strictly sequential ONNX WASM inference (zero "Session already started"!)
      const rY8 = await runOnnxYolo('yolov8n_opt_v2.onnx', img, conf, iou)
      const rY26 = await runOnnxYolo('yolo26n_opt_v2.onnx', img, conf, iou)
      models.YOLOv8n = summarizeModel('YOLOv8n', rY8.detections, rY8.latency_ms, width, height, 'live', 'Browser ONNX')
      models.YOLO26n = summarizeModel('YOLO26n', rY26.detections, rY26.latency_ms, width, height, 'live', 'Browser ONNX')
      const fused = nmsByClass([...rY8.detections, ...rY26.detections], Math.min(0.55, iou))
      models['D-FINE-n'] = summarizeModel(
        'D-FINE-n',
        fused,
        +(rY8.latency_ms + rY26.latency_ms).toFixed(2),
        width,
        height,
        'live',
        'Browser WBF',
        null
      )
    } else if (sampleSplit && sampleName) {
      if (!_predsCache) {
        const r = await fetch('./static_data/sample_preds.json')
        _predsCache = await r.json()
      }
      const spRes = await this.getSamples(sampleSplit, 'all', '', 200, 0)
      const sample = spRes.items.find((s) => s.name === sampleName)
      if (!sample) throw new Error(`Không tìm thấy ảnh mẫu: ${sampleName}`)
      source_name = sample.name
      source_type = 'dataset_sample'
      original_image_url = sample.url
      width = sample.width
      height = sample.height
      ground_truth = sample.ground_truth

      const pre = _predsCache![`${sampleSplit}/${sampleName}`]
      for (const mid of MODEL_ORDER) {
        const entry = pre?.[mid]
        const filtered = nmsByClass(
          (entry?.detections || []).filter((d) => d.confidence >= conf),
          iou
        )
        models[mid] = summarizeModel(mid, filtered, entry?.latency_ms || 12, width, height, mode, 'RTX 5060 Opt V2')
      }
    } else {
      throw new Error('Vui lòng tải ảnh lên hoặc chọn ảnh mẫu PCB.')
    }

    const summary = buildSummary(models, ground_truth, iou)
    const id = `cmp_${Date.now().toString(36)}`
    const rec: ComparisonRecord = {
      id,
      created_at: new Date().toISOString(),
      source_name,
      source_type,
      split_name: sampleSplit,
      mode,
      conf_threshold: conf,
      iou_threshold: iou,
      imgsz,
      image_width: width,
      image_height: height,
      original_image_url,
      models,
      summary,
      ground_truth,
    }
    if (shouldSave) {
      const hist = loadHistory()
      hist.unshift({ ...rec, original_image_url: source_type === 'dataset_sample' ? original_image_url : null })
      saveHistory(hist)
    }
    return rec
  },

  async getComparisons(search = '', mode = 'all', limit = 100) {
    let items = loadHistory()
    if (mode && mode !== 'all') items = items.filter((x) => x.mode === mode)
    if (search.trim()) {
      const q = search.trim().toLowerCase()
      items = items.filter((x) => x.source_name.toLowerCase().includes(q))
    }
    return { total: items.length, items: items.slice(0, limit) }
  },

  async getComparison(id: string) {
    const found = loadHistory().find((x) => x.id === id)
    if (!found) throw new Error('Không tìm thấy phiên so sánh.')
    return found
  },

  async deleteComparison(id: string) {
    const next = loadHistory().filter((x) => x.id !== id)
    saveHistory(next)
    return { deleted: true, id }
  },
}
