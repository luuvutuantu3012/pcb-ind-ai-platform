export interface DefectInfo {
  id: number
  name: string
  label_vi: string
  severity: 'critical' | 'major' | 'minor'
  severity_vi: string
  color: string
  description: string
  visual_signs: string[]
  distinguish_from: string
  root_causes: string[]
  action: string
  examples?: {
    name: string
    split: string
    url: string
    width: number
    height: number
    boxes: { class_id: number; class_name: string; bbox: [number, number, number, number] }[]
  }[]
}

export interface EngineOption {
  id: 'Ensemble' | 'Ensemble-TTA' | 'YOLO26n' | 'YOLOv8n' | 'YOLOv8s' | 'D-FINE-n'
  name: string
  badge: string
  desc: string
}

export interface DetectionItem {
  class_id: number
  class_name: string
  label_vi: string
  severity: 'critical' | 'major' | 'minor'
  severity_vi: string
  color: string
  confidence: number
  bbox: [number, number, number, number]
  width_px: number
  height_px: number
  area_pct: number
  votes?: number
  voted_by?: string[]
}

export interface VerdictInfo {
  verdict: 'PASS' | 'WARNING' | 'FAIL'
  verdict_vi: string
  max_severity: string
  severity_counts: { critical: number; major: number; minor: number }
  reason: string
  recommendation: string
}

export interface InspectionRecord {
  id: string | null
  created_at: string | null
  source_name: string
  batch_id: string | null
  engine: string
  mode: 'live' | 'demo'
  verdict: 'PASS' | 'WARNING' | 'FAIL'
  verdict_info: VerdictInfo
  max_severity: string
  total_defects: number
  defect_types: number
  avg_confidence: number
  latency_ms: number
  conf_threshold: number
  iou_threshold: number
  image_width: number
  image_height: number
  counts: Record<string, number>
  detections: DetectionItem[]
  ground_truth?: { class_id: number; class_name: string; bbox: [number, number, number, number] }[] | null
  ensemble_meta?: { per_model_counts: Record<string, number>; min_votes: number } | null
  original_url: string | null
  annotated_url: string | null
}

export interface MetaResponse {
  defects: DefectInfo[]
  engines: EngineOption[]
  runtime: {
    device: string
    gpu_name: string | null
    cuda_available: boolean
    torch_version: string
  }
  compare_app_url: string
}

export interface SampleItem {
  name: string
  split: 'test' | 'val'
  width: number
  height: number
  gt_count: number
  classes: string[]
  ground_truth: { class_id: number; class_name: string; bbox: [number, number, number, number] }[]
  url: string
}

export interface AnalyticsResponse {
  total_boards: number
  total_defects: number
  pass_rate: number
  fail_rate: number
  avg_defects_per_board: number
  avg_latency_ms: number
  verdict_counts: { PASS: number; WARNING: number; FAIL: number }
  severity_counts: { critical: number; major: number; minor: number }
  defect_pareto: { name: string; label_vi: string; count: number; color: string; severity: string }[]
  by_engine: { engine: string; boards: number; defects: number; fails: number }[]
  daily_trend: { date: string; boards: number; defects: number; pass: number; fail: number }[]
}
