export type ModelId = 'YOLO26n' | 'YOLOv8n' | 'YOLOv8s' | 'D-FINE-n'

export const MODEL_ORDER: ModelId[] = ['YOLO26n', 'YOLOv8n', 'YOLOv8s', 'D-FINE-n']

export const MODEL_COLORS: Record<ModelId, string> = {
  YOLO26n: '#06b6d4',
  YOLOv8n: '#8b5cf6',
  YOLOv8s: '#ec4899',
  'D-FINE-n': '#f59e0b',
}

export interface PcbClass {
  id: number
  name: string
  label_vi: string
  color: string
}

export interface Detection {
  class_id: number
  class_name: string
  confidence: number
  bbox: [number, number, number, number]
}

export interface GroundTruthBox {
  class_id: number
  class_name: string
  bbox: [number, number, number, number]
}

export interface ModelSummary {
  total_detections: number
  defect_types: number
  avg_confidence: number
  max_confidence: number
  image_width: number
  image_height: number
  counts: Record<string, number>
}

export interface ModelInferenceResult {
  model_id: ModelId
  mode: 'live' | 'demo'
  device: string
  latency_ms: number
  fps: number
  detections: Detection[]
  summary: ModelSummary
  error: string | null
}

export interface GtMatchEval {
  tp: number
  fp: number
  fn: number
  precision: number | null
  recall: number | null
  f1: number | null
  avg_iou: number | null
}

export interface ConsensusBox {
  class_id: number
  class_name: string
  avg_confidence: number
  bbox: [number, number, number, number]
  vote_count: number
  total_models: number
  models: string[]
}

export interface ComparisonSummary {
  fastest_model: ModelId | null
  most_confident_model: ModelId | null
  most_detections_model: ModelId | null
  best_f1_model: ModelId | null
  avg_pairwise_agreement: number
  agreement: {
    matrix: Record<string, Record<string, number>>
    avg_pairwise_agreement: number
    consensus_boxes: ConsensusBox[]
    full_agreement_count: number
    majority_agreement_count: number
    total_unique_boxes: number
  }
  gt_eval: Record<ModelId, GtMatchEval> | null
}

export interface ComparisonRecord {
  id: string | null
  created_at: string | null
  source_name: string
  source_type: string
  split_name: string | null
  mode: 'live' | 'demo'
  conf_threshold: number
  iou_threshold: number
  imgsz: number
  image_width: number
  image_height: number
  original_image_url: string | null
  models: Record<ModelId, ModelInferenceResult>
  summary: ComparisonSummary
  ground_truth: GroundTruthBox[] | null
}

export interface PerClassMetric {
  class_id: number
  class_name: string
  label_vi: string
  gt_count: number
  ap50: number
  ap50_95: number
  ap75: number
}

export interface BenchmarkModelMetrics {
  model_id: ModelId
  split: string
  weights_file: string
  weights_size_mb: number
  n_parameters: number
  num_images: number
  num_gt_boxes: number
  latency_ms_mean: number
  latency_ms_p95: number
  fps: number
  map50: number
  map50_95: number
  map75: number
  map_small: number
  map_medium: number
  map_large: number
  ar1: number
  ar10: number
  ar100: number
  metrics_conf_025: {
    conf_thresh: number
    tp: number
    fp: number
    fn: number
    precision: number
    recall: number
    f1: number
  }
  metrics_best_f1: {
    conf_thresh: number
    tp: number
    fp: number
    fn: number
    precision: number
    recall: number
    f1: number
  }
  per_class: PerClassMetric[]
}

export interface UnifiedBenchmark {
  generated_at: string
  protocol: string
  device: string
  gpu_name: string
  torch_version: string
  dataset: string
  splits: Record<string, Record<ModelId, BenchmarkModelMetrics>>
  ensemble_wbf?: Record<string, BenchmarkModelMetrics>
  ensemble_updated_at?: string
}

export interface TrainingHistoryRow {
  epoch: number
  time_s?: number | null
  precision?: number | null
  recall?: number | null
  f1?: number | null
  map50?: number | null
  map50_95?: number | null
  map75?: number | null
  ar100?: number | null
  train_loss?: number | null
  train_box_loss?: number | null
  train_cls_loss?: number | null
  val_loss?: number | null
  lr?: number | null
}

export interface ModelTrainingInfo {
  available: boolean
  model: ModelId
  epochs_completed?: number
  max_epoch?: number
  target_epochs?: number
  status?: string
  training_time_s?: number | null
  n_parameters?: number | null
  weights_size_mb?: number | null
  weights_exists?: boolean
  best_epoch?: number
  best_map50_95?: number
  best_map50?: number
  best_map50_epoch?: number
  latest?: TrainingHistoryRow
  history: TrainingHistoryRow[]
  error?: string
}

export interface ModelSpec {
  id: ModelId
  name: string
  short_name: string
  family: string
  architecture: string
  framework: string
  accent_color: string
  accent_bg: string
  default_imgsz: number
  target_epochs: number
  description: string
  weights_exists: boolean
}

export interface ArtifactItem {
  key: string
  label: string
  split: string
  url: string
}

export interface OverviewData {
  dataset: {
    name: string
    num_classes: number
    classes: PcbClass[]
    resolution: string
    splits: { train: number; val: number; test: number }
  }
  runtime: {
    device: string
    gpu_name: string | null
    cuda_available: boolean
    torch_version: string
    models: Record<ModelId, { loaded: boolean; weights_exists: boolean; error: string | null; device: string }>
  }
  models: ModelSpec[]
  training: Record<ModelId, ModelTrainingInfo>
  benchmark: UnifiedBenchmark | null
  artifacts: Record<ModelId, ArtifactItem[]>
  stats: {
    saved_comparisons: number
    legacy_inspections: number
  }
  pcb_app_url?: string
}

export interface SampleItem {
  image_id: number
  name: string
  file_name: string
  split: 'test' | 'val'
  width: number
  height: number
  gt_count: number
  classes: string[]
  ground_truth: GroundTruthBox[]
  url: string
}
