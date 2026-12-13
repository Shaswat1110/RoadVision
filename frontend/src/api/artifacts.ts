/** Shapes of the JSON files written by the CLI. The API passes them through unchanged. */

export type ByClass<T> = Record<string, T>;
export type Interval = { value: number; ci95: [number, number] };

export interface Metrics {
  images: number;
  devices: number;
  miou: number;
  pixel_accuracy: number;
  per_class: ByClass<{ iou: number | null; support_pixels: number; predicted_pixels: number }>;
  confusion_matrix: number[][];
  bootstrap_95ci: { miou: [number, number]; per_class: ByClass<[number, number] | null> };
  calibration: {
    ece: number;
    bins: { pixels: number; mean_confidence: number | null; accuracy: number | null }[];
  };
  slices: Record<string, { definition: string; images: number; miou: number }>;
}

export interface Benchmark {
  latency: Record<"preprocess" | "forward" | "postprocess" | "total", {
    mean_ms: number;
    median_ms: number;
    p95_ms: number;
  }>;
  fps_end_to_end: number;
  precision: string;
  environment: { device_name: string };
}

export interface PairedComparison {
  a: string;
  b: string;
  split: "val" | "test";
  images: number;
  method: string;
  difference: Record<string, Interval>;
}

export interface OnnxReport {
  argmax_agreement: number;
  max_abs_logit_difference: number;
  cpu_forward_pytorch: { mean_ms: number };
  cpu_forward_onnxruntime: { mean_ms: number };
}

export interface ScaleRow {
  scale: number;
  input_size: string;
  miou: number;
  iou: ByClass<number | null>;
  change_from_native: Record<string, Interval> | null;
}

export interface ModelErrors {
  miou: number;
  per_class: Metrics["per_class"];
  confusion_matrix: number[][];
  boundary: { tolerances_px: number[] } & Record<
    "precision" | "recall" | "f1",
    ByClass<(number | null)[]>
  >;
  edge_distance: {
    label: string;
    error_share: number;
    pixel_share: number;
    error_rate: number | null;
  }[];
  uncertainty: {
    auroc: number;
    auroc_by_class: ByClass<number | null>;
    mean_entropy_wrong: ByClass<number | null>;
    mean_entropy_right: ByClass<number | null>;
    rejection: { rejected: number; error_rate: number; errors_caught: number }[];
  };
  lanes: {
    tolerance: { px: number; precision: number; recall: number; f1: number }[];
    by_width: {
      label: string;
      markings: number;
      pixel_share: number;
      found_share: number | null;
      pixel_recall: number | null;
    }[];
    by_row: {
      from_top: string;
      pixel_share: number;
      recall: number | null;
      precision: number | null;
    }[];
    missed_as: ByClass<number>;
    predicted_to_true_area: number;
  };
  heatmap: { rows: number; columns: number; classes: ByClass<number[][]> };
  input_scales: ScaleRow[];
}

interface Outcome {
  differ: number;
  accuracy_when_agree: number;
  only_a_right: number | null;
  only_b_right: number | null;
  neither_right: number | null;
}

export interface ErrorReport {
  images: number;
  devices: number;
  native_px_per_network_px: number;
  dataset_pixel_share: ByClass<number>;
  label_ceiling: { output_size: string; stride: number; miou: number; iou: ByClass<number> }[];
  disagreement:
    | ({ a: string; b: string; all: Outcome; by_true_class: ByClass<Outcome> } & Record<
        "a_errors_shared" | "b_errors_shared",
        number
      >)
    | null;
  models: Record<string, ModelErrors>;
}

interface RobustnessRow {
  miou: number;
  iou: ByClass<number | null>;
  change?: Record<string, Interval>;
}

export interface Robustness {
  note: string;
  images: number;
  devices: number;
  corruptions: Record<string, { levels: number[]; unit: string; description: string }>;
  models: Record<string, { clean: RobustnessRow; corrupted: Record<string, RobustnessRow[]> }>;
  first_minus_second:
    | ({ corruption: string; severity: number | null } & Interval)[]
    | null;
}

interface Timing {
  ms: number;
  peak_memory_mb: number;
}

export interface Profile {
  method: string;
  agreement_images: number;
  cold_start: Record<
    string,
    Record<string, { import_ms: number; load_ms: number; first_ms: number; warm_ms: number }>
  >;
  gpu: Record<
    string,
    {
      weights_mb: number;
      resolution: ({ scale: number; input_size: string } & Timing)[];
      precision: ({ precision: string; argmax_agreement_with_fp32: number } & Timing)[];
      batch: ({ batch_size: number; images_per_s: number } & Timing)[];
    }
  > | null;
  cpu: Record<string, { runtime: string; threads: number; forward_ms: number }[]>;
  cpu_threads_default: number;
  environment: { device_name: string };
}
