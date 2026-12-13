import type { ModelCard } from "../api/client";

/** A model keeps its colour on every page, whatever else is on screen. */
const COLORS: Record<string, string> = {
  segformer_b0: "var(--color-model-1)",
  deeplabv3plus: "var(--color-model-2)",
  "comma10k-segnet": "var(--color-model-3)",
};

export const modelColor = (id: string) => COLORS[id] ?? "var(--color-soft)";

const TITLES: Record<string, string> = {
  segformer_b0: "SegFormer-B0",
  deeplabv3plus: "DeepLabV3+",
  segformer_b0_small: "SegFormer-B0 (trial)",
  "comma10k-segnet": "comma.ai U-Net",
};

export const modelTitle = (id: string) => TITLES[id] ?? id;

/** The two fully trained models, which are the ones worth comparing. */
export const MAIN_MODELS = ["segformer_b0", "deeplabv3plus"];

export const isMain = (m: ModelCard) => MAIN_MODELS.includes(m.id);

export const seriesFor = (id: string) => ({ id, label: modelTitle(id), color: modelColor(id) });
