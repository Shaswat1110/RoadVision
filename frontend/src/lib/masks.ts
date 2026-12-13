import { useEffect, useState } from "react";
import type { ClassInfo } from "../api/client";

/** One byte per pixel: a class ID, or a 0-255 confidence/entropy value. */
export interface Layer {
  width: number;
  height: number;
  data: Uint8Array;
}

/** Reads the raw values out of a greyscale PNG. Colour conversion must stay off, or class IDs
 * 0-4 could be shifted by the display's colour profile. */
async function loadLayer(url: string, signal: AbortSignal): Promise<Layer> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`Could not load ${url}`);
  const bitmap = await createImageBitmap(await response.blob(), {
    colorSpaceConversion: "none",
    premultiplyAlpha: "none",
  });
  const { width, height } = bitmap;
  const canvas = new OffscreenCanvas(width, height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("This browser cannot draw to a canvas.");
  context.drawImage(bitmap, 0, 0);
  const rgba = context.getImageData(0, 0, width, height).data;
  const data = new Uint8Array(width * height);
  for (let i = 0; i < data.length; i++) data[i] = rgba[i * 4]!;
  return { width, height, data };
}

export function useLayer(url: string | undefined) {
  const [state, setState] = useState<{ url?: string; layer?: Layer; failed?: boolean }>({});
  useEffect(() => {
    if (!url) return;
    const controller = new AbortController();
    loadLayer(url, controller.signal)
      .then((layer) => setState({ url, layer }))
      .catch(() => {
        if (!controller.signal.aborted) setState({ url, failed: true });
      });
    return () => controller.abort();
  }, [url]);
  // A result for a previous URL is stale, so treat it as still loading.
  return state.url === url ? state : {};
}

type RGB = [number, number, number];
export const hexToRgb = (hex: string): RGB => [
  parseInt(hex.slice(1, 3), 16),
  parseInt(hex.slice(3, 5), 16),
  parseInt(hex.slice(5, 7), 16),
];

/** RGBA pixels for the overlay. The browser's own alpha blending does the mixing. */
export function paintClasses(
  ids: Uint8Array,
  classes: ClassInfo[],
  visible: ReadonlySet<number>,
  opacity: number,
): Uint8ClampedArray<ArrayBuffer> {
  const out = new Uint8ClampedArray(ids.length * 4);
  const table = classes.map((c) => [...hexToRgb(c.color), visible.has(c.id) ? opacity * 255 : 0]);
  for (let i = 0; i < ids.length; i++) {
    const color = table[ids[i]!];
    if (color) out.set(color, i * 4);
  }
  return out;
}

const DARK: RGB = [20, 24, 27];
const BLUE: RGB = [106, 171, 241];
const ORANGE: RGB = [255, 150, 84];

/** Confidence: brighter blue is more certain. It starts at 1/5, the lowest possible maximum. */
export function paintConfidence(values: Uint8Array, classCount: number) {
  return paintRamp(values, BLUE, (v) => (v / 255 - 1 / classCount) / (1 - 1 / classCount));
}

/** Uncertainty: brighter orange is less certain. */
export const paintUncertainty = (values: Uint8Array) => paintRamp(values, ORANGE, (v) => v / 255);

function paintRamp(values: Uint8Array, end: RGB, scale: (v: number) => number) {
  const table = new Uint8ClampedArray(256 * 4);
  for (let v = 0; v < 256; v++) {
    const t = Math.min(1, Math.max(0, scale(v)));
    for (let k = 0; k < 3; k++) table[v * 4 + k] = DARK[k]! + t * (end[k]! - DARK[k]!);
    table[v * 4 + 3] = 255;
  }
  const out = new Uint8ClampedArray(values.length * 4);
  for (let i = 0; i < values.length; i++) {
    const at = values[i]! * 4;
    out.set(table.subarray(at, at + 4), i * 4);
  }
  return out;
}

/** Pixels where two class maps differ, in orange; everything else is darkened. */
export function paintDifference(a: Uint8Array, b: Uint8Array) {
  const out = new Uint8ClampedArray(a.length * 4);
  for (let i = 0; i < a.length; i++) {
    if (a[i] === b[i]) out[i * 4 + 3] = 150;
    else out.set([255, 170, 0, 255], i * 4);
  }
  return out;
}
