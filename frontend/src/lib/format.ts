const LOCALE = "en";

const numbers = new Map<string, Intl.NumberFormat>();

export function num(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
  const key = String(digits);
  let format = numbers.get(key);
  if (!format) {
    format = new Intl.NumberFormat(LOCALE, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
    numbers.set(key, format);
  }
  return format.format(value);
}

export const score = (value: number | null | undefined) => num(value, 3);

export const signed = (value: number, digits = 3) =>
  `${value < 0 ? "\u2212" : "+"}${num(Math.abs(value), digits)}`;

export function percent(share: number | null | undefined, digits = 1): string {
  if (share === null || share === undefined) return "n/a";
  return `${num(share * 100, digits)}%`;
}

export const ms = (value: number | null | undefined) =>
  value === null || value === undefined
    ? "n/a"
    : `${num(value, value < 100 ? 1 : 0)}\u00a0ms`;

const dates = new Intl.DateTimeFormat(LOCALE, { dateStyle: "medium", timeStyle: "short" });
export const when = (iso: string) => dates.format(new Date(iso));

export const clock = (seconds: number) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

export const sizeLabel = (size: string) => size.replace("x", "\u00d7");

export const capital = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
