import { type ReactNode, useId, useLayoutEffect, useRef, useState } from "react";

/**
 * Small SVG and CSS charts. Each one takes plain rows, shows exact values on hover and focus, and
 * keeps its numbers readable as text, so no chart depends on colour or on a pointer alone.
 */

export interface Series {
  id: string;
  label: string;
  color: string;
}

export function Legend({ series }: { series: Series[] }) {
  if (series.length < 2) return null;
  return (
    <ul className="mb-3 flex flex-wrap gap-x-5 gap-y-1 text-sm text-soft">
      {series.map((s) => (
        <li key={s.id} className="flex items-center gap-2">
          <span aria-hidden className="size-2.5 rounded-full" style={{ background: s.color }} />
          {s.label}
        </li>
      ))}
    </ul>
  );
}

export interface BarRow {
  label: ReactNode;
  key: string;
  values: { series: Series; value: number | null; text: string; detail?: string }[];
}

/** Horizontal bars, always from zero. The value is printed next to each bar. */
export function Bars({ rows, max, legend = true }: { rows: BarRow[]; max: number; legend?: boolean }) {
  const series = rows[0]?.values.map((v) => v.series) ?? [];
  return (
    <div>
      {legend && <Legend series={series} />}
      <div className="grid grid-cols-[minmax(5rem,auto)_1fr] items-center gap-x-4 gap-y-3 text-sm">
        {rows.map((row) => (
          <div key={row.key} className="contents">
            <div className="text-soft">{row.label}</div>
            <div className="grid gap-[3px]">
              {row.values.map((v) => (
                <div key={v.series.id} className="flex items-center gap-2" title={v.detail}>
                  <span className="sr-only">{v.series.label}: </span>
                  <span className="relative h-3 flex-1" aria-hidden>
                    <span
                      className="absolute inset-y-0 left-0 min-w-px rounded-r"
                      style={{
                        width: `${(100 * (v.value ?? 0)) / max}%`,
                        background: v.series.color,
                      }}
                    />
                  </span>
                  <span className="num w-16 text-right">{v.text}</span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export interface IntervalRow {
  key: string;
  label: ReactNode;
  value: number;
  low: number;
  high: number;
  text: string;
  color?: string;
}

/** Point and 95% interval on a shared axis. With `zero`, a line marks "no difference". */
export function Intervals({
  rows,
  domain,
  zero,
  ends,
}: {
  rows: IntervalRow[];
  domain: [number, number];
  zero?: boolean;
  ends?: [string, string];
}) {
  const x = (v: number) => `${(100 * (v - domain[0])) / (domain[1] - domain[0])}%`;
  return (
    <div className="grid grid-cols-[minmax(5rem,auto)_1fr_auto] items-center gap-x-4 gap-y-1 text-sm">
      {rows.map((r) => (
        <div key={r.key} className="contents">
          <div className="text-soft">{r.label}</div>
          <svg aria-hidden className="h-7 w-full overflow-visible">
            {zero && (
              <line x1={x(0)} x2={x(0)} y1="-4" y2="32" stroke="var(--color-line-strong)" />
            )}
            <line
              x1={x(r.low)}
              x2={x(r.high)}
              y1="14"
              y2="14"
              stroke={r.color ?? "var(--color-soft)"}
              strokeWidth="2"
            />
            <circle cx={x(r.value)} cy="14" r="4.5" fill={r.color ?? "var(--color-ink)"} />
          </svg>
          <div className="num text-right whitespace-nowrap">{r.text}</div>
        </div>
      ))}
      {ends && (
        <>
          <span />
          <div className="flex justify-between gap-4 text-[0.8125rem] text-faint">
            <span>{ends[0]}</span>
            <span className="text-right">{ends[1]}</span>
          </div>
          <span />
        </>
      )}
    </div>
  );
}

const H = 260;
const M = { top: 14, right: 18, bottom: 42, left: 52 };

function ticks(min: number, max: number, count = 5): number[] {
  const raw = (max - min) / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw) ?? raw;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step / 1e6; v += step) out.push(v);
  return out;
}

interface Axis {
  label: string;
  domain: [number, number];
  format: (v: number) => string;
}

export interface PointSeries extends Series {
  points: { x: number; y: number; name?: string; error?: [number, number] }[];
}

/** Scatter, or a line chart with `line`. The same tooltip works with mouse, touch and keyboard. */
export function XYChart({
  title,
  series,
  x,
  y,
  line,
  labels,
}: {
  title: string;
  series: PointSeries[];
  x: Axis;
  y: Axis;
  line?: boolean;
  labels?: boolean;
}) {
  const id = useId();
  const [active, setActive] = useState<[number, number] | null>(null);
  // Drawn at the measured width, so text keeps its size on a phone and on a wide screen.
  const box = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(520);
  useLayoutEffect(() => {
    const el = box.current!;
    const measure = () => setW(Math.max(260, el.clientWidth));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  const px = (v: number) =>
    M.left + ((W - M.left - M.right) * (v - x.domain[0])) / (x.domain[1] - x.domain[0]);
  const py = (v: number) =>
    H - M.bottom - ((H - M.top - M.bottom) * (v - y.domain[0])) / (y.domain[1] - y.domain[0]);
  const s = active && series[active[0]];
  const p = s && s.points[active[1]];
  const all = series.flatMap((sr) => sr.points);
  /** A label goes to the left when another point sits close on the right. */
  const crowded = (q: PointSeries["points"][number]) =>
    all.some(
      (o) => o !== q && px(o.x) >= px(q.x) && px(o.x) - px(q.x) < 110 && Math.abs(py(o.y) - py(q.y)) < 24,
    );
  return (
    <figure>
      {!labels && <Legend series={series} />}
      <div className="relative" ref={box}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          height={H}
          role="group"
          aria-labelledby={id}
          className="w-full overflow-visible"
          onPointerLeave={() => setActive(null)}
        >
          <title id={id}>{title}</title>
          {ticks(...y.domain).map((v) => (
            <g key={v} aria-hidden>
              <line x1={M.left} x2={W - M.right} y1={py(v)} y2={py(v)} stroke="var(--color-line)" />
              <text x={M.left - 8} y={py(v) + 4} textAnchor="end" className="fill-faint text-xs">
                {y.format(v)}
              </text>
            </g>
          ))}
          {ticks(...x.domain).map((v) => (
            <text
              key={v}
              aria-hidden
              x={px(v)}
              y={H - M.bottom + 18}
              textAnchor="middle"
              className="fill-faint text-xs"
            >
              {x.format(v)}
            </text>
          ))}
          <text
            aria-hidden
            x={(M.left + W - M.right) / 2}
            y={H - 4}
            textAnchor="middle"
            className="fill-soft text-xs"
          >
            {x.label}
          </text>
          {series.map((sr, i) => (
            <g key={sr.id}>
              {line && (
                <polyline
                  aria-hidden
                  points={sr.points.map((q) => `${px(q.x)},${py(q.y)}`).join(" ")}
                  fill="none"
                  stroke={sr.color}
                  strokeWidth="2"
                  strokeLinejoin="round"
                />
              )}
              {sr.points.map((q, j) => {
                const on = active?.[0] === i && active[1] === j;
                const text = `${q.name ?? sr.label}: ${x.label} ${x.format(q.x)}, ${y.label} ${y.format(q.y)}`;
                return (
                  <g
                    key={j}
                    role="img"
                    aria-label={text}
                    tabIndex={0}
                    onPointerEnter={() => setActive([i, j])}
                    onPointerDown={() => setActive([i, j])}
                    onFocus={() => setActive([i, j])}
                    onBlur={() => setActive(null)}
                  >
                    <circle cx={px(q.x)} cy={py(q.y)} r="13" fill="transparent" />
                    <circle
                      cx={px(q.x)}
                      cy={py(q.y)}
                      r={on ? 6 : line ? 4 : 5.5}
                      fill={sr.color}
                      stroke="var(--color-panel)"
                      strokeWidth="2"
                    />
                    {q.error && (
                      <line
                        x1={px(q.x)}
                        x2={px(q.x)}
                        y1={py(q.error[0])}
                        y2={py(q.error[1])}
                        stroke={sr.color}
                        strokeWidth="2"
                      />
                    )}
                    {labels && (
                      <text
                        x={px(q.x) + (crowded(q) ? -11 : 11)}
                        y={py(q.y) + 4}
                        textAnchor={crowded(q) ? "end" : "start"}
                        className="fill-ink text-[13px]">
                        {q.name ?? sr.label}
                      </text>
                    )}
                  </g>
                );
              })}
            </g>
          ))}
        </svg>
        {s && p && (
          <div
            aria-hidden
            className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-full rounded-md border border-line-strong bg-raised px-3 py-2 text-[0.8125rem] whitespace-nowrap shadow-lg shadow-black/40"
            style={{
              left: `clamp(5.5rem, ${(100 * px(p.x)) / W}%, calc(100% - 5.5rem))`,
              top: `calc(${(100 * py(p.y)) / H}% - 12px)`,
            }}
          >
            <p className="font-medium">{p.name ?? s.label}</p>
            <p className="num text-soft">
              {x.label}: {x.format(p.x)}
            </p>
            <p className="num text-soft">
              {y.label}: {y.format(p.y)}
            </p>
          </div>
        )}
      </div>
      <p className="sr-only">Vertical axis: {y.label}.</p>
    </figure>
  );
}

/** One hue from the panel colour to light blue: more ink means a larger share. */
export const ramp = (t: number) => `color-mix(in oklab, #6aabf1 ${100 * t}%, var(--color-raised))`;

export function ConfusionTable({ matrix, names }: { matrix: number[][]; names: string[] }) {
  return (
    <div className="overflow-x-auto" role="region" aria-label="Confusion matrix" tabIndex={0}>
      <table className="w-full min-w-[34rem] border-separate border-spacing-[3px] text-sm">
        <caption className="mb-2 text-left text-[0.8125rem] text-faint">
          Rows are the true class, columns the predicted class. Each row adds up to 100%.
        </caption>
        <thead>
          <tr>
            <td />
            {names.map((n) => (
              <th key={n} scope="col" className="px-1 pb-1 font-normal text-soft">
                {n}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0);
            return (
              <tr key={names[i]}>
                <th scope="row" className="pr-2 text-right font-normal whitespace-nowrap text-soft">
                  {names[i]}
                </th>
                {row.map((n, j) => {
                  const share = total ? n / total : 0;
                  return (
                    <td
                      key={names[j]}
                      className="h-11 rounded text-center"
                      style={{
                        // Stops at a darker blue than `ramp`, so light text is readable on every cell.
                        background: `color-mix(in oklab, #2a63a3 ${100 * Math.sqrt(share)}%, var(--color-raised))`,
                      }}
                      title={`${n.toLocaleString("en")} pixels`}
                    >
                      {share > 0 && share < 0.001 ? "<0.1%" : `${(100 * share).toFixed(1)}%`}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** Where in the frame errors happen, at the aspect ratio of the camera. */
export function FrameHeatmap({
  cells,
  max,
  label,
}: {
  cells: number[][];
  max: number;
  label: string;
}) {
  const rows = cells.length;
  const columns = cells[0]?.length ?? 1;
  return (
    <svg
      role="img"
      aria-label={label}
      viewBox={`0 0 ${columns} ${rows}`}
      preserveAspectRatio="none"
      shapeRendering="crispEdges"
      className="aspect-[1164/874] w-full rounded"
    >
      {cells.flatMap((row, y) =>
        row.map((v, x) => (
          <rect
            key={`${x}-${y}`}
            x={x}
            y={y}
            width="1"
            height="1"
            style={{ fill: ramp(Math.min(1, v / max)) }}
          >
            <title>{`${(100 * v).toFixed(1)}% of pixels wrong`}</title>
          </rect>
        )),
      )}
    </svg>
  );
}

export function RampKey({ low, high }: { low: string; high: string }) {
  return (
    <div className="mt-3 flex items-center gap-3 text-[0.8125rem] text-faint">
      {low}
      <span
        aria-hidden
        className="h-2 w-40 rounded-sm"
        style={{
          background: `linear-gradient(in oklab to right, var(--color-raised), #6aabf1)`,
        }}
      />
      {high}
    </div>
  );
}
