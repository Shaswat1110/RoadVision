import { type ComponentProps, type ReactNode, useEffect, useId } from "react";
import { Link, type LinkProps } from "react-router";
import { type Analysis, ApiError } from "../api/client";
import { capital } from "../lib/format";

const cx = (...parts: (string | false | undefined)[]) => parts.filter(Boolean).join(" ");

export function Page({
  title,
  lead,
  actions,
  children,
}: {
  title: string;
  lead?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}) {
  useEffect(() => {
    document.title = `${title} · RoadVision`;
  }, [title]);
  return (
    <div className="mx-auto max-w-[84rem] px-4 pt-6 pb-20 sm:px-8 sm:pt-9">
      <header className="mb-7 flex flex-wrap items-end justify-between gap-x-8 gap-y-4">
        <div className="max-w-[68ch] min-w-0">
          <h1 className="text-2xl font-semibold tracking-tight break-words sm:text-[1.75rem]">
            {title}
          </h1>
          {lead && <p className="mt-1.5 text-soft">{lead}</p>}
        </div>
        {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
      </header>
      {children}
    </div>
  );
}

export function Section({
  title,
  note,
  aside,
  children,
  className,
}: {
  title: string;
  note?: ReactNode;
  aside?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  const id = useId();
  return (
    <section aria-labelledby={id} className={cx("mt-10 first:mt-0", className)}>
      <div className="mb-4 flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
        <div className="max-w-[72ch]">
          <h2 id={id} className="text-lg font-semibold">
            {title}
          </h2>
          {note && <div className="mt-1 text-sm text-soft">{note}</div>}
        </div>
        {aside}
      </div>
      {children}
    </section>
  );
}

export function Panel({
  title,
  note,
  className,
  children,
}: {
  title?: string;
  note?: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={cx("min-w-0 rounded-lg border border-line bg-panel p-4 sm:p-5", className)}>
      {title && <h3 className="font-medium">{title}</h3>}
      {note && <div className="mt-0.5 max-w-[70ch] text-sm text-soft">{note}</div>}
      {(title || note) && <div className="h-4" />}
      {children}
    </div>
  );
}

const BUTTON = {
  base: "inline-flex min-h-10 items-center justify-center gap-2 rounded-md px-4 text-sm font-medium whitespace-nowrap transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-50",
  primary: "bg-ink text-page hover:bg-white",
  secondary: "border border-line-strong bg-raised text-ink hover:border-faint",
  danger: "border border-bad/50 text-bad hover:bg-bad/10",
};
type Variant = "primary" | "secondary" | "danger";

export function Button({
  variant = "secondary",
  className,
  ...props
}: ComponentProps<"button"> & { variant?: Variant }) {
  return <button type="button" className={cx(BUTTON.base, BUTTON[variant], className)} {...props} />;
}

export function ButtonLink({ variant = "secondary", ...props }: LinkProps & { variant?: Variant }) {
  return <Link className={cx(BUTTON.base, BUTTON[variant])} {...props} />;
}

export function Select({
  label,
  value,
  onChange,
  options,
  hint,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: { value: string; label: string; disabled?: boolean }[];
  hint?: ReactNode;
}) {
  const id = useId();
  return (
    <div className="min-w-0">
      <label htmlFor={id} className="label-caps mb-1.5 block">
        {label}
      </label>
      <select
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="h-10 w-full rounded-md border border-line-strong bg-raised px-3 text-sm text-ink hover:border-faint"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value} disabled={o.disabled}>
            {o.label}
          </option>
        ))}
      </select>
      {hint && <p className="mt-1.5 text-[0.8125rem] text-faint">{hint}</p>}
    </div>
  );
}

export function Slider({
  label,
  value,
  onChange,
  min,
  max,
  step,
  format,
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step: number;
  format: (value: number) => string;
}) {
  const id = useId();
  return (
    <div>
      <div className="flex justify-between">
        <label htmlFor={id} className="label-caps">
          {label}
        </label>
        <output htmlFor={id} className="num text-sm">
          {format(value)}
        </output>
      </div>
      <input
        id={id}
        type="range"
        className="slider"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={format(value)}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </div>
  );
}

export function Toggle({
  checked,
  onChange,
  children,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  children: ReactNode;
}) {
  return (
    <label className="flex min-h-8 cursor-pointer items-center gap-2.5 text-sm">
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="size-4 shrink-0 accent-ink"
      />
      {children}
    </label>
  );
}

/** A small set of exclusive choices. Real radio inputs, so arrow keys work. */
export function Segmented<T extends string>({
  label,
  value,
  onChange,
  options,
  hideLabel,
}: {
  label: string;
  value: T;
  onChange: (value: T) => void;
  options: { value: T; label: string }[];
  hideLabel?: boolean;
}) {
  const name = useId();
  return (
    <fieldset className="min-w-0">
      <legend className={hideLabel ? "sr-only" : "label-caps mb-1.5"}>{label}</legend>
      <div className="inline-flex max-w-full flex-wrap gap-0.5 rounded-md border border-line-strong bg-raised p-0.5">
        {options.map((o) => (
          <label
            key={o.value}
            className={cx(
              "flex min-h-8.5 cursor-pointer items-center rounded px-3 text-sm transition-colors duration-150 has-focus-visible:outline-2 has-focus-visible:outline-ink",
              o.value === value ? "bg-line-strong text-ink" : "text-soft hover:text-ink",
            )}
          >
            <input
              type="radio"
              name={name}
              value={o.value}
              checked={o.value === value}
              onChange={() => onChange(o.value)}
              className="sr-only"
            />
            {o.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

/** Page-level views kept in the URL, so each one can be linked to. */
export function ViewLinks({
  label,
  current,
  views,
}: {
  label: string;
  current: string;
  views: { id: string; label: string }[];
}) {
  return (
    <nav aria-label={label} className="mb-8 overflow-x-auto border-b border-line">
      <ul className="flex gap-6">
        {views.map((v) => (
          <li key={v.id}>
            <Link
              to={`?view=${v.id}`}
              aria-current={v.id === current ? "page" : undefined}
              className={cx(
                "-mb-px block border-b-2 py-2.5 text-sm whitespace-nowrap transition-colors duration-150 -outline-offset-2",
                v.id === current
                  ? "border-ink text-ink"
                  : "border-transparent text-soft hover:text-ink",
              )}
            >
              {v.label}
            </Link>
          </li>
        ))}
      </ul>
    </nav>
  );
}

const STATUS_COLOR: Record<Analysis["status"], string> = {
  queued: "bg-faint",
  running: "bg-warn",
  completed: "bg-good",
  failed: "bg-bad",
  cancelled: "bg-faint",
};

export function Status({ status }: { status: Analysis["status"] }) {
  return (
    <span className="inline-flex items-center gap-2 whitespace-nowrap">
      <span aria-hidden className={cx("size-2 rounded-full", STATUS_COLOR[status])} />
      {capital(status)}
    </span>
  );
}

/** Colour chip. The outline keeps the near-black road colour visible on dark surfaces. */
export function Swatch({ color }: { color: string }) {
  return (
    <span
      aria-hidden
      className="size-3 shrink-0 rounded-[3px] outline-1 -outline-offset-1 outline-white/35"
      style={{ background: color }}
    />
  );
}

export function Facts({ items }: { items: [label: string, value: ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2 text-sm">
      {items.map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-faint">{label}</dt>
          <dd className="num min-w-0 text-right break-words">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Notice({ error, action }: { error: unknown; action?: ReactNode }) {
  const known = error instanceof ApiError;
  return (
    <div role="alert" className="rounded-lg border border-bad/40 bg-bad/8 px-4 py-3 text-sm">
      <p className="break-words">
        {known ? error.message : "This page hit an unexpected problem. Reload to try again."}
      </p>
      {known && error.requestId && (
        <p className="mt-1 text-faint">Request ID for the server log: {error.requestId}</p>
      )}
      {action && <div className="mt-3">{action}</div>}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-line-strong px-6 py-12 text-center">
      <p className="font-medium">{title}</p>
      {children && <div className="mx-auto mt-1.5 max-w-[52ch] text-sm text-soft">{children}</div>}
    </div>
  );
}

export function Loading({ className = "h-64", label = "Loading…" }) {
  return (
    <div role="status" className={cx("animate-pulse rounded-lg bg-panel", className)}>
      <span className="sr-only">{label}</span>
    </div>
  );
}

/** Shows loading, error or data for one query, so pages only describe the data state. */
export function Loaded<T>({
  query,
  children,
  className,
}: {
  query: { data: T | undefined; error: unknown; isPending: boolean };
  children: (data: T) => ReactNode;
  className?: string;
}) {
  if (query.data !== undefined) return children(query.data);
  if (query.error) return <Notice error={query.error} />;
  return <Loading className={className} />;
}

export function TableWrap({ children, label }: { children: ReactNode; label: string }) {
  return (
    <div
      role="region"
      aria-label={label}
      tabIndex={0}
      className="relative overflow-x-auto rounded-lg border border-line bg-panel -outline-offset-2"
    >
      {children}
    </div>
  );
}

export const TH = "px-4 py-2.5 text-left text-[0.8125rem] font-medium whitespace-nowrap text-faint";
export const TD = "border-t border-line px-4 py-2.5 text-sm";
