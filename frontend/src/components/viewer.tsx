import {
  type PointerEvent,
  type ReactNode,
  type Ref,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import type { ClassInfo } from "../api/client";
import { percent } from "../lib/format";
import type { Layer } from "../lib/masks";
import { Swatch, Toggle } from "./ui";

/**
 * Two layers of the same size with a draggable divider. The control is a full-size range input, so
 * dragging, tapping and arrow keys all come from the browser.
 */
export function Wipe({
  width,
  height,
  before,
  after,
  label,
  enabled = true,
  children,
  ...handlers
}: {
  width: number;
  height: number;
  before: ReactNode;
  after: ReactNode;
  label: string;
  enabled?: boolean;
  children?: ReactNode;
  onPointerMove?: (e: PointerEvent<HTMLDivElement>) => void;
  onPointerLeave?: () => void;
}) {
  const [position, setPosition] = useState(50);
  const at = enabled ? position : 0;
  return (
    <div
      className="relative overflow-hidden rounded-lg bg-black select-none has-[input:focus-visible]:outline-2 has-[input:focus-visible]:outline-offset-2 has-[input:focus-visible]:outline-ink"
      style={{ aspectRatio: `${width} / ${height}` }}
      {...handlers}
    >
      {before}
      <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${at}%)` }}>
        {after}
      </div>
      {enabled && (
        <>
          <div
            aria-hidden
            className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white shadow-[0_0_0_1px_rgb(0_0_0/0.35)]"
            style={{ left: `${at}%` }}
          >
            <span className="absolute top-1/2 left-1/2 flex h-9 w-6 -translate-1/2 items-center justify-center gap-[3px] rounded-md bg-white">
              <i className="h-4 w-0.5 bg-page/60" />
              <i className="h-4 w-0.5 bg-page/60" />
            </span>
          </div>
          <input
            type="range"
            min="0"
            max="100"
            step="0.5"
            value={position}
            onChange={(e) => setPosition(Number(e.target.value))}
            aria-label={label}
            aria-valuetext={`Divider at ${Math.round(position)}%`}
            className="absolute inset-0 size-full cursor-ew-resize touch-pan-y appearance-none opacity-0"
          />
        </>
      )}
      {children}
    </div>
  );
}

export interface CanvasHandle {
  canvas: () => HTMLCanvasElement | null;
}

/** Draws RGBA pixels. Scaling to the page is left to CSS. */
export function PixelCanvas({
  pixels,
  width,
  height,
  label,
  ref,
}: {
  pixels: Uint8ClampedArray<ArrayBuffer> | undefined;
  width: number;
  height: number;
  label: string;
  ref?: Ref<CanvasHandle>;
}) {
  const element = useRef<HTMLCanvasElement>(null);
  useImperativeHandle(ref, () => ({ canvas: () => element.current }));
  useEffect(() => {
    const context = element.current?.getContext("2d");
    if (context && pixels) context.putImageData(new ImageData(pixels, width, height), 0, 0);
  }, [pixels, width, height]);
  return (
    <canvas
      ref={element}
      width={width}
      height={height}
      role="img"
      aria-label={label}
      className="absolute inset-0 size-full"
    />
  );
}

export interface Hover {
  x: number;
  y: number;
  index: number;
}

/** Image pixel under the pointer. */
export function useHover(width: number, height: number) {
  const [hover, setHover] = useState<Hover | null>(null);
  return {
    hover,
    handlers: {
      onPointerMove: (e: PointerEvent<HTMLDivElement>) => {
        const box = e.currentTarget.getBoundingClientRect();
        const x = Math.floor(((e.clientX - box.left) / box.width) * width);
        const y = Math.floor(((e.clientY - box.top) / box.height) * height);
        const inside = x >= 0 && y >= 0 && x < width && y < height;
        setHover(inside ? { x, y, index: y * width + x } : null);
      },
      onPointerLeave: () => setHover(null),
    },
  };
}

export function PixelReadout({
  hover,
  ids,
  confidence,
  classes,
}: {
  hover: Hover | null;
  ids?: Layer;
  confidence?: Layer;
  classes: ClassInfo[];
}) {
  const found = hover && ids ? classes[ids.data[hover.index]!] : undefined;
  return (
    <p className="num mt-2 flex min-h-6 items-center gap-2 text-sm text-soft" aria-hidden>
      {hover && found ? (
        <>
          <Swatch color={found.color} />
          <span className="text-ink">{found.name}</span>
          {confidence && <span>{percent(confidence.data[hover.index]! / 255, 0)} confidence</span>}
          <span className="text-faint">
            x {hover.x}, y {hover.y}
          </span>
        </>
      ) : (
        <span className="text-faint">Point at the image to read a pixel.</span>
      )}
    </p>
  );
}

/** Class list that doubles as the visibility control and the pixel distribution. */
export function ClassShares({
  classes,
  share,
  visible,
  onToggle,
}: {
  classes: ClassInfo[];
  share: Record<string, number>;
  visible?: ReadonlySet<number>;
  onToggle?: (id: number) => void;
}) {
  return (
    <ul className="space-y-2.5">
      {classes.map((c) => {
        const name = (
          <span className="flex min-w-0 flex-1 items-center gap-2" title={c.description}>
            <Swatch color={c.color} />
            {c.name}
            <span className="num ml-auto text-soft">{percent(share[c.name])}</span>
          </span>
        );
        return (
          <li key={c.id}>
            {visible && onToggle ? (
              <Toggle checked={visible.has(c.id)} onChange={() => onToggle(c.id)}>
                {name}
              </Toggle>
            ) : (
              <div className="flex min-h-7 items-center text-sm">{name}</div>
            )}
            <div aria-hidden className="h-1 rounded bg-raised">
              <div
                className="h-full rounded bg-soft"
                style={{ width: `${100 * (share[c.name] ?? 0)}%` }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
}
