import { useEffect, useRef } from "react";

const still = () =>
  typeof IntersectionObserver === "undefined" ||
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/**
 * Lets every `[data-reveal]` element rise in the first time it is scrolled into view. Nothing is
 * hidden beforehand, and whatever is already on screen when it appears is left alone.
 */
export function useScrollReveal() {
  useEffect(() => {
    if (still()) return;
    const waiting = new WeakSet<Element>();
    const view = new IntersectionObserver((entries) => {
      let order = 0;
      for (const { target, isIntersecting } of entries) {
        if (!isIntersecting) {
          waiting.add(target);
          continue;
        }
        view.unobserve(target);
        if (!waiting.delete(target)) continue;
        target.animate(
          [{ opacity: 0, translate: "0 2.25rem" }, { opacity: 1, translate: "0 0" }],
          {
            duration: 700,
            delay: 70 * order++,
            easing: "cubic-bezier(0.2, 0.8, 0.2, 1)",
            fill: "backwards",
          },
        );
      }
    });
    const seen = new WeakSet<Element>();
    const collect = () => {
      for (const el of document.querySelectorAll("[data-reveal]")) {
        if (seen.has(el)) continue;
        seen.add(el);
        view.observe(el);
      }
    };
    collect();
    const added = new MutationObserver(collect);
    added.observe(document.body, { childList: true, subtree: true });
    return () => {
      added.disconnect();
      view.disconnect();
    };
  }, []);
}

/** Counts the number at the start of `text` up from zero, once, when it is scrolled into view. */
export function useCountUp(text: string) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const el = ref.current;
    const match = /^([\d,]*\.?\d+)(.*)$/.exec(text);
    if (!el || !match || still()) return;
    const [, digits = "", rest = ""] = match;
    const target = Number(digits.replaceAll(",", ""));
    const places = digits.split(".")[1]?.length ?? 0;
    const format = new Intl.NumberFormat("en-US", {
      minimumFractionDigits: places,
      maximumFractionDigits: places,
      useGrouping: digits.includes(","),
    });
    let frame = 0;
    const view = new IntersectionObserver(
      ([entry]) => {
        if (!entry?.isIntersecting) return;
        view.disconnect();
        const start = performance.now();
        const step = (now: number) => {
          const t = Math.min(1, Math.max(0, (now - start) / 1400));
          el.textContent = t === 1 ? text : format.format(target * (1 - (1 - t) ** 4)) + rest;
          if (t < 1) frame = requestAnimationFrame(step);
        };
        frame = requestAnimationFrame(step);
      },
      { threshold: 0.6 },
    );
    view.observe(el);
    return () => {
      view.disconnect();
      cancelAnimationFrame(frame);
      el.textContent = text;
    };
  }, [text]);
  return ref;
}
