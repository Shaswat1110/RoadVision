import { useEffect } from "react";

/** A soft ripple from the point where a button or menu link is pressed. */
export function useRipple() {
  useEffect(() => {
    const press = (event: PointerEvent) => {
      if (!(event.target instanceof Element) || event.button !== 0) return;
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
      const control = event.target.closest<HTMLElement>("button, a");
      if (!control || control.matches(":disabled")) return;
      const host =
        control.querySelector<HTMLElement>("[data-ripple-host]") ??
        (control.classList.contains("overflow-hidden") ? control : null);
      if (!host) return;
      const box = host.getBoundingClientRect();
      const x = event.clientX - box.left;
      const y = event.clientY - box.top;
      const r = Math.hypot(Math.max(x, box.width - x), Math.max(y, box.height - y));
      const drop = document.createElement("span");
      drop.setAttribute("aria-hidden", "true");
      Object.assign(drop.style, {
        position: "absolute",
        left: `${x - r}px`,
        top: `${y - r}px`,
        width: `${2 * r}px`,
        height: `${2 * r}px`,
        borderRadius: "50%",
        background: "currentColor",
        pointerEvents: "none",
      });
      host.append(drop);
      drop.animate(
        [
          { scale: "0", opacity: 0.22 },
          { scale: "1", opacity: 0 },
        ],
        { duration: 600, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" },
      ).onfinish = () => drop.remove();
    };
    document.addEventListener("pointerdown", press);
    return () => document.removeEventListener("pointerdown", press);
  }, []);
}
