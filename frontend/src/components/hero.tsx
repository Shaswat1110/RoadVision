import { Film, ImageUp, Pause, Play } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ButtonLink } from "./ui";

const LAYER = "hero-media absolute inset-0 size-full object-cover";

/** A real dashcam clip and SegFormer-B0's output for it, split by a line the visitor drags. */
export function Hero({ title }: { title: string }) {
  const [split, setSplit] = useState(52);
  const [playing, setPlaying] = useState(
    () => !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches,
  );
  const photo = useRef<HTMLVideoElement>(null);
  const prediction = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    for (const video of [photo.current, prediction.current]) {
      if (!video) continue;
      if (playing) video.play()?.catch(() => setPlaying(false));
      else video.pause();
    }
  }, [playing]);

  // Two video elements drift apart over time; keep the prediction on the photo's frame.
  const sync = () => {
    const a = photo.current;
    const b = prediction.current;
    if (a && b && Math.abs(a.currentTime - b.currentTime) > 0.06) b.currentTime = a.currentTime;
  };

  return (
    <header className="relative flex h-[max(34rem,100svh)] max-h-[70rem] flex-col justify-end overflow-hidden bg-black">
      <video
        ref={photo}
        className={LAYER}
        src="/hero-clip.mp4"
        poster="/hero-clip.jpg"
        muted
        loop
        playsInline
        aria-hidden
        onTimeUpdate={sync}
      />
      <video
        ref={prediction}
        className={LAYER}
        style={{ clipPath: `inset(0 0 0 ${split}%)` }}
        src="/hero-clip-prediction.mp4"
        poster="/hero-clip-prediction.jpg"
        muted
        loop
        playsInline
        aria-hidden
      />
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 bg-linear-to-b from-black/65 via-transparent via-40% to-black/90"
      />
      <div
        aria-hidden
        className="pointer-events-none absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white/90"
        style={{ left: `${split}%` }}
      />
      <input
        type="range"
        min={0}
        max={100}
        value={split}
        aria-label="Drag to compare the dashcam clip with the model's prediction"
        onChange={(e) => setSplit(Number(e.target.value))}
        className="peer absolute inset-0 size-full cursor-ew-resize touch-pan-y opacity-0"
      />
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 rounded-sm outline-2 -outline-offset-4 outline-transparent peer-focus-visible:outline-white"
      />
      <div className="hero-copy pointer-events-none relative flex flex-wrap items-end justify-between gap-7 px-5 pb-8 sm:px-8 sm:pb-10">
        <div>
          <h1 className="max-w-[13ch] text-[clamp(2.25rem,5.6vw,4.9rem)] leading-none font-semibold tracking-[-0.035em]">
            {title}
          </h1>
          <p className="mt-4 max-w-[46ch] text-base text-ink/85 sm:text-[1.0625rem]">
            This is my model running on a real dashcam clip. Drag across it to see the road as it
            sees it.
          </p>
        </div>
        <div className="pointer-events-auto flex flex-wrap items-center gap-2.5 [&>a]:min-h-12">
          <ButtonLink to="/image" variant="primary">
            <ImageUp aria-hidden size={17} />
            Try a photo
          </ButtonLink>
          <ButtonLink to="/video">
            <Film aria-hidden size={17} />
            Try a video
          </ButtonLink>
          <button
            type="button"
            onClick={() => setPlaying(!playing)}
            aria-label={playing ? "Pause background video" : "Play background video"}
            className="flex size-12 items-center justify-center rounded-full border border-line-strong bg-raised/80 transition-colors duration-200 hover:border-faint"
          >
            {playing ? <Pause aria-hidden size={17} /> : <Play aria-hidden size={17} />}
          </button>
        </div>
      </div>
    </header>
  );
}
