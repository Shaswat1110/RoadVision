import { Pause, Play } from "lucide-react";
import { type RefObject, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router";
import { type Analysis, type ClassInfo, DEMO } from "../api/client";
import {
  isActive,
  useAnalysis,
  useCancelAnalysis,
  useCreateAnalysis,
  useEvaluation,
  useHistory,
  useSystem,
} from "../api/queries";
import {
  DEFAULT_RUN,
  Downloads,
  RunControls,
  RunFacts,
  type RunOptions,
  availableModels,
} from "../components/results";
import {
  Button,
  ButtonLink,
  Empty,
  Facts,
  Loaded,
  Notice,
  Page,
  Panel,
  Segmented,
  Slider,
  Status,
  Toggle,
} from "../components/ui";
import { Dropzone } from "../components/upload";
import { ClassShares, Wipe } from "../components/viewer";
import { clock, ms, num, percent, sizeLabel } from "../lib/format";
import { modelTitle } from "../lib/models";

export default function VideoPage() {
  const { id } = useParams();
  const analysis = useAnalysis(id);
  return (
    <Page
      title="Video analysis"
      lead={
        DEMO
          ? "A recorded run. To try your own dashcam clip, run the app locally."
          : "Run a model over a dashcam clip. You can leave this page while it works."
      }
      actions={id && !DEMO && <ButtonLink to="/video">New video</ButtonLink>}
    >
      {id ? (
        <Loaded query={analysis}>
          {(a) =>
            a.kind === "video" ? (
              <Job analysis={a} />
            ) : (
              <Empty title="This analysis is not a video result." />
            )
          }
        </Loaded>
      ) : DEMO ? (
        <DemoVideo />
      ) : (
        <NewVideo />
      )}
    </Page>
  );
}

function DemoVideo() {
  const videos = useHistory({ kind: "video", limit: 1 });
  return (
    <Loaded query={videos}>
      {({ items }) => (items[0] ? <Job analysis={items[0]} /> : <Empty title="No recorded video" />)}
    </Loaded>
  );
}

function NewVideo() {
  const navigate = useNavigate();
  const evaluation = useEvaluation();
  const system = useSystem();
  const create = useCreateAnalysis("video");
  const [run, setRun] = useState<RunOptions>(DEFAULT_RUN);
  const [file, setFile] = useState<File>();
  const [seconds, setSeconds] = useState(20);
  const [opacity, setOpacity] = useState(0.5);
  const [view, setView] = useState<"overlay" | "confidence">("overlay");
  const [legend, setLegend] = useState(true);
  const [metadata, setMetadata] = useState(true);
  const [sample, setSample] = useState<"idle" | "loading" | "missing">("idle");

  const loadSample = async () => {
    setSample("loading");
    const response = await fetch("/api/samples/video").catch(() => null);
    if (!response?.ok) return setSample("missing");
    setFile(new File([await response.blob()], "comma2k19_example.mp4", { type: "video/mp4" }));
    setSample("idle");
  };

  return (
    <Loaded query={evaluation}>
      {(data) => (
        <form
          className="grid items-start gap-5 xl:grid-cols-[1fr_22rem]"
          onSubmit={(e) => {
            e.preventDefault();
            if (!file) return;
            create.mutate(
              {
                ...run,
                model: run.model || availableModels(data)[0]?.id,
                video: file,
                max_seconds: seconds,
                opacity,
                view,
                legend,
                metadata,
              },
              { onSuccess: (created) => navigate(`/video/${created.id}`) },
            );
          }}
        >
          <h2 className="sr-only">New video</h2>
          <div className="min-w-0 space-y-5">
            <Dropzone
              accept="video/*,.hevc,.mkv"
              maxMb={system.data?.limits.max_video_mb ?? 500}
              title={file ? file.name : "Drop a recorded video here, or browse"}
              hint={
                file
                  ? `${num(file.size / 1024 / 1024, 1)} MB. Choose another file to replace it.`
                  : "MP4, MOV, AVI, MKV or WebM. It stays on this computer."
              }
              busy={create.isPending}
              onFile={setFile}
            />
            {!file && (
              <div className="flex flex-wrap items-center gap-4">
                <Button onClick={loadSample} disabled={sample === "loading"}>
                  {sample === "loading" ? "Loading…" : "Use the sample clip"}
                </Button>
                <p className="text-sm text-faint" aria-live="polite">
                  {sample === "missing"
                    ? "The sample clip has not been downloaded on this computer."
                    : "One minute from comma2k19 (MIT licence)"}
                </p>
              </div>
            )}
            <RunControls
              evaluation={data}
              devices={system.data?.devices ?? []}
              value={run}
              onChange={setRun}
            />
          </div>
          <Panel title="Output">
            <div className="space-y-4">
              <Slider
                label="Process at most"
                value={seconds}
                onChange={setSeconds}
                min={1}
                max={Math.min(120, system.data?.limits.max_video_seconds ?? 120)}
                step={1}
                format={(v) => `${v} s`}
              />
              <Segmented
                label="Draw"
                value={view}
                onChange={setView}
                options={[
                  { value: "overlay", label: "Classes" },
                  { value: "confidence", label: "Confidence" },
                ]}
              />
              {view === "overlay" && (
                <>
                  <Slider
                    label="Overlay opacity"
                    value={opacity}
                    onChange={setOpacity}
                    min={0.1}
                    max={1}
                    step={0.05}
                    format={(v) => percent(v, 0)}
                  />
                  <Toggle checked={legend} onChange={setLegend}>
                    Draw class legend
                  </Toggle>
                </>
              )}
              <Toggle checked={metadata} onChange={setMetadata}>
                Draw measured timings
              </Toggle>
              <Button
                type="submit"
                variant="primary"
                className="w-full"
                disabled={!file || create.isPending}
              >
                {create.isPending ? "Uploading…" : "Process video"}
              </Button>
              {create.error && <Notice error={create.error} />}
            </div>
          </Panel>
        </form>
      )}
    </Loaded>
  );
}

function Job({ analysis: a }: { analysis: Analysis }) {
  const evaluation = useEvaluation();
  const cancel = useCancelAnalysis();
  if (a.status === "completed" && a.result)
    return evaluation.data ? (
      <VideoResult analysis={a} classes={evaluation.data.classes} />
    ) : null;

  const share = a.frames_total ? a.frames_done / a.frames_total : 0;
  return (
    <Panel className="max-w-2xl">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <p className="font-medium break-words">{a.input_name}</p>
          <p className="text-sm text-soft">{modelTitle(a.models[0]!)}</p>
        </div>
        <p role="status" className="text-sm">
          <Status status={a.status} />
        </p>
      </div>
      {isActive(a) && (
        <>
          <div
            role="progressbar"
            aria-label="Frames processed"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(100 * share)}
            className="mt-5 h-2 overflow-hidden rounded bg-raised"
          >
            <div
              className="h-full origin-left bg-ink transition-transform duration-500 ease-linear"
              style={{ transform: `scaleX(${share})` }}
            />
          </div>
          <div className="mt-3 flex items-center justify-between gap-4">
            <p className="num text-sm text-soft">
              {a.status === "queued"
                ? "Waiting for the job before it"
                : `${num(a.frames_done)} of ${num(a.frames_total)} frames`}
            </p>
            <Button
              variant="danger"
              disabled={cancel.isPending || cancel.isSuccess}
              onClick={() => cancel.mutate(a.id)}
            >
              {cancel.isSuccess ? "Stopping…" : "Cancel"}
            </Button>
          </div>
          {cancel.error && (
            <div className="mt-3">
              <Notice error={cancel.error} />
            </div>
          )}
        </>
      )}
      {a.status === "cancelled" && (
        <p className="mt-4 text-sm text-soft">
          You stopped this job after {num(a.frames_done)} frames. Its files were removed.
        </p>
      )}
      {a.status === "failed" && <p className="mt-4 text-sm text-bad">{a.error}</p>}
    </Panel>
  );
}

/** Keeps the second video on the first one's clock. Both files hold exactly the same frames. */
function useSyncedPlayback(
  leader: RefObject<HTMLVideoElement | null>,
  follower: RefObject<HTMLVideoElement | null>,
  position: RefObject<number>,
) {
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(0);
  useEffect(() => {
    const a = leader.current;
    const b = follower.current;
    if (!a || !b) return;
    let frame = 0;
    const show = () => {
      position.current = a.currentTime;
      setTime(a.currentTime);
    };
    const tick = () => {
      show();
      // Small drift is invisible; correcting it constantly would make the video stutter.
      if (Math.abs(a.currentTime - b.currentTime) > 0.06) b.currentTime = a.currentTime;
      frame = requestAnimationFrame(tick);
    };
    const on = {
      play: () => {
        setPlaying(true);
        void b.play().catch(() => {});
        frame = requestAnimationFrame(tick);
      },
      pause: () => {
        setPlaying(false);
        cancelAnimationFrame(frame);
        b.pause();
        b.currentTime = a.currentTime;
      },
      seeking: () => {
        b.currentTime = a.currentTime;
        show();
      },
      loadedmetadata: () => {
        setDuration(a.duration);
        a.currentTime = position.current;
      },
    };
    if (a.readyState > 0) on.loadedmetadata();
    for (const [name, handler] of Object.entries(on)) a.addEventListener(name, handler);
    return () => {
      cancelAnimationFrame(frame);
      for (const [name, handler] of Object.entries(on)) a.removeEventListener(name, handler);
    };
  }, [leader, follower, position]);
  return { playing, time, duration };
}

function VideoResult({ analysis, classes }: { analysis: Analysis; classes: ClassInfo[] }) {
  const { width, height, files, outputs, video } = analysis.result!;
  const output = outputs[0]!;
  const [layout, setLayout] = useState<"wipe" | "side">("wipe");
  const position = useRef(0);

  return (
    <div className="arrive grid items-start gap-5 xl:grid-cols-[1fr_19rem]">
      <h2 className="sr-only">Result</h2>
      <div className="min-w-0">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <p className="min-w-0 font-medium break-words">{analysis.input_name}</p>
          <Segmented
            label="Layout"
            hideLabel
            value={layout}
            onChange={setLayout}
            options={[
              { value: "wipe", label: "Slider" },
              { value: "side", label: "Side by side" },
            ]}
          />
        </div>
        {/* The key remounts the player on a layout change; `position` carries the time across. */}
        <Player
          key={layout}
          side={layout === "side"}
          width={width}
          height={height}
          original={files["original.mp4"]!}
          segmented={files["result.mp4"]!}
          position={position}
        />
      </div>
      <div className="grid gap-5 sm:grid-cols-2 xl:grid-cols-1">
        {video && (
          <Panel title="Processing">
            <Facts
              items={[
                ["Whole pipeline", `${num(video.pipeline_fps, 1)} FPS`],
                ["Inference, mean", ms(video.inference_ms_mean)],
                ["Inference, 95th percentile", ms(video.inference_ms_p95)],
                ["Frames", num(video.frames)],
                ["Resolution", sizeLabel(video.source_size)],
                [
                  "Frame rate",
                  `${num(video.source_fps, 1)} FPS${video.source_fps_assumed ? " (assumed)" : ""}`,
                ],
              ]}
            />
            <p className="mt-3 text-[0.8125rem] text-faint">
              Pipeline speed includes decoding, drawing and encoding both videos.
            </p>
          </Panel>
        )}
        <Panel title="Classes" note="Average share of the frame">
          <ClassShares classes={classes} share={output.class_share} />
        </Panel>
        <Panel title="Run">
          <RunFacts output={output} />
        </Panel>
        <Panel title="Download">
          <Downloads
            files={[
              { url: files["result.mp4"], label: "Segmented video (MP4)" },
              { url: files["original.mp4"], label: "Original frames (MP4)" },
            ]}
          />
        </Panel>
      </div>
    </div>
  );
}

function Player({
  side,
  width,
  height,
  original,
  segmented,
  position,
}: {
  side: boolean;
  width: number;
  height: number;
  original: string;
  segmented: string;
  position: RefObject<number>;
}) {
  const leader = useRef<HTMLVideoElement>(null);
  const follower = useRef<HTMLVideoElement>(null);
  const { playing, time, duration } = useSyncedPlayback(leader, follower, position);
  const toggle = () => {
    const v = leader.current;
    if (v) void (v.paused ? v.play() : v.pause());
  };
  const shared = {
    muted: true,
    playsInline: true,
    preload: "auto",
    className: "absolute inset-0 size-full",
  } as const;
  const before = <video ref={follower} src={original} aria-label="Original video" {...shared} />;
  const after = <video ref={leader} src={segmented} aria-label="Segmented video" {...shared} />;
  return (
    <>
      {side ? (
        <div className="grid gap-2 sm:grid-cols-2">
          {[before, after].map((v, i) => (
            <div
              key={i}
              className="relative overflow-hidden rounded-lg bg-black"
              style={{ aspectRatio: `${width} / ${height}` }}
            >
              {v}
            </div>
          ))}
        </div>
      ) : (
        <Wipe
          width={width}
          height={height}
          before={before}
          after={after}
          label="Move the divider between the original and the segmented video"
        />
      )}
      <div className="mt-3 flex items-center gap-3">
        <Button onClick={toggle} aria-label={playing ? "Pause" : "Play"} className="size-10 shrink-0 px-0!">
          {playing ? <Pause aria-hidden size={17} /> : <Play aria-hidden size={17} />}
        </Button>
        <input
          type="range"
          className="slider"
          aria-label="Position in the video"
          aria-valuetext={`${clock(time)} of ${clock(duration)}`}
          min={0}
          max={duration || 1}
          step={0.05}
          value={time}
          onChange={(e) => {
            if (leader.current) leader.current.currentTime = Number(e.target.value);
          }}
        />
        <span className="num text-sm whitespace-nowrap text-soft">
          {clock(time)} / {clock(duration)}
        </span>
      </div>
    </>
  );
}
