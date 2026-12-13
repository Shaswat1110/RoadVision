import { useMemo, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router";
import { type Analysis, type ClassInfo, DEMO } from "../api/client";
import { useAnalysis, useCreateAnalysis, useEvaluation, useSystem } from "../api/queries";
import {
  DEFAULT_RUN,
  Downloads,
  RunControls,
  RunFacts,
  type RunOptions,
  ScoreTable,
  availableModels,
} from "../components/results";
import { Button, Empty, Loaded, Loading, Notice, Page, Panel, Segmented, Slider, Toggle } from "../components/ui";
import { Dropzone, SamplePicker } from "../components/upload";
import {
  type CanvasHandle,
  ClassShares,
  PixelCanvas,
  PixelReadout,
  Wipe,
  useHover,
} from "../components/viewer";
import { percent, when } from "../lib/format";
import { paintClasses, paintConfidence, paintUncertainty, useLayer } from "../lib/masks";

type View = "overlay" | "mask" | "confidence" | "uncertainty" | "truth";
type Source = { file: File } | { sample: string };

export default function ImagePage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const evaluation = useEvaluation();
  const system = useSystem();
  const analysis = useAnalysis(id);
  const create = useCreateAnalysis("image");
  const [run, setRun] = useState<RunOptions>(DEFAULT_RUN);
  const [source, setSource] = useState<Source>();

  const start = (next: Source, options = run) => {
    setSource(next);
    if (!evaluation.data) return;
    const model = options.model || availableModels(evaluation.data)[0]?.id;
    create.mutate(
      {
        ...options,
        model,
        image: "file" in next ? next.file : null,
        sample: "sample" in next ? next.sample : null,
      },
      { onSuccess: (created) => navigate(`/image/${created.id}`) },
    );
  };

  return (
    <Page
      title="Image analysis"
      lead={
        DEMO
          ? "Pick a road image and a model, then explore the recorded result."
          : "Segment one road image, then explore the result. Changing the view never runs the model again."
      }
    >
      <Loaded query={evaluation}>
        {(data) =>
          availableModels(data).length === 0 ? (
            <Empty title="No model is available">
              Fetch the reference model with <code>python -m roadvision fetch-demo-model</code>.
            </Empty>
          ) : (
            <div className="space-y-5">
              <RunControls
                evaluation={data}
                devices={system.data?.devices ?? []}
                value={run}
                onChange={(next) => {
                  setRun(next);
                  if (source && id) start(source, next);
                }}
              />
              <Dropzone
                accept="image/png,image/jpeg,image/webp,image/bmp"
                maxMb={system.data?.limits.max_image_mb ?? 25}
                title="Drop a road image here, or browse"
                hint="PNG, JPEG, WebP or BMP. It stays on this computer."
                busy={create.isPending}
                compact={!!id}
                onFile={(file) => start({ file })}
              />
              <SamplePicker
                busy={create.isPending}
                selected={source && "sample" in source ? source.sample : undefined}
                onPick={(sample) => start({ sample })}
              />
              <div aria-live="polite">
                {create.isPending && (
                  <p className="text-sm text-soft">
                    Segmenting… The first image on a model takes longer because the model has to load.
                  </p>
                )}
                {create.error && <Notice error={create.error} />}
              </div>
              {id && (
                <Loaded query={analysis} className="aspect-[4/3] max-h-[70vh] w-full">
                  {(a) =>
                    a.result && a.kind === "image" ? (
                      <ImageResult key={a.id} analysis={a} classes={data.classes} />
                    ) : (
                      <Empty title="This analysis is not an image result." />
                    )
                  }
                </Loaded>
              )}
            </div>
          )
        }
      </Loaded>
    </Page>
  );
}

const ALPHA: Partial<Record<View, number>> = { mask: 1 };

function ImageResult({ analysis, classes }: { analysis: Analysis; classes: ClassInfo[] }) {
  const result = analysis.result!;
  const { width, height, files } = result;
  const output = result.outputs[0]!;
  const [view, setView] = useState<View>("overlay");
  const [opacity, setOpacity] = useState(0.5);
  const [compare, setCompare] = useState(true);
  const [visible, setVisible] = useState<ReadonlySet<number>>(new Set(classes.map((c) => c.id)));
  const canvas = useRef<CanvasHandle>(null);
  const picture = useRef<HTMLImageElement>(null);
  const { hover, handlers } = useHover(width, height);

  const ids = useLayer(files["class_ids.png"]);
  const confidence = useLayer(files["confidence.png"]);
  const entropy = useLayer(files["entropy.png"]);
  const truth = useLayer(files["truth_ids.png"]);
  const failed = ids.failed || confidence.failed || entropy.failed;

  const pixels = useMemo(() => {
    const alpha = ALPHA[view] ?? opacity;
    if (view === "confidence")
      return confidence.layer && paintConfidence(confidence.layer.data, classes.length);
    if (view === "uncertainty") return entropy.layer && paintUncertainty(entropy.layer.data);
    const layer = view === "truth" ? truth.layer : ids.layer;
    return layer && paintClasses(layer.data, classes, visible, alpha);
  }, [view, opacity, visible, classes, ids.layer, confidence.layer, entropy.layer, truth.layer]);

  const saveView = () => {
    const drawn = canvas.current?.canvas();
    if (!drawn || !picture.current) return;
    const out = document.createElement("canvas");
    out.width = width;
    out.height = height;
    const context = out.getContext("2d")!;
    context.drawImage(picture.current, 0, 0, width, height);
    context.drawImage(drawn, 0, 0);
    out.toBlob((blob) => {
      if (!blob) return;
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = `${analysis.input_name.replace(/\.\w+$/, "")}_${view}.png`;
      link.click();
      URL.revokeObjectURL(link.href);
    }, "image/png");
  };

  const colored = view === "overlay" || view === "truth" || view === "mask";
  const views: { value: View; label: string }[] = [
    { value: "overlay", label: "Overlay" },
    { value: "mask", label: "Class map" },
    { value: "confidence", label: "Confidence" },
    { value: "uncertainty", label: "Uncertainty" },
  ];
  if (files["truth_ids.png"]) views.push({ value: "truth", label: "True label" });

  return (
    <div className="arrive grid items-start gap-5 xl:grid-cols-[1fr_19rem]">
      <h2 className="sr-only">Result</h2>
      <div className="min-w-0">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-x-6 gap-y-3">
          <Segmented label="View" hideLabel value={view} onChange={setView} options={views} />
          <Toggle checked={compare} onChange={setCompare}>
            Compare with original
          </Toggle>
        </div>
        {failed && <Notice error={new Error()} />}
        <Wipe
          width={width}
          height={height}
          enabled={compare}
          label="Move the divider between the original and the result"
          before={
            <img
              ref={picture}
              src={files["original.jpg"]}
              alt={`Original: ${analysis.input_name}`}
              width={width}
              height={height}
              className="absolute inset-0 size-full"
            />
          }
          after={
            <PixelCanvas
              ref={canvas}
              pixels={pixels}
              width={width}
              height={height}
              label={`${views.find((v) => v.value === view)?.label} from ${output.model}`}
            />
          }
          {...handlers}
        >
          {!pixels && !failed && <Loading className="absolute inset-0 opacity-50" />}
        </Wipe>
        <PixelReadout hover={hover} ids={ids.layer} confidence={confidence.layer} classes={classes} />
        <p className="mt-1 max-w-[72ch] text-sm text-faint">
          {view === "confidence"
            ? "Brighter blue means the model is more certain. This is a softmax score, not a chance of being right or safe."
            : view === "uncertainty"
              ? "Brighter orange means the model is torn between classes (entropy)."
              : `Analysed ${when(analysis.created_at)}. “Movable” covers vehicles, people and animals.`}
        </p>
      </div>

      <div className="grid gap-5 sm:grid-cols-2 xl:grid-cols-1">
        <Panel title="Classes" note="Share of the image">
          <ClassShares
            classes={classes}
            share={output.class_share}
            visible={visible}
            onToggle={(id) => {
              const next = new Set(visible);
              if (!next.delete(id)) next.add(id);
              setVisible(next);
            }}
          />
          {colored && view !== "mask" && (
            <div className="mt-5">
              <Slider
                label="Overlay opacity"
                value={opacity}
                onChange={setOpacity}
                min={0}
                max={1}
                step={0.05}
                format={(v) => percent(v, 0)}
              />
            </div>
          )}
        </Panel>
        {output.score && (
          <Panel title="Accuracy on this image">
            <ScoreTable outputs={[output]} classes={classes} />
          </Panel>
        )}
        <Panel title="Measured on this run">
          <RunFacts output={output} />
          {output.device === "cuda" && output.latency.total > 40 && (
            <p className="mt-3 text-[0.8125rem] text-faint">
              A single run is slower than the benchmark: the GPU lowers its clock speed while idle.
            </p>
          )}
        </Panel>
        <Panel title="Download">
          <Button className="mb-3 w-full" onClick={saveView}>
            Save current view
          </Button>
          <Downloads
            files={[
              { url: files["overlay.png"], label: "Overlay (PNG)" },
              { url: files["mask.png"], label: "Class map in colour (PNG)" },
              { url: files["class_ids.png"], label: "Class IDs 0–4 (PNG)" },
              { url: files["confidence_heatmap.png"], label: "Confidence map (PNG)" },
            ]}
          />
        </Panel>
      </div>
    </div>
  );
}
