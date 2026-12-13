import { useMemo, useState } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router";
import type { Benchmark, Metrics, PairedComparison, Profile } from "../api/artifacts";
import { type Analysis, type ClassInfo, DEMO, type Evaluation, type ModelCard } from "../api/client";
import { useAnalysis, useCreateAnalysis, useEvaluation, useProfile, useSystem } from "../api/queries";
import { Bars, type BarRow, Intervals, XYChart } from "../components/charts";
import { Downloads, ScoreTable, availableModels } from "../components/results";
import {
  Empty,
  Loaded,
  Loading,
  Notice,
  Page,
  Panel,
  Section,
  Segmented,
  Select,
  Slider,
  Swatch,
  TD,
  TH,
  TableWrap,
  ViewLinks,
} from "../components/ui";
import { Dropzone, SamplePicker } from "../components/upload";
import { PixelCanvas, PixelReadout, Wipe, useHover } from "../components/viewer";
import { capital, ms, num, percent, score, signed, sizeLabel } from "../lib/format";
import { paintClasses, paintDifference, useLayer } from "../lib/masks";
import { MAIN_MODELS, isMain, modelColor, modelTitle, seriesFor } from "../lib/models";

const VIEWS = [
  { id: "try", label: "Compare on an image" },
  { id: "accuracy", label: "Accuracy" },
  { id: "speed", label: "Speed" },
];

export default function ComparePage() {
  const { id } = useParams();
  const [params] = useSearchParams();
  const view = VIEWS.find((v) => v.id === params.get("view"))?.id ?? "try";
  const evaluation = useEvaluation();
  return (
    <Page
      title="Model comparison"
      lead="SegFormer-B0 and DeepLabV3+ were trained on the same images with the same schedule, once each."
    >
      <ViewLinks label="Comparison views" current={view} views={VIEWS} />
      <Loaded query={evaluation}>
        {(data) =>
          view === "accuracy" ? (
            <Accuracy data={data} />
          ) : view === "speed" ? (
            <Speed data={data} />
          ) : (
            <TryImage data={data} id={id} />
          )
        }
      </Loaded>
    </Page>
  );
}

// -- one image -----------------------------------------------------------------------------------

function TryImage({ data, id }: { data: Evaluation; id?: string }) {
  const navigate = useNavigate();
  const system = useSystem();
  const create = useCreateAnalysis("comparison");
  const analysis = useAnalysis(id);
  const models = availableModels(data);
  const [a, setA] = useState(models[0]?.id ?? "");
  const [b, setB] = useState(models[1]?.id ?? "");
  const [sample, setSample] = useState<string>();
  if (models.length < 2)
    return <Empty title="Two models are needed">Train or fetch a second model first.</Empty>;

  const start = (input: { image?: File; sample?: string }) => {
    setSample(input.sample);
    create.mutate(
      { model_a: a, model_b: b, ...input },
      { onSuccess: (created) => navigate(`/compare/${created.id}`) },
    );
  };
  const options = (other: string) =>
    models.map((m) => ({ value: m.id, label: m.title, disabled: m.id === other }));
  return (
    <div className="space-y-5">
      <div className={DEMO ? "hidden" : "grid gap-4 sm:grid-cols-2"}>
        <Select label="First model" value={a} onChange={setA} options={options(b)} />
        <Select label="Second model" value={b} onChange={setB} options={options(a)} />
      </div>
      <Dropzone
        accept="image/png,image/jpeg,image/webp,image/bmp"
        maxMb={system.data?.limits.max_image_mb ?? 25}
        title="Drop a road image here, or browse"
        hint="Both models run on it, one after the other."
        busy={create.isPending}
        compact={!!id}
        onFile={(image) => start({ image })}
      />
      <SamplePicker busy={create.isPending} selected={sample} onPick={(s) => start({ sample: s })} />
      <div aria-live="polite">
        {create.isPending && <p className="text-sm text-soft">Running both models…</p>}
        {create.error && <Notice error={create.error} />}
      </div>
      {id && (
        <Loaded query={analysis} className="aspect-[2/1] w-full">
          {(found) =>
            found.kind === "comparison" && found.result ? (
              <PairResult key={found.id} analysis={found} classes={data.classes} />
            ) : (
              <Empty title="This analysis is not a comparison." />
            )
          }
        </Loaded>
      )}
    </div>
  );
}

type PairView = "predictions" | "disagreement" | "correct";
const A_RIGHT = [51, 140, 237, 255];
const B_RIGHT = [231, 102, 36, 255];
const NONE_RIGHT = [233, 236, 238, 255];

function PairResult({ analysis, classes }: { analysis: Analysis; classes: ClassInfo[] }) {
  const { width, height, files, outputs, disagreement } = analysis.result!;
  const [a, b] = outputs as [(typeof outputs)[0], (typeof outputs)[0]];
  const [view, setView] = useState<PairView>("predictions");
  const [opacity, setOpacity] = useState(0.6);
  const idsA = useLayer(files["class_ids.png"]);
  const idsB = useLayer(files["b_class_ids.png"]);
  const truth = useLayer(files["truth_ids.png"]);
  const confidence = useLayer(files["confidence.png"]);
  const { hover, handlers } = useHover(width, height);
  const everything = useMemo(() => new Set(classes.map((c) => c.id)), [classes]);

  const left = useMemo(
    () => idsA.layer && paintClasses(idsA.layer.data, classes, everything, opacity),
    [idsA.layer, classes, everything, opacity],
  );
  const right = useMemo(
    () => idsB.layer && paintClasses(idsB.layer.data, classes, everything, opacity),
    [idsB.layer, classes, everything, opacity],
  );
  const difference = useMemo(() => {
    if (!idsA.layer || !idsB.layer) return undefined;
    const out = paintDifference(idsA.layer.data, idsB.layer.data);
    if (view === "correct" && truth.layer) {
      const [pa, pb, t] = [idsA.layer.data, idsB.layer.data, truth.layer.data];
      for (let i = 0; i < pa.length; i++)
        if (pa[i] !== pb[i])
          out.set(pa[i] === t[i] ? A_RIGHT : pb[i] === t[i] ? B_RIGHT : NONE_RIGHT, i * 4);
    }
    return out;
  }, [idsA.layer, idsB.layer, truth.layer, view]);

  const original = (
    <img
      src={files["original.jpg"]}
      alt={`Original: ${analysis.input_name}`}
      width={width}
      height={height}
      className="absolute inset-0 size-full"
    />
  );
  const canvas = (pixels: typeof left, label: string) => (
    <>
      {original}
      <PixelCanvas pixels={pixels} width={width} height={height} label={label} />
    </>
  );
  const views: { value: PairView; label: string }[] = [
    { value: "predictions", label: "Predictions" },
    { value: "disagreement", label: "Disagreement" },
  ];
  if (files["truth_ids.png"]) views.push({ value: "correct", label: "Who is right" });

  return (
    <div className="arrive grid items-start gap-5 xl:grid-cols-[1fr_21rem]">
      <h2 className="sr-only">Result</h2>
      <div className="min-w-0">
        <div className="mb-3 flex flex-wrap items-end justify-between gap-4">
          <Segmented label="View" hideLabel value={view} onChange={setView} options={views} />
          {view === "predictions" && (
            <div className="w-44">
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
        </div>
        {view === "predictions" ? (
          <Wipe
            width={width}
            height={height}
            before={canvas(left, `Prediction of ${modelTitle(a.model)}`)}
            after={canvas(right, `Prediction of ${modelTitle(b.model)}`)}
            label={`Move the divider between ${modelTitle(a.model)} and ${modelTitle(b.model)}`}
            {...handlers}
          >
            <Corner side="left">{modelTitle(a.model)}</Corner>
            <Corner side="right">{modelTitle(b.model)}</Corner>
            {!(left && right) && <Loading className="absolute inset-0 opacity-50" />}
          </Wipe>
        ) : (
          <Wipe
            width={width}
            height={height}
            enabled={false}
            before={original}
            after={canvas(difference, "Pixels where the two models disagree")}
            label=""
            {...handlers}
          />
        )}
        {view === "correct" ? (
          <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-sm text-soft">
            {(
              [
                [A_RIGHT, `Only ${modelTitle(a.model)} is right`],
                [B_RIGHT, `Only ${modelTitle(b.model)} is right`],
                [NONE_RIGHT, "Both are wrong, differently"],
              ] as const
            ).map(([color, text]) => (
              <li key={text} className="flex items-center gap-2">
                <Swatch color={`rgb(${color.slice(0, 3).join(" ")})`} />
                {text}
              </li>
            ))}
          </ul>
        ) : view === "disagreement" ? (
          <p className="mt-3 flex items-center gap-2 text-sm text-soft">
            <Swatch color="rgb(255 170 0)" />
            The models predict different classes here
          </p>
        ) : (
          <PixelReadout
            hover={hover}
            ids={idsA.layer}
            confidence={confidence.layer}
            classes={classes}
          />
        )}
      </div>
      <div className="grid gap-5 sm:grid-cols-2 xl:grid-cols-1">
        {disagreement && (
          <Panel title={`${percent(disagreement.share)} of pixels differ`} note="Most common swaps">
            <ul className="space-y-1.5 text-sm">
              {disagreement.by_pair.map((p) => (
                <li key={`${p.a}-${p.b}`} className="flex justify-between gap-4">
                  <span>
                    {String(p.a)} / {String(p.b)}
                  </span>
                  <span className="num text-soft">{percent(Number(p.share), 2)}</span>
                </li>
              ))}
            </ul>
          </Panel>
        )}
        {a.score && (
          <Panel title="Accuracy on this image" note="One image cannot decide which model is better.">
            <ScoreTable outputs={outputs} classes={classes} />
          </Panel>
        )}
        <Panel title="Measured on this run">
          <table className="w-full text-sm">
            <thead>
              <tr className="text-faint">
                <td />
                {outputs.map((o) => (
                  <th key={o.model} scope="col" className="pb-1 pl-3 text-right font-normal">
                    {modelTitle(o.model)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["Latency", (o) => ms(o.latency.total)],
                  ["Confidence", (o) => percent(o.mean_confidence)],
                  ...classes.map(
                    (c) =>
                      [capital(c.name), (o: typeof a) => percent(o.class_share[c.name])] as const,
                  ),
                ] as [string, (o: typeof a) => string][]
              ).map(([label, value]) => (
                <tr key={label}>
                  <th scope="row" className="py-1 text-left font-normal text-soft">
                    {label}
                  </th>
                  {outputs.map((o) => (
                    <td key={o.model} className="py-1 pl-3 text-right">
                      {value(o)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
        <Panel title="Download">
          <Downloads
            files={[
              { url: files["overlay.png"], label: `${modelTitle(a.model)} overlay (PNG)` },
              { url: files["b_overlay.png"], label: `${modelTitle(b.model)} overlay (PNG)` },
              { url: files["disagreement.png"], label: "Disagreement map (PNG)" },
            ]}
          />
        </Panel>
      </div>
    </div>
  );
}

function Corner({ side, children }: { side: "left" | "right"; children: string }) {
  return (
    <span
      aria-hidden
      className={`pointer-events-none absolute top-3 rounded bg-black/70 px-2 py-1 text-[0.8125rem] ${
        side === "left" ? "left-3" : "right-3"
      }`}
    >
      {children}
    </span>
  );
}

// -- accuracy ------------------------------------------------------------------------------------

const metricsOf = (m: ModelCard, split: "val" | "test") => m[split] as unknown as Metrics | null;
const benchmarkOf = (m: ModelCard, device: string) =>
  m.benchmarks[device] as unknown as Benchmark | undefined;

function Accuracy({ data }: { data: Evaluation }) {
  const [split, setSplit] = useState<"val" | "test">("test");
  const models = data.models.filter((m) => isMain(m) && metricsOf(m, split));
  const pairs = (data.comparisons as unknown as PairedComparison[]).filter(
    (c) => MAIN_MODELS.includes(c.a) && MAIN_MODELS.includes(c.b),
  );
  if (models.length < 2)
    return (
      <Empty title="No stored evaluation">
        Run <code>python -m roadvision evaluate</code> for both models.
      </Empty>
    );
  const series = models.map((m) => seriesFor(m.id));
  const rows: BarRow[] = data.classes.map((c) => ({
    key: c.name,
    label: (
      <span className="flex items-center gap-2">
        <Swatch color={c.color} />
        {c.name}
      </span>
    ),
    values: models.map((m, i) => {
      const found = metricsOf(m, split)!;
      const ci = found.bootstrap_95ci.per_class[c.name];
      return {
        series: series[i]!,
        value: found.per_class[c.name]!.iou,
        text: score(found.per_class[c.name]!.iou),
        detail: ci ? `95% interval ${score(ci[0])} to ${score(ci[1])}` : undefined,
      };
    }),
  }));
  const first = metricsOf(models[0]!, split)!;
  return (
    <>
      <Section
        title="Which model is more accurate?"
        note={<Verdict pairs={pairs} />}
      >
        <div className="grid gap-5 lg:grid-cols-2">
          {(["test", "val"] as const).map((s) => {
            const pair = pairs.find((c) => c.split === s);
            return pair ? <Difference key={s} pair={pair} /> : null;
          })}
        </div>
      </Section>
      <Section
        title="IoU by class"
        note={`${num(first.images)} ${split === "test" ? "test" : "validation"} images from ${first.devices} recording devices. Hover a bar for its 95% interval.`}
        aside={
          <Segmented
            label="Split"
            hideLabel
            value={split}
            onChange={setSplit}
            options={[
              { value: "test", label: "Test" },
              { value: "val", label: "Validation" },
            ]}
          />
        }
      >
        <Panel>
          <Bars rows={rows} max={1} />
        </Panel>
      </Section>
      <Section
        title="Accuracy against speed"
        note="Test mIoU with its 95% interval, and mean time for one frame. Higher and further left is better."
      >
        <TradeOff data={data} />
      </Section>
    </>
  );
}

/** States only what the intervals support, so the text stays right if the results change. */
function Verdict({ pairs }: { pairs: PairedComparison[] }) {
  const decided = pairs.map((p) => {
    const d = p.difference.miou!;
    return d.ci95[0] > 0 ? p.a : d.ci95[1] < 0 ? p.b : null;
  });
  const largest = Math.max(...pairs.map((p) => Math.abs(p.difference.miou!.value)));
  const same = decided.length === 2 && decided[0] !== null && decided[0] === decided[1];
  if (!pairs.length) return <>No paired comparison is stored. Run the compare command.</>;
  return (
    <>
      {same
        ? `${modelTitle(decided[0]!)} is ahead on both splits, by at most ${score(largest)} mIoU.`
        : `There is no clear winner: the largest mIoU difference is ${score(largest)}, and validation and test do not both support the same model.`}{" "}
      The intervals cover which devices were sampled, not training randomness. Each model was trained
      once, so a small gap could flip with another seed.
    </>
  );
}

function Difference({ pair }: { pair: PairedComparison }) {
  const entries = Object.entries(pair.difference);
  const reach = Math.max(...entries.flatMap(([, d]) => d.ci95.map(Math.abs))) * 1.08;
  return (
    <Panel
      title={pair.split === "test" ? "Test" : "Validation"}
      note={`IoU difference on the same ${num(pair.images)} images, with 95% intervals`}
    >
      <Intervals
        zero
        domain={[-reach, reach]}
        ends={[`${modelTitle(pair.b)} better`, `${modelTitle(pair.a)} better`]}
        rows={entries.map(([name, d]) => {
          const clear = d.ci95[0] > 0 || d.ci95[1] < 0;
          return {
            key: name,
            label: name === "miou" ? <strong className="text-ink">mean</strong> : name,
            value: d.value,
            low: d.ci95[0],
            high: d.ci95[1],
            text: signed(d.value, 4),
            color: clear ? modelColor(d.value > 0 ? pair.a : pair.b) : undefined,
          };
        })}
      />
      <p className="mt-3 text-[0.8125rem] text-faint">
        Coloured rows exclude zero. Grey rows could go either way.
      </p>
    </Panel>
  );
}

function TradeOff({ data }: { data: Evaluation }) {
  const [device, setDevice] = useState<"cuda" | "cpu">("cuda");
  const shown = data.models.filter((m) => metricsOf(m, "test") && benchmarkOf(m, device));
  if (!shown.length) return <Empty title="No stored benchmark for this device" />;
  const times = shown.map((m) => benchmarkOf(m, device)!.latency.total.mean_ms);
  const scores = shown.flatMap((m) => metricsOf(m, "test")!.bootstrap_95ci.miou);
  return (
    <Panel>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <Segmented
          label="Device"
          hideLabel
          value={device}
          onChange={setDevice}
          options={[
            { value: "cuda", label: "GPU" },
            { value: "cpu", label: "CPU" },
          ]}
        />
        <p className="text-sm text-soft" translate="no">
          {device === "cuda" && benchmarkOf(shown[0]!, device)!.environment.device_name}
        </p>
      </div>
      <div className="mx-auto max-w-3xl">
        <XYChart
          title="Test mIoU against latency"
          labels
          x={{
            label: "Time per frame (ms)",
            domain: [0, Math.max(...times) * 1.3],
            format: (v) => num(v, v % 1 ? 1 : 0),
          }}
          y={{
            label: "Test mIoU",
            domain: [Math.min(...scores) - 0.015, Math.max(...scores) + 0.015],
            format: (v) => num(v, 3),
          }}
          series={shown.map((m) => ({
            ...seriesFor(m.id),
            points: [
              {
                x: benchmarkOf(m, device)!.latency.total.mean_ms,
                y: metricsOf(m, "test")!.miou,
                error: metricsOf(m, "test")!.bootstrap_95ci.miou,
              },
            ],
          }))}
        />
      </div>
      <p className="mt-3 max-w-[75ch] text-sm text-soft">
        The comma.ai model is a reference, not a fair rival: its training images are undocumented and
        probably include most of this test split, so its score is likely inflated.
      </p>
    </Panel>
  );
}

// -- speed ---------------------------------------------------------------------------------------

const RUNTIME: Record<string, string> = {
  pytorch: "PyTorch",
  "pytorch channels-last": "PyTorch, channels-last",
  onnxruntime: "ONNX Runtime",
};

function Speed({ data }: { data: Evaluation }) {
  const profile = useProfile();
  const shown = data.models.filter((m) => benchmarkOf(m, "cuda") && benchmarkOf(m, "cpu"));
  const slowest = Math.max(...shown.map((m) => benchmarkOf(m, "cpu")!.latency.total.mean_ms));
  return (
    <>
      <Section
        title="GPU and CPU"
        note="Mean time for one 1164×874 frame through the whole predictor, after warm-up. These numbers describe one laptop only."
      >
        <div className="grid gap-5 lg:grid-cols-2">
          {(["cuda", "cpu"] as const).map((device) => (
            <Panel
              key={device}
              title={device === "cuda" ? "GPU" : "CPU"}
              note={
                device === "cuda"
                  ? `${shown[0] ? benchmarkOf(shown[0], device)!.environment.device_name : ""}. Same scale as the CPU chart.`
                  : "PyTorch, full precision"
              }
            >
              <Bars
                legend={false}
                max={slowest}
                rows={shown.map((m) => {
                  const total = benchmarkOf(m, device)!.latency.total;
                  return {
                    key: m.id,
                    label: modelTitle(m.id),
                    values: [
                      {
                        series: seriesFor(m.id),
                        value: total.mean_ms,
                        text: ms(total.mean_ms),
                        detail: `95th percentile ${ms(total.p95_ms)}`,
                      },
                    ],
                  };
                })}
              />
            </Panel>
          ))}
        </div>
      </Section>
      <Loaded query={profile}>{(p) => <ProfileSections p={p} />}</Loaded>
    </>
  );
}

function ProfileSections({ p }: { p: Profile }) {
  const ids = Object.keys(p.cpu);
  const gpu = p.gpu;
  const series = ids.map(seriesFor);
  const runtimes = [...new Set(Object.values(p.cpu).flatMap((r) => r.map((x) => x.runtime)))];
  const best = (id: string, runtime: string) =>
    p.cpu[id]!.filter((r) => r.runtime === runtime).sort((a, b) => a.forward_ms - b.forward_ms)[0];
  const slowest = Math.max(...Object.values(p.cpu).flatMap((r) => r.map((x) => x.forward_ms)));
  return (
    <>
      {gpu && (
        <Section title="What changes GPU speed?" note={p.method}>
          <div className="grid gap-5 lg:grid-cols-2">
            <Panel title="Batch size" note="Batching shares the fixed cost of launching GPU work.">
              <XYChart
                title="Images per second by batch size"
                line
                x={{ label: "Batch size", domain: [0, 17], format: (v) => num(v) }}
                y={{
                  label: "Images per second",
                  domain: [0, 1.1 * Math.max(...ids.flatMap((i) => gpu[i]!.batch.map((b) => b.images_per_s)))],
                  format: (v) => num(v),
                }}
                series={ids.map((i) => ({
                  ...seriesFor(i),
                  points: gpu[i]!.batch.map((b) => ({ x: b.batch_size, y: b.images_per_s })),
                }))}
              />
            </Panel>
            <Panel title="Input size" note="Time for one frame when the network input grows.">
              <XYChart
                title="Latency by input scale"
                line
                x={{ label: "Input scale per side", domain: [0.6, 2.1], format: (v) => `${num(v, 1)}×` }}
                y={{
                  label: "Time per frame (ms)",
                  domain: [0, 1.15 * Math.max(...ids.flatMap((i) => gpu[i]!.resolution.map((b) => b.ms)))],
                  format: (v) => num(v),
                }}
                series={ids.map((i) => ({
                  ...seriesFor(i),
                  points: gpu[i]!.resolution.map((r) => ({
                    x: r.scale,
                    y: r.ms,
                    name: `${modelTitle(i)}, ${sizeLabel(r.input_size)}`,
                  })),
                }))}
              />
            </Panel>
          </div>
          <div className="mt-5">
            <TableWrap label="Precision and memory">
              <table className="w-full">
                <caption className="px-4 pt-4 text-left font-medium">
                  Precision and memory
                  <span className="block text-sm font-normal text-soft">
                    Forward pass, one image. Agreement is the share of pixels with the same class as
                    fp32 on {p.agreement_images} validation images.
                  </span>
                </caption>
                <thead>
                  <tr>
                    {["Model", "Precision", "Forward", "Peak memory", "Same as fp32"].map((h) => (
                      <th key={h} scope="col" className={TH}>
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {ids.flatMap((i) =>
                    gpu[i]!.precision.map((r) => (
                      <tr key={i + r.precision}>
                        <td className={TD}>{modelTitle(i)}</td>
                        <td className={TD}>{r.precision}</td>
                        <td className={TD}>{ms(r.ms)}</td>
                        <td className={TD}>{num(r.peak_memory_mb)} MB</td>
                        <td className={TD}>{percent(r.argmax_agreement_with_fp32, 2)}</td>
                      </tr>
                    )),
                  )}
                </tbody>
              </table>
            </TableWrap>
          </div>
        </Section>
      )}
      <Section
        title="Faster on the CPU"
        note="Forward pass only, at the best thread count measured for each runtime."
      >
        <Panel>
          <Bars
            max={slowest}
            rows={runtimes.map((r) => ({
              key: r,
              label: RUNTIME[r] ?? r,
              values: series
                .filter((s) => best(s.id, r))
                .map((s) => ({
                  series: s,
                  value: best(s.id, r)!.forward_ms,
                  text: ms(best(s.id, r)!.forward_ms),
                  detail: `${best(s.id, r)!.threads} threads`,
                })),
            }))}
          />
        </Panel>
      </Section>
      <Section
        title="Cold start"
        note="From a new process to the first prediction, next to a warm prediction. Median of three processes."
      >
        <TableWrap label="Cold start times">
          <table className="w-full">
            <thead>
              <tr>
                {["Model", "Device", "Import libraries", "Load model", "First frame", "Warm frame"].map(
                  (h) => (
                    <th key={h} scope="col" className={TH}>
                      {h}
                    </th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {Object.entries(p.cold_start).flatMap(([device, models]) =>
                Object.entries(models).map(([i, t]) => (
                  <tr key={device + i}>
                    <td className={TD}>{modelTitle(i)}</td>
                    <td className={TD}>{device === "cuda" ? "GPU" : "CPU"}</td>
                    {[t.import_ms, t.load_ms, t.first_ms, t.warm_ms].map((v, k) => (
                      <td key={k} className={TD}>
                        {ms(v)}
                      </td>
                    ))}
                  </tr>
                )),
              )}
            </tbody>
          </table>
        </TableWrap>
      </Section>
    </>
  );
}
