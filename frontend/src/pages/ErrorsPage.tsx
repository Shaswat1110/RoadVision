import { useEffect, useRef, useState } from "react";
import { useSearchParams } from "react-router";
import type { ErrorReport, Metrics, ModelErrors, Robustness } from "../api/artifacts";
import { type ClassInfo, DEMO, type ErrorImage, type Evaluation } from "../api/client";
import { useErrorImages, useErrorReport, useEvaluation, useRobustness } from "../api/queries";
import { Bars, ConfusionTable, FrameHeatmap, Intervals, RampKey, XYChart } from "../components/charts";
import {
  Button,
  Empty,
  Loaded,
  Loading,
  Page,
  Panel,
  Section,
  Segmented,
  Select,
  Swatch,
  TD,
  TH,
  TableWrap,
  ViewLinks,
} from "../components/ui";
import { capital, num, percent, score, signed, sizeLabel } from "../lib/format";
import { modelTitle, seriesFor } from "../lib/models";

const VIEWS = [
  { id: "lanes", label: "Lane markings" },
  { id: "images", label: "Best and worst images" },
  { id: "classes", label: "Confusion and location" },
  { id: "uncertainty", label: "Boundaries and uncertainty" },
  { id: "robustness", label: "Robustness" },
];
const LANE = "lane markings";

export default function ErrorsPage() {
  const [params] = useSearchParams();
  const view = VIEWS.find((v) => v.id === params.get("view"))?.id ?? "lanes";
  const report = useErrorReport();
  const evaluation = useEvaluation();
  return (
    <Page
      title="Error analysis"
      lead={
        report.data
          ? `Measured on ${num(report.data.images)} validation images from ${report.data.devices} devices. The test split is not used here, so it stays valid for final numbers.`
          : "Measured on validation images only."
      }
    >
      <ViewLinks label="Error analysis views" current={view} views={VIEWS} />
      {view === "robustness" ? (
        <RobustnessView />
      ) : (
        <Loaded query={report} className="h-96">
          {(r) =>
            evaluation.data ? (
              view === "images" ? (
                <Images report={r} classes={evaluation.data.classes} />
              ) : view === "classes" ? (
                <Classes r={r} data={evaluation.data} />
              ) : view === "uncertainty" ? (
                <Uncertainty r={r} data={evaluation.data} />
              ) : (
                <Lanes r={r} />
              )
            ) : (
              <Loading />
            )
          }
        </Loaded>
      )}
    </Page>
  );
}

const entries = (r: ErrorReport) => Object.entries(r.models);

// -- lane markings -------------------------------------------------------------------------------

function Lanes({ r }: { r: ErrorReport }) {
  const models = entries(r);
  const [, first] = models[0]!;
  const coarse = r.label_ceiling.at(-1)!;
  const smallest = first.lanes.by_width[0]!;
  const total = first.lanes.by_width.reduce((n, w) => n + w.markings, 0);
  const bestScale = [...first.input_scales].sort((a, b) => b.miou - a.miou)[0]!;
  const gain = bestScale.change_from_native?.[LANE];
  return (
    <>
      <Section title="Why lane markings score lowest">
        <ol className="grid gap-x-10 gap-y-6 md:grid-cols-2">
          <Finding n={1} title="The network’s output grid is too coarse">
            Both models predict on a {sizeLabel(coarse.output_size)} grid and enlarge the result.
            Shrinking and enlarging the <em>true labels</em> the same way already drops lane IoU to{" "}
            <b>{score(coarse.iou[LANE])}</b>. The models reach {score(first.per_class[LANE]!.iou)}.
          </Finding>
          <Finding n={2} title="Most markings are a few pixels wide">
            {num(smallest.markings)} of {num(total)} markings are at most 4 px wide, less than two
            network pixels. {modelTitle(models[0]![0])} finds <b>{percent(smallest.found_share, 0)}</b>{" "}
            of them.
          </Finding>
          <Finding n={3} title="Missed markings become road">
            <b>{percent(first.lanes.missed_as.road, 0)}</b> of missed marking pixels are predicted as
            road. {modelTitle(models[0]![0])} paints only{" "}
            {percent(first.lanes.predicted_to_true_area, 0)} of the true marking area, so it misses
            markings more than it invents them.
          </Finding>
          {gain && (
            <Finding n={4} title="A larger input helps without retraining">
              The same weights at {sizeLabel(bestScale.input_size)} gain{" "}
              <b>{signed(gain.value)}</b> lane IoU (95% interval {signed(gain.ci95[0])} to{" "}
              {signed(gain.ci95[1])}) on validation. This has not been checked on the test split.
            </Finding>
          )}
        </ol>
      </Section>

      <Section
        title="What can be gained from resolution?"
        note="The same trained weights at four input sizes. Too large an input makes the other classes worse, because objects no longer have the size seen in training."
      >
        <div className="grid gap-5 lg:grid-cols-2">
          {[
            { title: "Lane marking IoU", pick: (s: ModelErrors["input_scales"][0]) => s.iou[LANE]! },
            { title: "mIoU over all classes", pick: (s: ModelErrors["input_scales"][0]) => s.miou },
          ].map(({ title, pick }) => {
            const all = models.flatMap(([, m]) => m.input_scales.map(pick));
            return (
              <Panel key={title} title={title}>
                <XYChart
                  title={`${title} by input scale`}
                  line
                  x={{ label: "Input scale per side", domain: [0.65, 2.1], format: (v) => `${num(v, 2)}×` }}
                  y={{
                    label: title,
                    domain: [Math.min(...all) - 0.02, Math.max(...all) + 0.02],
                    format: (v) => num(v, 2),
                  }}
                  series={models.map(([id, m]) => ({
                    ...seriesFor(id),
                    points: m.input_scales.map((s) => ({
                      x: s.scale,
                      y: pick(s),
                      name: `${modelTitle(id)}, ${sizeLabel(s.input_size)}`,
                    })),
                  }))}
                />
              </Panel>
            );
          })}
        </div>
      </Section>

      <Section title="Which markings are missed?">
        <div className="grid gap-5 lg:grid-cols-2">
          <Panel
            title="By width"
            note="Share of markings where at least half the pixels are found. Width is measured at the widest point, in image pixels."
          >
            <Bars
              max={1}
              rows={first.lanes.by_width.map((w, i) => ({
                key: w.label,
                label: (
                  <span className="whitespace-nowrap">
                    {w.label} <span className="num text-faint">({num(w.markings)})</span>
                  </span>
                ),
                values: models.map(([id, m]) => ({
                  series: seriesFor(id),
                  value: m.lanes.by_width[i]!.found_share,
                  text: percent(m.lanes.by_width[i]!.found_share, 0),
                })),
              }))}
            />
          </Panel>
          <Panel
            title="By height in the frame"
            note="Share of marking pixels found. Markings near the middle of the frame are usually further away."
          >
            <Bars
              max={1}
              rows={first.lanes.by_row
                .map((row, i) => ({ row, i }))
                .filter(({ row }) => row.pixel_share > 0.005)
                .map(({ row, i }) => ({
                  key: row.from_top,
                  label: `${row.from_top} from top`,
                  values: models.map(([id, m]) => ({
                    series: seriesFor(id),
                    value: m.lanes.by_row[i]!.recall,
                    text: percent(m.lanes.by_row[i]!.recall, 0),
                  })),
                }))}
            />
          </Panel>
        </div>
      </Section>

      <Section
        title="Is it only a matter of exact edges?"
        note="Precision and recall when a pixel also counts if it lies within a few pixels of a marking. Precision rises quickly, so most predicted markings are real but slightly off. Recall stays lower, so many markings are missed altogether."
      >
        <TableWrap label="Lane precision and recall by tolerance">
          <table className="w-full">
            <thead>
              <tr>
                <th scope="col" className={TH}>
                  Tolerance
                </th>
                {models.flatMap(([id]) =>
                  ["precision", "recall"].map((k) => (
                    <th key={id + k} scope="col" className={`${TH} text-right`}>
                      {modelTitle(id)} {k}
                    </th>
                  )),
                )}
              </tr>
            </thead>
            <tbody>
              {first.lanes.tolerance.map((t, i) => (
                <tr key={t.px}>
                  <th scope="row" className={`${TD} text-left font-normal`}>
                    {t.px === 0 ? "Exact pixel" : `${t.px} px`}
                  </th>
                  {models.flatMap(([id, m]) =>
                    (["precision", "recall"] as const).map((k) => (
                      <td key={id + k} className={`${TD} text-right`}>
                        {percent(m.lanes.tolerance[i]![k])}
                      </td>
                    )),
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
      </Section>
    </>
  );
}

function Finding({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <li className="grid grid-cols-[1.5rem_1fr] gap-x-3">
      <span className="num text-faint">{n}</span>
      <div>
        <h3 className="font-medium">{title}</h3>
        <p className="mt-1 text-sm text-soft [&_b]:font-semibold [&_b]:text-ink">{children}</p>
      </div>
    </li>
  );
}

// -- image browser -------------------------------------------------------------------------------

const PER_PAGE = 12;
const LAYERS = [
  { value: "errors", label: "Errors" },
  { value: "prediction", label: "Prediction" },
  { value: "truth", label: "True label" },
  { value: "entropy", label: "Uncertainty" },
  { value: "image", label: "Photo" },
] as const;
type Layer = (typeof LAYERS)[number]["value"];

const RANGES = [
  { value: "0-1", label: "All scores" },
  { value: "0-0.5", label: "Below 0.5" },
  { value: "0.5-0.8", label: "0.5 to 0.8" },
  { value: "0.8-1", label: "Above 0.8" },
];

function Images({ report, classes }: { report: ErrorReport; classes: ClassInfo[] }) {
  const ids = Object.keys(report.models);
  const [params, setParams] = useSearchParams();
  const [layer, setLayer] = useState<Layer>("errors");
  const [open, setOpen] = useState<ErrorImage>();
  const get = (k: string, fallback: string) => params.get(k) ?? fallback;
  const state = {
    model: get("model", ids[0]!),
    sort: get("sort", "miou"),
    order: get("order", "asc"),
    contains: get("contains", ""),
    range: get("range", "0-1"),
  };
  const page = Math.max(1, Number(params.get("page")) || 1);
  const set = (change: Record<string, string>) =>
    setParams((current) => {
      const next = new URLSearchParams(current);
      for (const [k, v] of Object.entries(change)) if (v) next.set(k, v); else next.delete(k);
      if (!("page" in change)) next.delete("page");
      return next;
    });
  const [low, high] = (RANGES.find((r) => r.value === state.range) ?? RANGES[0]!).value
    .split("-")
    .map(Number);
  const images = useErrorImages({
    model: state.model,
    sort: state.sort,
    order: state.order,
    contains: state.contains,
    min_value: low,
    max_value: high,
    limit: PER_PAGE,
    offset: (page - 1) * PER_PAGE,
  });
  const value = (i: ErrorImage) =>
    state.sort in i.iou ? i.iou[state.sort] : (i as unknown as Record<string, number>)[state.sort];

  return (
    <>
      <div className="mb-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <Select
          label="Model"
          value={state.model}
          onChange={(v) => set({ model: v })}
          options={ids.map((i) => ({ value: i, label: modelTitle(i) }))}
        />
        <Select
          label="Rank by"
          value={state.sort}
          onChange={(v) => set({ sort: v })}
          options={[
            { value: "miou", label: "Mean IoU" },
            ...classes.map((c) => ({ value: c.name, label: `${c.name} IoU` })),
            { value: "mean_entropy", label: "Uncertainty" },
            { value: "disagreement", label: "Model disagreement" },
          ]}
        />
        <Select
          label="Order"
          value={state.order}
          onChange={(v) => set({ order: v })}
          options={[
            { value: "asc", label: "Lowest first" },
            { value: "desc", label: "Highest first" },
          ]}
        />
        <Select
          label="Score range"
          value={state.range}
          onChange={(v) => set({ range: v })}
          options={RANGES}
        />
        <Select
          label="Must contain"
          value={state.contains}
          onChange={(v) => set({ contains: v })}
          options={[
            { value: "", label: "Any class" },
            ...classes.map((c) => ({ value: c.name, label: c.name })),
          ]}
        />
      </div>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
        <Segmented
          label="Show"
          hideLabel
          value={layer}
          onChange={setLayer}
          options={LAYERS.map((l) => ({ ...l }))}
        />
        <p className="num text-sm text-soft" aria-live="polite">
          {num(images.data?.total)} images
        </p>
      </div>
      {DEMO && (
        <p className="mb-4 text-sm text-soft">
          The demo holds the best and worst images of each model plus a random selection, not all{" "}
          {num(report.images)}.
        </p>
      )}
      <Loaded query={images} className="h-[32rem]">
        {({ items, total }) =>
          items.length === 0 ? (
            <Empty title="No image matches these filters" />
          ) : (
            <>
              <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {items.map((i, k) => (
                  <li key={i.name}>
                    <button
                      type="button"
                      onClick={() => setOpen(i)}
                      className="block w-full rounded-lg text-left"
                    >
                      <img
                        src={i.urls[layer]}
                        alt={`Open image ranked ${(page - 1) * PER_PAGE + k + 1},`}
                        width="480"
                        height="360"
                        loading="lazy"
                        className="aspect-[1164/874] w-full rounded-lg bg-panel transition-opacity duration-150 hover:opacity-85"
                      />
                      <span className="num mt-2 flex justify-between text-sm">
                        <span className="text-soft">
                          {state.sort === "miou" ? "Mean IoU" : state.sort.replace("mean_entropy", "uncertainty")}
                        </span>
                        <span>{score(value(i))}</span>
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
              <div className="mt-6 flex items-center justify-between">
                <p className="num text-sm text-soft">
                  Page {page} of {Math.ceil(total / PER_PAGE)}
                </p>
                <div className="flex gap-2">
                  <Button disabled={page === 1} onClick={() => set({ page: String(page - 1) })}>
                    Previous
                  </Button>
                  <Button
                    disabled={page * PER_PAGE >= total}
                    onClick={() => set({ page: String(page + 1) })}
                  >
                    Next
                  </Button>
                </div>
              </div>
            </>
          )
        }
      </Loaded>
      {open && (
        <ImageDialog
          image={open}
          model={state.model}
          classes={classes}
          onClose={() => setOpen(undefined)}
        />
      )}
    </>
  );
}

function ImageDialog({
  image,
  model,
  classes,
  onClose,
}: {
  image: ErrorImage;
  model: string;
  classes: ClassInfo[];
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = dialog.current;
    d?.showModal();
    return () => d?.close();
  }, []);
  return (
    <dialog
      ref={dialog}
      aria-labelledby="image-title"
      onClose={onClose}
      onClick={(e) => e.target === e.currentTarget && onClose()}
      className="m-auto max-h-[94dvh] w-[min(70rem,calc(100vw-1.5rem))] overflow-y-auto overscroll-contain rounded-lg border border-line-strong bg-panel p-4 text-ink backdrop:bg-black/70 sm:p-6"
    >
      <div className="mb-4 flex items-start justify-between gap-4">
        <div className="min-w-0">
          <h2 id="image-title" className="font-semibold">
            {modelTitle(model)}, mean IoU {score(image.miou)}
          </h2>
          <p className="text-[0.8125rem] break-all text-faint">{image.name}</p>
        </div>
        <Button onClick={onClose}>Close</Button>
      </div>
      <div className="grid gap-3 sm:grid-cols-2">
        {(
          [
            ["image", "Photo"],
            ["truth", "True label"],
            ["prediction", "Prediction"],
            ["errors", "Wrong pixels (orange)"],
          ] as const
        ).map(([key, label]) => {
          const url = image.urls[key]!;
          return (
            <figure key={key}>
              <img
                src={`${url}${url.includes("?") ? "&" : "?"}width=900`}
                alt={label}
                width="900"
                height="676"
                className="aspect-[1164/874] w-full rounded bg-raised"
              />
              <figcaption className="mt-1 text-sm text-soft">{label}</figcaption>
            </figure>
          );
        })}
      </div>
      <ul className="mt-5 flex flex-wrap gap-x-6 gap-y-2 text-sm">
        {classes.map((c) => (
          <li key={c.id} className="flex items-center gap-2">
            <Swatch color={c.color} />
            {c.name}
            <span className="num text-soft">
              {image.iou[c.name] === null ? "absent" : score(image.iou[c.name])}
            </span>
          </li>
        ))}
      </ul>
    </dialog>
  );
}

// -- confusion, location, imbalance --------------------------------------------------------------

function useModelChoice(r: ErrorReport) {
  const ids = Object.keys(r.models);
  const [id, setId] = useState(ids[0]!);
  const control = (
    <Segmented
      label="Model"
      hideLabel
      value={id}
      onChange={setId}
      options={ids.map((i) => ({ value: i, label: modelTitle(i) }))}
    />
  );
  return { id, model: r.models[id]!, control };
}

function Classes({ r, data }: { r: ErrorReport; data: Evaluation }) {
  const { id, model, control } = useModelChoice(r);
  const [shown, setShown] = useState("all");
  const names = data.classes.map((c) => c.name);
  const cells = model.heatmap.classes[shown]!;
  const max = Math.max(...cells.flat());
  return (
    <>
      <Section title="What is confused with what?" aside={control}>
        <Panel>
          <ConfusionTable matrix={model.confusion_matrix} names={names} />
        </Panel>
      </Section>
      <Section
        title="Where in the frame?"
        note={`Share of wrong pixels at each position, averaged over ${num(r.images)} images.`}
      >
        <div className="grid items-start gap-5 lg:grid-cols-[1.2fr_1fr]">
          <Panel>
            <div className="mb-4 max-w-60">
              <Select
                label="True class"
                value={shown}
                onChange={setShown}
                options={[
                  { value: "all", label: "All classes" },
                  ...names.map((n) => ({ value: n, label: n })),
                ]}
              />
            </div>
            <FrameHeatmap
              cells={cells}
              max={max}
              label={`Error rate by position for ${modelTitle(id)}, ${shown}. The highest cell is ${percent(max)}.`}
            />
            <RampKey low="0%" high={percent(max)} />
          </Panel>
          <Panel
            title="Is rarity the problem?"
            note="Each class’s share of all pixels next to its IoU. Movable is also rare but scores far higher, so imbalance alone does not explain lane markings."
          >
            <table className="w-full text-sm">
              <thead>
                <tr className="text-faint">
                  <th scope="col" className="pb-2 text-left font-normal">
                    Class
                  </th>
                  <th scope="col" className="pb-2 text-right font-normal">
                    Pixels
                  </th>
                  <th scope="col" className="pb-2 text-right font-normal">
                    IoU
                  </th>
                  <th scope="col" className="pb-2 text-right font-normal">
                    Painted area
                  </th>
                </tr>
              </thead>
              <tbody>
                {data.classes.map((c) => {
                  const m = model.per_class[c.name]!;
                  return (
                    <tr key={c.id}>
                      <th scope="row" className="py-1.5 text-left font-normal">
                        <span className="flex items-center gap-2">
                          <Swatch color={c.color} />
                          {c.name}
                        </span>
                      </th>
                      <td className="text-right">{percent(r.dataset_pixel_share[c.name])}</td>
                      <td className="text-right">{score(m.iou)}</td>
                      <td className="text-right">
                        {percent(m.predicted_pixels / m.support_pixels, 0)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="mt-3 text-[0.8125rem] text-faint">
              Painted area is predicted pixels relative to true pixels. Below 100% means the class is
              under-predicted.
            </p>
          </Panel>
        </div>
      </Section>
      <Disagreement r={r} />
    </>
  );
}

function Disagreement({ r }: { r: ErrorReport }) {
  const d = r.disagreement;
  if (!d) return null;
  const [a, b] = [modelTitle(d.a), modelTitle(d.b)];
  return (
    <Section
      title="Where the two models disagree"
      note={`They differ on ${percent(d.all.differ)} of pixels. About ${percent(d.a_errors_shared, 0)} of ${a}’s wrong pixels are also wrong for ${b}, which points at the data and resolution more than at either architecture.`}
    >
      <TableWrap label="Disagreement by true class">
        <table className="w-full">
          <thead>
            <tr>
              {["True class", "Models differ", "Right when they agree", `Only ${a} right`, `Only ${b} right`, "Neither right"].map(
                (h, i) => (
                  <th key={h} scope="col" className={`${TH} ${i ? "text-right" : ""}`}>
                    {h}
                  </th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {[["All pixels", d.all] as const, ...Object.entries(d.by_true_class)].map(([name, o]) => (
              <tr key={name}>
                <th scope="row" className={`${TD} text-left font-normal`}>
                  {name}
                </th>
                {[o.differ, o.accuracy_when_agree, o.only_a_right, o.only_b_right, o.neither_right].map(
                  (v, i) => (
                    <td key={i} className={`${TD} text-right`}>
                      {percent(v)}
                    </td>
                  ),
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <p className="mt-2 text-sm text-faint">
        The last three columns split the pixels where the models differ, so they add up to 100%.
      </p>
    </Section>
  );
}

// -- boundaries and uncertainty ------------------------------------------------------------------

function Uncertainty({ r, data }: { r: ErrorReport; data: Evaluation }) {
  const models = entries(r);
  const [, first] = models[0]!;
  const [tolerance, setTolerance] = useState("1");
  const near = first.edge_distance.slice(0, 2);
  return (
    <>
      <Section
        title="Are mistakes concentrated at edges?"
        note={`Yes. Pixels within 4 px of a class edge are ${percent(near.reduce((s, e) => s + e.pixel_share, 0), 0)} of the image but ${percent(near.reduce((s, e) => s + e.error_share, 0), 0)} of ${modelTitle(models[0]![0])}’s errors.`}
      >
        <div className="grid gap-5 lg:grid-cols-2">
          <Panel title="Error rate by distance to the nearest true edge">
            <Bars
              max={Math.max(...models.flatMap(([, m]) => m.edge_distance.map((e) => e.error_rate ?? 0)))}
              rows={first.edge_distance.map((e, i) => ({
                key: e.label,
                label: <span className="whitespace-nowrap">{e.label}</span>,
                values: models.map(([id, m]) => ({
                  series: seriesFor(id),
                  value: m.edge_distance[i]!.error_rate,
                  text: percent(m.edge_distance[i]!.error_rate),
                })),
              }))}
            />
          </Panel>
          <Panel
            title="Boundary F1 by class"
            note="How closely predicted outlines follow the true ones. A network pixel is about 2.3 image pixels."
          >
            <div className="mb-4">
              <Segmented
                label="Tolerance"
                value={tolerance}
                onChange={setTolerance}
                options={first.boundary.tolerances_px.map((t, i) => ({
                  value: String(i),
                  label: `${t} px`,
                }))}
              />
            </div>
            <Bars
              max={1}
              rows={data.classes.map((c) => ({
                key: c.name,
                label: c.name,
                values: models.map(([id, m]) => {
                  const f1 = m.boundary.f1[c.name]![Number(tolerance)] ?? null;
                  return { series: seriesFor(id), value: f1, text: score(f1) };
                }),
              }))}
            />
          </Panel>
        </div>
      </Section>
      <Section
        title="Do the models know when they are wrong?"
        note="Uncertainty is the entropy of the softmax output. AUROC is the chance that a wrong pixel looks more uncertain than a right one: 0.5 is no better than guessing, 1 is perfect."
      >
        <div className="grid gap-5 lg:grid-cols-2">
          <Panel
            title="Error detection (AUROC) by true class"
            note="Weakest for lane markings: missed markings are often confidently called road."
          >
            <Bars
              max={1}
              rows={[
                { key: "all", label: <span className="text-ink">all pixels</span>, pick: (m: ModelErrors) => m.uncertainty.auroc },
                ...data.classes.map((c) => ({
                  key: c.name,
                  label: c.name as React.ReactNode,
                  pick: (m: ModelErrors) => m.uncertainty.auroc_by_class[c.name] ?? null,
                })),
              ].map(({ key, label, pick }) => ({
                key,
                label,
                values: models.map(([id, m]) => ({
                  series: seriesFor(id),
                  value: pick(m),
                  text: score(pick(m)),
                })),
              }))}
            />
          </Panel>
          <Panel
            title="Error left after setting uncertain pixels aside"
            note="If the most uncertain pixels went to a person, how many mistakes would remain?"
          >
            <XYChart
              title="Remaining error rate by share of pixels set aside"
              line
              x={{ label: "Pixels set aside", domain: [0, 0.2], format: (v) => percent(v, 0) }}
              y={{
                label: "Error rate on the rest",
                domain: [0, 1.1 * Math.max(...models.map(([, m]) => m.uncertainty.rejection[0]!.error_rate))],
                format: (v) => percent(v, 1),
              }}
              series={models.map(([id, m]) => ({
                ...seriesFor(id),
                points: thin(m.uncertainty.rejection.filter((p) => p.rejected <= 0.2)).map((p) => ({
                  x: p.rejected,
                  y: p.error_rate,
                })),
              }))}
            />
          </Panel>
        </div>
      </Section>
      <Calibration data={data} ids={models.map(([id]) => id)} />
    </>
  );
}

/** Keep every other point, so the markers on a curve stay separate. */
const thin = <T,>(points: T[]) => points.filter((_, i) => i % 2 === 0);

function Calibration({ data, ids }: { data: Evaluation; ids: string[] }) {
  const found = data.models
    .filter((m) => ids.includes(m.id) && m.val)
    .map((m) => ({ id: m.id, metrics: m.val as unknown as Metrics }));
  if (!found.length) return null;
  return (
    <Section
      title="Is the confidence honest?"
      note={`On a perfect line, pixels predicted with 80% confidence are right 80% of the time. Calibration error: ${found
        .map((f) => `${modelTitle(f.id)} ${num(f.metrics.calibration.ece, 4)}`)
        .join(", ")}. This holds for images like these, not for new conditions.`}
    >
      <Panel>
        <div className="mx-auto max-w-2xl">
          <XYChart
            title="Accuracy by confidence"
            line
            x={{ label: "Confidence", domain: [0.2, 1], format: (v) => percent(v, 0) }}
            y={{ label: "Accuracy", domain: [0, 1], format: (v) => percent(v, 0) }}
            series={[
              {
                id: "ideal",
                label: "Perfect calibration",
                color: "var(--color-line-strong)",
                points: [
                  { x: 0.2, y: 0.2 },
                  { x: 1, y: 1 },
                ],
              },
              ...found.map((f) => ({
                ...seriesFor(f.id),
                points: f.metrics.calibration.bins
                  .filter((b) => b.pixels > 1000)
                  .map((b) => ({ x: b.mean_confidence!, y: b.accuracy! })),
              })),
            ]}
          />
        </div>
      </Panel>
    </Section>
  );
}

// -- robustness ----------------------------------------------------------------------------------

function RobustnessView() {
  const robustness = useRobustness();
  return (
    <Loaded query={robustness} className="h-96">
      {(r) => <RobustnessResults r={r} />}
    </Loaded>
  );
}

function RobustnessResults({ r }: { r: Robustness }) {
  const [target, setTarget] = useState("miou");
  const ids = Object.keys(r.models);
  const clean = (id: string) => pickScore(r.models[id]!.clean, target);
  const classes = Object.keys(r.models[ids[0]!]!.clean.iou);
  return (
    <>
      <div className="mb-8 rounded-lg border border-warn/40 bg-warn/8 px-4 py-3 text-sm">
        <strong className="font-semibold">Synthetic experiment.</strong> These effects were applied by
        software to {num(r.images)} validation photos. They show sensitivity to image degradation, not
        performance in real rain, fog or darkness.
      </div>
      <Section
        title="Score as the image gets worse"
        note={"Three increasing strengths per effect. Every condition uses the same photos."}
        aside={
          <div className="w-52">
            <Select
              label="Measure"
              value={target}
              onChange={setTarget}
              options={[
                { value: "miou", label: "Mean IoU" },
                ...classes.map((c) => ({ value: c, label: `${c} IoU` })),
              ]}
            />
          </div>
        }
      >
        <div className="grid gap-5 sm:grid-cols-2 xl:grid-cols-3">
          {Object.entries(r.corruptions).map(([name, info]) => (
            <Panel key={name}>
              <h3 className="font-medium">{capital(name).replace("Jpeg", "JPEG")}</h3>
              <p className="mt-0.5 min-h-10 text-sm text-soft">{info.description}</p>
              <img
                src={`${DEMO ? "/demo/robustness" : "/api/robustness/examples"}/${name.replaceAll(" ", "_")}${DEMO ? ".jpg" : ""}`}
                alt={`A validation photo with ${name}, middle strength`}
                width="480"
                height="360"
                loading="lazy"
                className="my-4 aspect-[1164/874] w-full rounded bg-raised"
              />
              <Bars
                legend={ids.length > 1}
                max={1}
                rows={info.levels.map((level, s) => ({
                  key: String(level),
                  label: <span className="num">{level}</span>,
                  values: ids.map((id) => {
                    const row = r.models[id]!.corrupted[name]![s]!;
                    const change = row.change?.[target];
                    return {
                      series: seriesFor(id),
                      value: pickScore(row, target),
                      text: score(pickScore(row, target)),
                      detail: change
                        ? `${signed(change.value)} against clean, 95% interval ${signed(change.ci95[0])} to ${signed(change.ci95[1])}`
                        : undefined,
                    };
                  }),
                }))}
              />
              <p className="mt-3 text-[0.8125rem] text-faint">
                Rows: {info.unit}. Clean: {ids.map((id) => score(clean(id))).join(" and ")}.
              </p>
            </Panel>
          ))}
        </div>
      </Section>
      <RobustnessDifference r={r} />
    </>
  );
}

/** Which model loses less? Only meaningful because both saw exactly the same images. */
function RobustnessDifference({ r }: { r: Robustness }) {
  const rows = r.first_minus_second;
  const [a, b] = Object.keys(r.models).map(modelTitle);
  if (!rows || !a || !b) return null;
  const strongest = rows.filter((x) => x.severity === null || x.severity === 3);
  const reach = 1.05 * Math.max(...strongest.flatMap((x) => x.ci95.map(Math.abs)));
  const clear = strongest.filter((x) => x.severity === 3 && x.ci95[0] > 0).length;
  const total = strongest.filter((x) => x.severity === 3).length;
  const [idA, idB] = Object.keys(r.models) as [string, string];
  return (
    <Section
      title="Does one model hold up better?"
      note={`At the strongest level, ${a} scores clearly higher on ${clear} of ${total} effects. Each model was trained once and neither saw these effects in training at this strength, so treat this as a lead to check, not a verdict.`}
    >
      <Panel note={`mIoU of ${a} minus ${b}, with 95% intervals`}>
        <Intervals
          zero
          domain={[-reach, reach]}
          ends={[`${b} better`, `${a} better`]}
          rows={strongest.map((x) => ({
            key: x.corruption,
            label: x.severity === null ? "unmodified photos" : x.corruption,
            value: x.value,
            low: x.ci95[0],
            high: x.ci95[1],
            text: signed(x.value),
            color: x.ci95[0] > 0 ? seriesFor(idA).color : x.ci95[1] < 0 ? seriesFor(idB).color : undefined,
          }))}
        />
      </Panel>
    </Section>
  );
}

const pickScore = (row: { miou: number; iou: Record<string, number | null> }, target: string) =>
  target === "miou" ? row.miou : (row.iou[target] ?? null);
