import { Link } from "react-router";
import { Hero } from "../components/hero";
import type { Benchmark, Metrics } from "../api/artifacts";
import { DEMO, type Evaluation, type ModelCard } from "../api/client";
import { useEvaluation, useHistory } from "../api/queries";
import { HistoryRows } from "../components/history";
import { Intervals } from "../components/charts";
import {
  Empty,
  Facts,
  Loaded,
  Page,
  Panel,
  Section,
  Swatch,
} from "../components/ui";
import { ms, num, percent, score, sizeLabel } from "../lib/format";
import { modelColor } from "../lib/models";
import { useCountUp } from "../lib/scroll";

const HEADLINE = "Every pixel of the drive, labelled.";

export function Overview() {
  const evaluation = useEvaluation();
  const recent = useHistory({ limit: 5 });
  return (
    <Page title={HEADLINE} hero={<Hero title={HEADLINE} />}>
      <Loaded query={evaluation} className="h-96">
        {(data) => <Measured data={data} />}
      </Loaded>
      <Section
        title="Recent analyses"
        aside={
          <Link to="/history" className="text-sm text-soft underline underline-offset-4 hover:text-ink">
            View all history
          </Link>
        }
      >
        <Loaded query={recent}>
          {(page) =>
            page.items.length ? (
              <HistoryRows items={page.items} />
            ) : (
              <Empty title="Nothing analysed yet">
                Results of image, video and comparison runs will be listed here.
              </Empty>
            )
          }
        </Loaded>
      </Section>
    </Page>
  );
}

const val = (m: ModelCard) => m.val as unknown as Metrics | null;
const test = (m: ModelCard) => m.test as unknown as Metrics | null;
const bench = (m: ModelCard, device: string) =>
  m.benchmarks[device] as unknown as Benchmark | undefined;

const SPECS: { label: string; value: (m: ModelCard) => string }[] = [
  { label: "Test mIoU", value: (m) => score(test(m)?.miou) },
  { label: "Val mIoU", value: (m) => score(val(m)?.miou) },
  { label: "GPU", value: (m) => ms(bench(m, "cuda")?.latency.total.mean_ms) },
  { label: "CPU", value: (m) => ms(bench(m, "cpu")?.latency.total.mean_ms) },
  { label: "Parameters", value: (m) => (m.parameters ? `${num(m.parameters / 1e6, 1)} M` : "n/a") },
  { label: "Input", value: (m) => sizeLabel(m.input_size) },
];

function ModelName({ model: m }: { model: ModelCard }) {
  return (
    <>
      <span
        aria-hidden
        className="mb-2 block h-1 w-6 rounded-full"
        style={{ background: modelColor(m.id) }}
      />
      <span className="block text-sm font-medium text-ink">{m.title}</span>
      <span className="mt-0.5 block text-xs font-normal text-faint">
        {m.architecture}
        {!DEMO && !m.available && ", checkpoint not on this computer"}
      </span>
    </>
  );
}

/** Models as columns when there is room for them, one block per model when there is not. */
function ModelTable({ models }: { models: ModelCard[] }) {
  const cell = "border-t border-line px-2.5 py-2.5 first:pl-4 last:pr-4";
  return (
    <div data-reveal className="@container">
      <div className="overflow-hidden rounded-2xl border border-line bg-panel">
        <table className="hidden w-full table-fixed text-[0.8125rem] @min-[34rem]:table @3xl:text-sm">
          <caption className="sr-only">Accuracy, speed and size of each model</caption>
          <colgroup>
            <col className="w-[6.75rem] @3xl:w-36" />
          </colgroup>
          <thead>
            <tr>
              <td />
              {models.map((m) => (
                <th key={m.id} scope="col" className="px-2.5 pt-4 pb-3 text-left align-top last:pr-4">
                  <ModelName model={m} />
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {SPECS.map((spec) => (
              <tr key={spec.label} className="transition-colors duration-150 hover:bg-raised/60">
                <th scope="row" className={`${cell} text-left font-medium text-faint`}>
                  {spec.label}
                </th>
                {models.map((m) => (
                  <td key={m.id} className={cell}>
                    {spec.value(m)}
                  </td>
                ))}
              </tr>
            ))}
            <tr>
              <th scope="row" className={`${cell} text-left align-top font-medium text-faint`}>
                Licence
              </th>
              {models.map((m) => (
                <td key={m.id} className={`${cell} align-top text-xs break-words text-soft`}>
                  {m.weights_license?.replaceAll("/", "/\u200b") ?? "n/a"}
                </td>
              ))}
            </tr>
          </tbody>
        </table>

        <ul className="divide-y divide-line @min-[34rem]:hidden">
          {models.map((m) => (
            <li key={m.id} className="p-4">
              <h3>
                <ModelName model={m} />
              </h3>
              <dl className="mt-3 grid grid-cols-3 gap-x-3 gap-y-3">
                {SPECS.map((spec) => (
                  <div key={spec.label}>
                    <dt className="text-xs text-faint">{spec.label}</dt>
                    <dd className="num text-sm">{spec.value(m)}</dd>
                  </div>
                ))}
              </dl>
              {m.weights_license && (
                <p className="mt-3 text-xs text-soft">Licence: {m.weights_license}</p>
              )}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}

function CountUp({ text }: { text: string }) {
  return <span ref={useCountUp(text)}>{text}</span>;
}

/** The headline numbers, read from the stored results. A value that is missing is left out. */
function Stats({ data }: { data: Evaluation }) {
  const mine = ["segformer_b0", "deeplabv3plus"]
    .map((id) => data.models.find((m) => m.id === id))
    .filter((m): m is ModelCard => !!m);
  const scores = mine.flatMap((m) => test(m)?.miou ?? []);
  const times = mine.flatMap((m) => bench(m, "cuda")?.latency.total.mean_ms ?? []);
  const stats: [string, string][] = [];
  if (scores.length) stats.push([score(Math.max(...scores)), "test mIoU, the better of my two models"]);
  if (times.length) stats.push([ms(Math.min(...times)), "per full frame on a laptop GPU"]);
  if (data.dataset.pairs) stats.push([num(data.dataset.pairs), "labelled dashcam photos"]);
  if (data.dataset.devices) stats.push([num(data.dataset.devices), "different cars they came from"]);
  if (!stats.length) return null;
  return (
    <dl className="mb-16 grid grid-cols-2 gap-x-6 gap-y-10 border-b border-line pb-14 lg:grid-cols-4 lg:pt-4">
      {stats.map(([value, label]) => (
        <div key={label} data-reveal className="flex flex-col-reverse justify-end gap-2">
          <dt className="max-w-[22ch] text-sm text-faint">{label}</dt>
          <dd className="num text-[2.6rem] leading-none tracking-[-0.035em] sm:text-6xl">
            <CountUp text={value} />
          </dd>
        </div>
      ))}
    </dl>
  );
}

function Measured({ data }: { data: Evaluation }) {
  const scored = data.models.filter(test);
  const bounds = scored.flatMap((m) => test(m)!.bootstrap_95ci.miou);
  const { dataset } = data;
  const largest = Math.max(...Object.values(dataset.class_pixel_share), 0.01);
  return (
    <>
      <Stats data={data} />
      <Section
        title="Models"
        note="mIoU is accuracy from 0 to 1. Times are for one full frame, 1164×874."
      >
        {data.models.length === 0 ? (
          <Empty title="No models or results found" />
        ) : (
          <ModelTable models={data.models} />
        )}
      </Section>

      <div className="mt-10 grid gap-5 lg:grid-cols-2">
        {scored.length > 0 && (
          <Panel
            title="Test accuracy"
            note="The bars show the 95% range, resampled by car."
            className="flex flex-col"
          >
            <Intervals
              domain={[Math.min(...bounds) - 0.01, Math.max(...bounds) + 0.01]}
              rows={scored.map((m) => {
                const t = test(m)!;
                return {
                  key: m.id,
                  label: m.title,
                  value: t.miou,
                  low: t.bootstrap_95ci.miou[0],
                  high: t.bootstrap_95ci.miou[1],
                  text: score(t.miou),
                  color: modelColor(m.id),
                };
              })}
            />
            <p className="mt-5 text-sm text-soft">
              My two models are too close to call. comma.ai’s scores higher, but it has probably
              seen most of these photos before.{" "}
              <Link to="/compare?view=accuracy" className="text-ink underline underline-offset-4">
                Compare them properly
              </Link>
            </p>
          </Panel>
        )}
        <Panel title="Dataset" note="comma10k (MIT), split so no car appears in both training and testing.">
          <Facts
            items={[
              ["Labelled images", num(dataset.pairs)],
              ["Recording devices", num(dataset.devices)],
              [
                "Train / validation / test",
                `${num(dataset.splits.train)} / ${num(dataset.splits.val)} / ${num(dataset.splits.test)}`,
              ],
            ]}
          />
          <h4 className="mt-5 mb-2 text-sm text-faint">Share of all pixels</h4>
          <ul className="space-y-1.5 text-sm">
            {data.classes.map((c) => (
              <li key={c.id} className="grid grid-cols-[8.5rem_1fr_3.5rem] items-center gap-3">
                <span className="flex items-center gap-2" title={c.description}>
                  <Swatch color={c.color} />
                  {c.name}
                </span>
                <span aria-hidden className="h-2.5">
                  <span
                    className="block h-full min-w-px rounded-r bg-soft"
                    style={{ width: `${(100 * (dataset.class_pixel_share[c.name] ?? 0)) / largest}%` }}
                  />
                </span>
                <span className="num text-right">{percent(dataset.class_pixel_share[c.name])}</span>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </>
  );
}
