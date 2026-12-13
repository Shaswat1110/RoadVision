import { Link } from "react-router";
import type { Benchmark, Metrics } from "../api/artifacts";
import { DEMO, type Evaluation, type ModelCard } from "../api/client";
import { useEvaluation, useHistory } from "../api/queries";
import { HistoryRows } from "../components/history";
import { Intervals } from "../components/charts";
import {
  ButtonLink,
  Empty,
  Facts,
  Loaded,
  Page,
  Panel,
  Section,
  Swatch,
  TD,
  TH,
  TableWrap,
} from "../components/ui";
import { ms, num, percent, score, sizeLabel } from "../lib/format";
import { modelColor } from "../lib/models";

export function Overview() {
  const evaluation = useEvaluation();
  const recent = useHistory({ limit: 5 });
  return (
    <Page
      title="Road-scene segmentation"
      lead="Label every pixel of recorded dashcam footage as road, lane marking, undrivable, movable or the car itself, then measure where the models fail."
      actions={
        <>
          <ButtonLink to="/image" variant="primary">
            Analyse an image
          </ButtonLink>
          <ButtonLink to="/video">Analyse a video</ButtonLink>
        </>
      }
    >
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

function Measured({ data }: { data: Evaluation }) {
  const scored = data.models.filter(test);
  const bounds = scored.flatMap((m) => test(m)!.bootstrap_95ci.miou);
  const { dataset } = data;
  const largest = Math.max(...Object.values(dataset.class_pixel_share), 0.01);
  return (
    <>
      <Section
        title="Models"
        note="Test scores come from stored evaluation runs. Latency is the mean for one 1164×874 frame."
      >
        {data.models.length === 0 ? (
          <Empty title="No models or results found" />
        ) : (
          <TableWrap label="Model table">
            <table className="w-full">
              <thead>
                <tr>
                  {["Model", "Parameters", "Input", "Val mIoU", "Test mIoU", "GPU", "CPU", "Weights licence"].map(
                    (h, i) => (
                      <th key={h} scope="col" className={`${TH} ${i && i < 7 ? "text-right" : ""}`}>
                        {h}
                      </th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {data.models.map((m) => (
                  <tr key={m.id}>
                    <th scope="row" className={`${TD} text-left font-normal`}>
                      <span className="flex items-center gap-2.5 font-medium whitespace-nowrap">
                        <span
                          aria-hidden
                          className="size-2.5 rounded-full"
                          style={{ background: modelColor(m.id) }}
                        />
                        {m.title}
                      </span>
                      <span className="block pl-5 text-[0.8125rem] whitespace-nowrap text-faint">
                        {m.architecture}
                        {!DEMO && !m.available && ", checkpoint not on this computer"}
                      </span>
                    </th>
                    <td className={`${TD} text-right whitespace-nowrap`}>
                      {m.parameters ? `${num(m.parameters / 1e6, 1)} M` : "n/a"}
                    </td>
                    <td className={`${TD} text-right`}>{sizeLabel(m.input_size)}</td>
                    <td className={`${TD} text-right`}>{score(val(m)?.miou)}</td>
                    <td className={`${TD} text-right`}>{score(test(m)?.miou)}</td>
                    <td className={`${TD} text-right whitespace-nowrap`}>
                      {ms(bench(m, "cuda")?.latency.total.mean_ms)}
                    </td>
                    <td className={`${TD} text-right whitespace-nowrap`}>
                      {ms(bench(m, "cpu")?.latency.total.mean_ms)}
                    </td>
                    <td className={`${TD} min-w-52 text-[0.8125rem] text-soft`}>{m.weights_license}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </TableWrap>
        )}
      </Section>

      <div className="mt-10 grid gap-5 lg:grid-cols-2">
        {scored.length > 0 && (
          <Panel
            title="Test accuracy"
            note="mIoU with 95% intervals from resampling recording devices"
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
              SegFormer-B0 and DeepLabV3+ overlap, so accuracy alone does not separate them. The
              comma.ai model probably trained on most of these test images.{" "}
              <Link to="/compare?view=accuracy" className="text-ink underline underline-offset-4">
                See the paired comparison
              </Link>
            </p>
          </Panel>
        )}
        <Panel title="Dataset" note="comma10k exterior images (MIT licence), split by recording device">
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
