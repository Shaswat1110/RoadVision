import type { SystemInfo } from "../api/client";
import { useSystem } from "../api/queries";
import { Facts, Loaded, Page, Panel, Section, TD, TH, TableWrap } from "../components/ui";
import { ms, num } from "../lib/format";
import { modelTitle } from "../lib/models";

const gb = (v: unknown, digits = 1) => (typeof v === "number" ? `${num(v, digits)} GB` : "n/a");

export default function SystemPage() {
  const system = useSystem();
  return (
    <Page
      title="System"
      lead="Read from this computer every 5 seconds. Values that cannot be read are shown as n/a."
      actions={
        <a
          href="/api/docs"
          className="inline-flex min-h-10 items-center rounded-md border border-line-strong bg-raised px-4 text-sm font-medium transition-colors duration-150 hover:border-faint"
        >
          API documentation
        </a>
      }
    >
      <Loaded query={system}>{(s) => <Details s={s} />}</Loaded>
    </Page>
  );
}

function Meter({ label, used, total, text }: { label: string; used: unknown; total: number; text: string }) {
  const known = typeof used === "number";
  return (
    <div>
      <div className="flex justify-between gap-4 text-sm">
        <span className="text-soft">{label}</span>
        <span className="num">{known ? text : "n/a"}</span>
      </div>
      <div
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={known ? Math.round((100 * used) / total) : 0}
        className="mt-1.5 h-1.5 overflow-hidden rounded bg-raised"
      >
        {known && (
          <div
            className="h-full origin-left bg-soft transition-transform duration-500"
            style={{ transform: `scaleX(${Math.min(1, used / total)})` }}
          />
        )}
      </div>
    </div>
  );
}

function Details({ s }: { s: SystemInfo }) {
  const { cpu, memory, gpu, storage } = s as SystemInfo & Record<string, Record<string, unknown>>;
  return (
    <>
      <h2 className="sr-only">Hardware</h2>
      <div className="grid gap-5 lg:grid-cols-2">
        <Panel title={gpu ? String(gpu.name) : "No CUDA GPU detected"}>
          {gpu ? (
            <div className="space-y-4">
              <Meter
                label="GPU load"
                used={gpu.utilization_percent}
                total={100}
                text={`${num(Number(gpu.utilization_percent))}%`}
              />
              <Meter
                label="GPU memory, all programs"
                used={gpu.memory_used_gb}
                total={Number(gpu.memory_total_gb)}
                text={`${gb(gpu.memory_used_gb)} of ${gb(gpu.memory_total_gb)}`}
              />
              <Facts
                items={[
                  ["Used by RoadVision models", gb(gpu.app_allocated_gb, 2)],
                  ["Temperature", gpu.temperature_c === null ? "n/a" : `${gpu.temperature_c} °C`],
                  ["Driver / CUDA", `${gpu.driver ?? "n/a"} / ${gpu.cuda ?? "n/a"}`],
                  ["bf16 support", gpu.bf16 ? "Yes" : "No"],
                ]}
              />
            </div>
          ) : (
            <p className="text-sm text-soft">Inference runs on the CPU.</p>
          )}
        </Panel>
        <Panel title="Processor and memory">
          <div className="space-y-4">
            <Meter
              label="CPU load"
              used={cpu.utilization_percent}
              total={100}
              text={`${num(Number(cpu.utilization_percent))}%`}
            />
            <Meter
              label="Memory, all programs"
              used={memory.used_gb}
              total={Number(memory.total_gb)}
              text={`${gb(memory.used_gb)} of ${gb(memory.total_gb)}`}
            />
            <Facts
              items={[
                ["Processor", String(cpu.name)],
                ["Cores", `${cpu.physical_cores} physical, ${cpu.logical_cores} logical`],
                ["Used by RoadVision", gb(memory.app_gb)],
                ["Stored results", gb(storage.results_gb, 2)],
                ["Free disk space", gb(storage.free_gb, 0)],
              ]}
            />
          </div>
        </Panel>
      </div>

      <Section title="Models" note="Models load on first use and stay in memory until others replace them.">
        <TableWrap label="Model table">
          <table className="w-full">
            <thead>
              <tr>
                {["Model", "Checkpoint", "ONNX export", "Loaded on", "Load time"].map((h) => (
                  <th key={h} scope="col" className={TH}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {s.models.map((m) => {
                const loaded = s.loaded_models.filter((l) => l.model === m.id);
                return (
                  <tr key={String(m.id)}>
                    <th scope="row" className={`${TD} text-left font-medium whitespace-nowrap`}>
                      {modelTitle(String(m.id))}
                    </th>
                    <td className={TD}>{num(Number(m.checkpoint_mb), 1)} MB</td>
                    <td className={TD}>{m.onnx ? "Verified" : "None"}</td>
                    <td className={TD}>
                      {loaded.map((l) => `${l.device}, ${l.backend}`).join("; ") || "Not loaded"}
                    </td>
                    <td className={TD}>
                      {loaded.map((l) => ms(Number(l.load_ms))).join("; ") || "n/a"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </TableWrap>
      </Section>

      <div className="mt-10 grid gap-5 lg:grid-cols-3">
        <Panel title="Inference backends">
          <Facts
            items={s.backends.map((b) => [
              b.id === "pytorch" ? "PyTorch" : "ONNX Runtime",
              b.available ? (b.devices as string[]).join(", ").toUpperCase() : "Not installed",
            ])}
          />
        </Panel>
        <Panel title="Limits">
          <Facts
            items={[
              ["Image upload", `${s.limits.max_image_mb} MB`],
              ["Image size", `${s.limits.max_image_megapixels} megapixels`],
              ["Video upload", `${s.limits.max_video_mb} MB`],
              ["Video length", `${s.limits.max_video_seconds} s`],
              ["Waiting jobs", num(s.limits.max_queued_jobs)],
            ]}
          />
        </Panel>
        <Panel title="Software">
          <Facts
            items={[["RoadVision", s.version], ["System", s.platform], ...Object.entries(s.packages)]}
          />
        </Panel>
      </div>
    </>
  );
}
