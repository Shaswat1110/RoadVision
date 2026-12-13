import { Download } from "lucide-react";
import { type ClassInfo, DEMO, type Evaluation, type ModelOutput } from "../api/client";
import { ms, percent, score, sizeLabel } from "../lib/format";
import { modelTitle } from "../lib/models";
import { Facts, Select, Swatch } from "./ui";

export interface RunOptions {
  model: string;
  backend: string;
  device: string;
  scale: string;
}

export const DEFAULT_RUN: RunOptions = {
  model: "",
  backend: "pytorch",
  device: "auto",
  scale: "1",
};

export function availableModels(evaluation: Evaluation) {
  return evaluation.models.filter((m) => m.available);
}

/** Model, runtime, device and input size, limited to combinations the server can run. */
export function RunControls({
  evaluation,
  devices,
  value,
  onChange,
}: {
  evaluation: Evaluation;
  devices: string[];
  value: RunOptions;
  onChange: (value: RunOptions) => void;
}) {
  const models = availableModels(evaluation);
  const model = models.find((m) => m.id === value.model) ?? models[0];
  const onnx = value.backend === "onnxruntime";
  const set = (change: Partial<RunOptions>) => {
    const next = { ...value, ...change };
    const card = models.find((m) => m.id === next.model);
    if (next.backend === "onnxruntime") {
      // The exported graph has one input size and the installed runtime is CPU only.
      if (!card?.backends.includes("onnxruntime")) next.backend = "pytorch";
      else {
        next.device = "auto";
        next.scale = "1";
      }
    }
    onChange(next);
  };
  if (DEMO)
    return (
      <div className="max-w-sm">
        <Select
          label="Model"
          value={model?.id ?? ""}
          onChange={(v) => set({ model: v })}
          options={models.map((m) => ({ value: m.id, label: m.title }))}
        />
      </div>
    );
  return (
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      <Select
        label="Model"
        value={model?.id ?? ""}
        onChange={(v) => set({ model: v })}
        options={models.map((m) => ({ value: m.id, label: m.title }))}
      />
      <Select
        label="Runtime"
        value={value.backend}
        onChange={(v) => set({ backend: v })}
        options={[
          { value: "pytorch", label: "PyTorch" },
          {
            value: "onnxruntime",
            label: "ONNX Runtime (CPU)",
            disabled: !model?.backends.includes("onnxruntime"),
          },
        ]}
      />
      <Select
        label="Device"
        value={onnx ? "cpu" : value.device}
        onChange={(v) => set({ device: v })}
        options={
          onnx
            ? [{ value: "cpu", label: "CPU" }]
            : [
                { value: "auto", label: "Automatic" },
                ...devices.map((d) => ({ value: d, label: d === "cuda" ? "GPU (CUDA)" : d.toUpperCase() })),
              ]
        }
      />
      <Select
        label="Input size"
        value={value.scale}
        onChange={(v) => set({ scale: v })}
        options={[
          { value: "0.75", label: "0.75×, faster", disabled: onnx },
          { value: "1", label: "1×, as trained" },
          { value: "1.5", label: "1.5×, slower", disabled: onnx },
          { value: "2", label: "2×, slowest", disabled: onnx },
        ]}
      />
    </div>
  );
}

const BACKEND: Record<string, string> = { pytorch: "PyTorch", onnxruntime: "ONNX Runtime" };

export function RunFacts({ output, extra = [] }: {
  output: ModelOutput;
  extra?: [string, string][];
}) {
  return (
    <Facts
      items={[
        ["Model", modelTitle(output.model)],
        ["Runs on", `${BACKEND[output.backend]}, ${output.device.toUpperCase()}`],
        ["Precision", output.precision],
        ["Network input", sizeLabel(output.input_size)],
        ["Latency", ms(output.latency.total)],
        ["of which network", ms(output.latency.forward)],
        ["Mean confidence", percent(output.mean_confidence)],
        ...extra,
      ]}
    />
  );
}

export function ScoreTable({ outputs, classes }: { outputs: ModelOutput[]; classes: ClassInfo[] }) {
  if (!outputs[0]?.score) return null;
  return (
    <table className="w-full text-sm">
      <thead>
        <tr className="text-faint">
          <th scope="col" className="pb-2 text-left font-normal">
            IoU
          </th>
          {outputs.map((o) => (
            <th
              key={o.model}
              scope="col"
              className="pb-2 pl-3 text-right font-normal whitespace-nowrap"
            >
              {outputs.length > 1 ? modelTitle(o.model) : "Score"}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {classes.map((c) => (
          <tr key={c.id}>
            <th scope="row" className="py-1 text-left font-normal">
              <span className="flex items-center gap-2">
                <Swatch color={c.color} />
                {c.name}
              </span>
            </th>
            {outputs.map((o) => {
              const iou = o.score?.iou[c.name];
              return (
                <td key={o.model} className="py-1 pl-3 text-right">
                  {iou === null ? <span className="text-faint">absent</span> : score(iou)}
                </td>
              );
            })}
          </tr>
        ))}
        <tr className="border-t border-line font-medium">
          <th scope="row" className="pt-2 text-left font-medium">
            Mean
          </th>
          {outputs.map((o) => (
            <td key={o.model} className="pt-2 pl-3 text-right">
              {score(o.score?.miou)}
            </td>
          ))}
        </tr>
      </tbody>
    </table>
  );
}

export function Downloads({ files }: { files: { url: string | undefined; label: string }[] }) {
  return (
    <ul className="space-y-1">
      {files
        .filter((f) => f.url)
        .map((f) => (
          <li key={f.label}>
            <a
              href={`${f.url}?download=true`}
              download
              className="-mx-2 flex min-h-9 items-center gap-2.5 rounded-md px-2 text-sm text-soft transition-colors duration-150 hover:bg-raised hover:text-ink"
            >
              <Download aria-hidden size={15} />
              {f.label}
            </a>
          </li>
        ))}
    </ul>
  );
}
