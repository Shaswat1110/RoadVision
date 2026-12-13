import { Shuffle, Upload } from "lucide-react";
import { type DragEvent, type ReactNode, useId, useState } from "react";
import { DEMO } from "../api/client";
import { useSamples } from "../api/queries";
import { num } from "../lib/format";
import { Button } from "./ui";

/** Drop target around a real file input, so it also works with a keyboard and a screen reader. */
export function Dropzone({
  accept,
  maxMb,
  title,
  hint,
  busy,
  compact,
  onFile,
}: {
  accept: string;
  maxMb: number;
  title: string;
  hint: ReactNode;
  busy?: boolean;
  compact?: boolean;
  onFile: (file: File) => void;
}) {
  const id = useId();
  const [over, setOver] = useState(false);
  const [problem, setProblem] = useState<string>();

  const take = (files: FileList | null) => {
    const file = files?.[0];
    if (!file || busy) return;
    if (files.length > 1) return setProblem("Add one file at a time.");
    if (file.size > maxMb * 1024 * 1024) {
      const size = num(file.size / 1024 / 1024, 1);
      return setProblem(`${file.name} is ${size} MB. The limit is ${maxMb} MB.`);
    }
    setProblem(undefined);
    onFile(file);
  };
  const drop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    take(e.dataTransfer.files);
  };

  if (DEMO) return null;
  return (
    <div>
      <label
        htmlFor={id}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={drop}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-6 text-center transition-colors duration-150 has-focus-visible:outline-2 has-focus-visible:outline-offset-2 has-focus-visible:outline-ink ${
          compact ? "py-6" : "py-14"
        } ${over ? "border-ink bg-raised" : "border-line-strong bg-panel hover:border-faint"} ${
          busy ? "pointer-events-none opacity-60" : ""
        }`}
      >
        <Upload aria-hidden size={20} strokeWidth={1.75} className="mb-3 text-soft" />
        <span className="font-medium">{title}</span>
        <span className="mt-1 text-sm text-soft">{hint}</span>
        <input
          id={id}
          type="file"
          accept={accept}
          disabled={busy}
          className="sr-only"
          onChange={(e) => {
            take(e.target.files);
            e.target.value = ""; // choosing the same file again should work
          }}
        />
      </label>
      {problem && (
        <p role="alert" className="mt-2 text-sm text-bad">
          {problem}
        </p>
      )}
    </div>
  );
}

/** Labelled validation images. Their results can be scored, uploads cannot. */
export function SamplePicker({
  busy,
  selected,
  onPick,
}: {
  busy?: boolean;
  selected?: string;
  onPick: (name: string) => void;
}) {
  const [seed, setSeed] = useState(0);
  const samples = useSamples(seed);
  if (!samples.data?.length) return null;
  return (
    <div>
      <div className="mb-2 flex items-center justify-between gap-4">
        <p className="text-sm text-soft">
          {DEMO ? "Pick a validation image" : "Or pick a validation image to score it against its label"}
        </p>
        {!DEMO && (
          <Button className="min-h-9 px-3" onClick={() => setSeed(seed + 1)}>
            <Shuffle aria-hidden size={15} />
            Shuffle
          </Button>
        )}
      </div>
      <ul className="grid grid-cols-3 gap-2 sm:grid-cols-6">
        {samples.data.map((s, i) => (
          <li key={s.name}>
            <button
              type="button"
              disabled={busy}
              aria-label={`Validation image ${i + 1}`}
              aria-pressed={s.name === selected}
              onClick={() => onPick(s.name)}
              className="block w-full overflow-hidden rounded-md transition-opacity duration-150 hover:opacity-80 disabled:opacity-50 aria-pressed:outline-2 aria-pressed:outline-offset-2 aria-pressed:outline-ink"
            >
              <img
                src={`${s.image_url}?width=240`}
                alt=""
                width="240"
                height="180"
                className="aspect-[4/3] w-full bg-raised object-cover"
              />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
