import { Download, Trash2 } from "lucide-react";
import { useRef, useState } from "react";
import { Link } from "react-router";
import { type Analysis, DEMO } from "../api/client";
import { isActive, useDeleteAnalysis } from "../api/queries";
import { ms, percent, when } from "../lib/format";
import { modelTitle } from "../lib/models";
import { Button, Notice, Status, TD, TH, TableWrap } from "./ui";

const PAGE = { image: "/image", video: "/video", comparison: "/compare" } as const;
const KIND = { image: "Image", video: "Video", comparison: "Comparison" } as const;
const MAIN_FILE = {
  image: "overlay.png",
  video: "result.mp4",
  comparison: "disagreement.png",
} as const;

export function HistoryRows({ items, manage }: { items: Analysis[]; manage?: boolean }) {
  const [doomed, setDoomed] = useState<Analysis>();
  const dialog = useRef<HTMLDialogElement>(null);
  const remove = useDeleteAnalysis();
  return (
    <>
      <TableWrap label="Analyses">
        <table className="w-full">
          <thead>
            <tr>
              {["Input", "Type", "Model", "Status", "Latency", "Created"].map((h) => (
                <th key={h} scope="col" className={TH}>
                  {h}
                </th>
              ))}
              {manage && (
                <th scope="col" className={TH}>
                  <span className="sr-only">Actions</span>
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {items.map((a) => {
              const file = a.result?.files[MAIN_FILE[a.kind]];
              return (
                <tr key={a.id}>
                  <td className={`${TD} max-w-56`}>
                    <Link
                      to={`${PAGE[a.kind]}/${a.id}`}
                      title={a.input_name}
                      className="block truncate underline decoration-line-strong underline-offset-4 hover:decoration-ink"
                    >
                      {a.input_name}
                    </Link>
                  </td>
                  <td className={TD}>{KIND[a.kind]}</td>
                  <td className={`${TD} whitespace-nowrap`}>{a.models.map(modelTitle).join(", ")}</td>
                  <td className={TD}>
                    <Status status={a.status} />
                    {a.status === "running" && a.frames_total > 0 && (
                      <span className="num ml-2 text-faint">
                        {percent(a.frames_done / a.frames_total, 0)}
                      </span>
                    )}
                  </td>
                  <td className={`${TD} whitespace-nowrap`}>
                    {a.latency_ms
                      ? ms(a.latency_ms)
                      : (a.result?.outputs.map((o) => ms(o.latency.total)).join(", ") ?? "n/a")}
                  </td>
                  <td className={`${TD} whitespace-nowrap text-soft`}>
                    <time dateTime={a.created_at}>{when(a.created_at)}</time>
                  </td>
                  {manage && (
                    <td className="border-t border-line px-2 py-1">
                      <div className="flex justify-end">
                        {file && (
                          <a
                            href={`${file}?download=true`}
                            download
                            aria-label={`Download the result for ${a.input_name}`}
                            className="flex size-10 items-center justify-center rounded-md text-soft transition-colors duration-150 hover:bg-raised hover:text-ink"
                          >
                            <Download aria-hidden size={16} />
                          </a>
                        )}
                        {!DEMO && (
                        <button
                          type="button"
                          disabled={isActive(a)}
                          aria-label={`Delete ${a.input_name}`}
                          onClick={() => {
                            remove.reset();
                            setDoomed(a);
                            dialog.current?.showModal();
                          }}
                          className="flex size-10 items-center justify-center rounded-md text-soft transition-colors duration-150 hover:bg-raised hover:text-bad disabled:opacity-40"
                        >
                          <Trash2 aria-hidden size={16} />
                        </button>
                        )}
                      </div>
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </TableWrap>
      <dialog
        ref={dialog}
        aria-labelledby="delete-title"
        className="m-auto w-[min(26rem,calc(100vw-2rem))] overscroll-contain rounded-lg border border-line-strong bg-panel p-5 text-ink backdrop:bg-black/60"
      >
        <h2 id="delete-title" className="text-lg font-semibold">
          Delete this analysis?
        </h2>
        <p className="mt-2 text-sm break-words text-soft">
          {doomed?.input_name} and its result files will be removed from this computer. This cannot be
          undone.
        </p>
        {remove.error && (
          <div className="mt-3">
            <Notice error={remove.error} />
          </div>
        )}
        <div className="mt-5 flex justify-end gap-2">
          <Button onClick={() => dialog.current?.close()}>Keep it</Button>
          <Button
            variant="danger"
            disabled={remove.isPending}
            onClick={() =>
              doomed && remove.mutate(doomed.id, { onSuccess: () => dialog.current?.close() })
            }
          >
            Delete
          </Button>
        </div>
      </dialog>
    </>
  );
}
