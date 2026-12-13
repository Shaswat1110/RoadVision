import { useEffect, useId, useState } from "react";
import { useSearchParams } from "react-router";
import { DEMO } from "../api/client";
import { useEvaluation, useHistory } from "../api/queries";
import { HistoryRows } from "../components/history";
import { Button, Empty, Loaded, Page, Select } from "../components/ui";
import { num } from "../lib/format";

const PAGE_SIZE = 15;

/** Filters live in the URL, so a filtered list can be bookmarked and the back button works. */
export default function HistoryPage() {
  const [params, setParams] = useSearchParams();
  const evaluation = useEvaluation();
  const filter = Object.fromEntries(
    ["q", "kind", "status", "model"].map((k) => [k, params.get(k) ?? ""]),
  ) as Record<"q" | "kind" | "status" | "model", string>;
  const page = Math.max(1, Number(params.get("page")) || 1);
  const [text, setText] = useState(filter.q);
  const search = useId();

  const set = (name: string, value: string) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current);
        if (value) next.set(name, value);
        else next.delete(name);
        if (name !== "page") next.delete("page");
        return next;
      },
      { replace: name === "q" },
    );

  useEffect(() => {
    if (text === filter.q) return;
    const timer = setTimeout(() => set("q", text), 250);
    return () => clearTimeout(timer);
  });

  const history = useHistory({ ...filter, limit: PAGE_SIZE, offset: (page - 1) * PAGE_SIZE });
  const filtered = Object.values(filter).some(Boolean);
  const any = (label: string) => ({ value: "", label });
  return (
    <Page
      title="Analysis history"
      lead={
        DEMO
          ? "The results recorded for this demo."
          : "Every result is stored on this computer, with its files, until you delete it."
      }
    >
      <div className="mb-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div>
          <label htmlFor={search} className="label-caps mb-1.5 block">
            File name
          </label>
          <input
            id={search}
            type="search"
            name="q"
            autoComplete="off"
            spellCheck={false}
            placeholder="Search, e.g. night…"
            value={text}
            onChange={(e) => setText(e.target.value)}
            className="h-10 w-full rounded-md border border-line-strong bg-raised px-3 text-sm placeholder:text-faint hover:border-faint"
          />
        </div>
        <Select
          label="Type"
          value={filter.kind}
          onChange={(v) => set("kind", v)}
          options={[
            any("All types"),
            { value: "image", label: "Image" },
            { value: "video", label: "Video" },
            { value: "comparison", label: "Comparison" },
          ]}
        />
        <Select
          label="Status"
          value={filter.status}
          onChange={(v) => set("status", v)}
          options={[
            any("All statuses"),
            ...["queued", "running", "completed", "failed", "cancelled"].map((s) => ({
              value: s,
              label: s[0]!.toUpperCase() + s.slice(1),
            })),
          ]}
        />
        <Select
          label="Model"
          value={filter.model}
          onChange={(v) => set("model", v)}
          options={[
            any("All models"),
            ...(evaluation.data?.models ?? []).map((m) => ({ value: m.id, label: m.title })),
          ]}
        />
      </div>
      <Loaded query={history}>
        {({ items, total }) =>
          items.length ? (
            <>
              <HistoryRows items={items} manage />
              <div className="mt-4 flex items-center justify-between gap-4">
                <p className="num text-sm text-soft" aria-live="polite">
                  {num((page - 1) * PAGE_SIZE + 1)}–{num((page - 1) * PAGE_SIZE + items.length)} of{" "}
                  {num(total)}
                </p>
                <div className="flex gap-2">
                  <Button disabled={page === 1} onClick={() => set("page", String(page - 1))}>
                    Previous
                  </Button>
                  <Button
                    disabled={page * PAGE_SIZE >= total}
                    onClick={() => set("page", String(page + 1))}
                  >
                    Next
                  </Button>
                </div>
              </div>
            </>
          ) : filtered || page > 1 ? (
            <Empty title="No analysis matches these filters">
              <Button
                className="mt-2"
                onClick={() => {
                  setText("");
                  setParams({});
                }}
              >
                Clear filters
              </Button>
            </Empty>
          ) : (
            <Empty title="Nothing analysed yet">
              Results of image, video and comparison runs will be listed here.
            </Empty>
          )
        }
      </Loaded>
    </Page>
  );
}
