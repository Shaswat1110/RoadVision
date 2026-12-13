import type { Analysis, AnalysisPage, ErrorImage, ErrorImagePage } from "./client";
import { ApiError } from "./client";

/**
 * Stands in for the server in the public demo. It answers from files that export_demo.py recorded
 * from the real API. Nothing here runs a model or makes up a number.
 */
const cache = new Map<string, Promise<unknown>>();
function recorded<T>(name: string): Promise<T> {
  let found = cache.get(name);
  if (!found) {
    found = fetch(`/demo/${name}.json`).then((r) => {
      if (!r.ok) throw new ApiError(r.status, "demo", "A recorded demo file could not be loaded.");
      return r.json();
    });
    found.catch(() => cache.delete(name));
    cache.set(name, found);
  }
  return found as Promise<T>;
}

type Ranked = ErrorImage & { truth_share: Record<string, number> };

export async function demoRequest(path: string, init?: RequestInit): Promise<unknown> {
  const url = new URL(path, location.origin);
  const get = (k: string) => url.searchParams.get(k) ?? "";
  const part = <T>(items: T[]) => {
    const start = Number(get("offset"));
    return { items: items.slice(start, start + Number(get("limit") || 20)), total: items.length };
  };
  const name = url.pathname.replace("/api/", "");

  if (init?.body instanceof FormData) return lookUp(name.split("/")[1]!, init.body);
  if (init?.method) throw new ApiError(405, "demo", "The demo is read-only.");

  if (name === "analyses") {
    const items = (await recorded<Analysis[]>("analyses")).filter(
      (a) =>
        a.input_name.toLowerCase().includes(get("q").toLowerCase()) &&
        [a.kind, ""].includes(get("kind")) &&
        [a.status, ""].includes(get("status")) &&
        [...a.models, ""].includes(get("model")),
    );
    return part(items) as AnalysisPage;
  }
  if (name.startsWith("analyses/")) {
    const found = (await recorded<Analysis[]>("analyses")).find((a) => `analyses/${a.id}` === name);
    if (!found) throw new ApiError(404, "not_found", "The demo has no such analysis.");
    return found;
  }
  if (name === "errors/images") {
    const sort = get("sort");
    const value = (r: Ranked) =>
      (sort in r.iou ? r.iou[sort] : (r as unknown as Record<string, number | null>)[sort]) ?? null;
    const rows = ((await recorded<Record<string, Ranked[]>>("error-images"))[get("model")] ?? [])
      .filter((r) => {
        const v = value(r);
        const contains = get("contains");
        return (
          v !== null &&
          v >= Number(get("min_value") || 0) &&
          v <= Number(get("max_value") || 1) &&
          (!contains || r.truth_share[contains]! > 0)
        );
      })
      .sort((a, b) => (value(a)! - value(b)!) * (get("order") === "desc" ? -1 : 1));
    return part(rows) as ErrorImagePage;
  }
  return recorded(name);
}

/** "Running" a model in the demo means opening the result recorded for that image. */
async function lookUp(kind: string, form: FormData): Promise<Analysis> {
  const wanted = ["model", "model_a", "model_b"].map((k) => form.get(k)).filter(Boolean);
  const found = (await recorded<Analysis[]>("analyses")).find(
    (a) =>
      a.kind === kind &&
      a.input_name === `${String(form.get("sample"))}.png` &&
      a.models.join() === wanted.join(),
  );
  if (!found) throw new ApiError(404, "demo", "The demo has no recorded result for this choice.");
  return found;
}
