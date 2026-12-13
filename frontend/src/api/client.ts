import type { components } from "./schema";

type Schemas = components["schemas"];
export type Analysis = Schemas["Analysis"];
export type AnalysisPage = Schemas["AnalysisPage"];
export type ModelOutput = Schemas["ModelOutput"];
export type ModelCard = Schemas["ModelCard"];
export type ClassInfo = Schemas["ClassInfo"];
export type Evaluation = Schemas["Evaluation"];
export type ErrorImage = Schemas["ErrorImage"];
export type ErrorImagePage = Schemas["ErrorImagePage"];
export type Sample = Schemas["Sample"];
export type SystemInfo = Schemas["SystemInfo"];
export type Backend = Schemas["Analysis"]["backend"];

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly requestId?: string | null,
  ) {
    super(message);
  }
}

/** True in the public demo, which replays recorded results and has no server. */
export const DEMO = import.meta.env.VITE_DEMO === "1";
export const REPOSITORY = "https://github.com/Shaswat1110/RoadVision";

/** Every failure leaves here as an ApiError with a message that can be shown as it is. */
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  // Vite drops this branch, and the file behind it, from the normal build.
  if (DEMO) return (await import("./demo")).demoRequest(path, init) as Promise<T>;
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new ApiError(0, "offline", "The RoadVision server is not reachable. Is it running?");
  }
  if (response.status === 204) return undefined as T;
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const error = body?.error;
    throw new ApiError(
      response.status,
      error?.code ?? "http_error",
      error?.message ?? `The server answered with status ${response.status}.`,
      error?.request_id,
    );
  }
  return body as T;
}

type Field = string | number | boolean | Blob | null | undefined;

export function postForm<T>(path: string, fields: Record<string, Field>): Promise<T> {
  const form = new FormData();
  for (const [name, value] of Object.entries(fields)) {
    if (value === null || value === undefined) continue;
    form.append(name, value instanceof Blob ? value : String(value));
  }
  return request<T>(path, { method: "POST", body: form });
}

export function query(params: Record<string, string | number | null | undefined>): string {
  const search = new URLSearchParams();
  for (const [name, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value !== "") search.set(name, String(value));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}
