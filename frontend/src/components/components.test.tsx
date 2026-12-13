import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { type Analysis, ApiError, request } from "../api/client";
import { ConfusionTable, XYChart } from "./charts";
import { HistoryRows } from "./history";
import { Notice } from "./ui";
import { Dropzone } from "./upload";

beforeAll(() => {
  // jsdom has no layout and no modal dialogs.
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  HTMLDialogElement.prototype.close = function () {
    this.open = false;
  };
});
afterEach(() => vi.unstubAllGlobals());

const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });

describe("request", () => {
  it("turns a server error into a message that can be shown", async () => {
    const error = { code: "busy", message: "The queue is full.", request_id: "r1" };
    vi.stubGlobal("fetch", async () => json(429, { error }));
    await expect(request("/x")).rejects.toMatchObject({
      status: 429,
      code: "busy",
      message: "The queue is full.",
      requestId: "r1",
    });
  });
  it("explains a server that is not running", async () => {
    vi.stubGlobal("fetch", async () => Promise.reject(new TypeError("Failed to fetch")));
    await expect(request("/x")).rejects.toThrow(/not reachable/);
  });
});

describe("Notice", () => {
  it("shows API messages but hides internal ones", () => {
    const { rerender } = render(<Notice error={new ApiError(422, "x", "Too large.", "r9")} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Too large.");
    expect(screen.getByRole("alert")).toHaveTextContent("r9");
    rerender(<Notice error={new TypeError("l is not a function")} />);
    expect(screen.getByRole("alert")).not.toHaveTextContent("not a function");
  });
});

describe("Dropzone", () => {
  const setup = () => {
    const onFile = vi.fn();
    render(<Dropzone accept="image/png" maxMb={1} title="Add" hint="PNG" onFile={onFile} />);
    return { onFile, input: screen.getByLabelText(/Add/) };
  };

  it("passes a valid file on", async () => {
    const { onFile, input } = setup();
    const file = new File(["x"], "road.png", { type: "image/png" });
    await userEvent.upload(input, file);
    expect(onFile).toHaveBeenCalledWith(file);
  });
  it("refuses a large file before uploading it", async () => {
    const { onFile, input } = setup();
    const file = new File([new Uint8Array(2 * 1024 * 1024)], "big.png", { type: "image/png" });
    await userEvent.upload(input, file);
    expect(onFile).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("big.png is 2.0 MB. The limit is 1 MB.");
  });
  it("refuses several dropped files", () => {
    const { onFile } = setup();
    const files = [new File(["a"], "a.png"), new File(["b"], "b.png")];
    fireEvent.drop(screen.getByText("Add"), { dataTransfer: { files } });
    expect(onFile).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("one file at a time");
  });
});

describe("charts", () => {
  it("names every point, and shows its values on keyboard focus", () => {
    const axis = { domain: [0, 10] as [number, number], format: String };
    render(
      <XYChart
        title="T"
        x={{ ...axis, label: "Time" }}
        y={{ ...axis, label: "Score" }}
        series={[{ id: "a", label: "Model A", color: "red", points: [{ x: 2, y: 3 }] }]}
      />,
    );
    const point = screen.getByRole("img", { name: "Model A: Time 2, Score 3" });
    expect(screen.queryByText("Score: 3")).toBeNull();
    fireEvent.focus(point);
    expect(screen.getByText("Score: 3")).toBeInTheDocument();
  });
  it("normalises the confusion matrix by true class", () => {
    const matrix = [
      [90, 10],
      [1, 3],
    ];
    render(<ConfusionTable matrix={matrix} names={["road", "lane"]} />);
    expect(screen.getAllByRole("cell").map((c) => c.textContent).filter(Boolean)).toEqual(
      ["90.0%", "10.0%", "25.0%", "75.0%"],
    );
  });
});

describe("HistoryRows", () => {
  const row = {
    id: "abc",
    kind: "image",
    status: "completed",
    input_name: "road.png",
    models: ["segformer_b0"],
    created_at: "2026-01-01T10:00:00Z",
    frames_done: 0,
    frames_total: 0,
    latency_ms: 20,
    result: null,
  } as unknown as Analysis;

  it("deletes only after confirmation", async () => {
    const fetch = vi.fn(async () => new Response(null, { status: 204 }));
    vi.stubGlobal("fetch", fetch);
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <HistoryRows items={[row]} manage />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    await userEvent.click(screen.getByRole("button", { name: "Delete road.png" }));
    expect(fetch).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    await waitFor(() =>
      expect(fetch).toHaveBeenCalledWith(
        "/api/analyses/abc",
        expect.objectContaining({ method: "DELETE" }),
      ),
    );
  });
});
