import { describe, expect, it } from "vitest";
import type { ClassInfo } from "../api/client";
import { clock, ms, num, percent, score, signed } from "./format";
import { paintClasses, paintConfidence, paintDifference } from "./masks";

describe("formatting", () => {
  it("shows missing values as n/a, never as zero", () => {
    expect([num(null), score(undefined), percent(null), ms(undefined)]).toEqual(
      Array(4).fill("n/a"),
    );
  });
  it("keeps the sign of small differences", () => {
    expect(signed(0.0024, 4)).toBe("+0.0024");
    expect(signed(-0.0006, 4)).toBe("−0.0006");
  });
  it("formats times", () => {
    expect(clock(65.9)).toBe("1:05");
    expect(ms(17.34)).toBe("17.3 ms");
    expect(ms(126.4)).toBe("126 ms");
  });
});

const CLASSES = [
  { id: 0, name: "road", color: "#402020", description: "" },
  { id: 1, name: "lane markings", color: "#ff0000", description: "" },
] as ClassInfo[];

describe("mask painting", () => {
  const ids = Uint8Array.from([0, 1]);

  it("uses the class colour and the chosen opacity", () => {
    const out = paintClasses(ids, CLASSES, new Set([0, 1]), 1);
    expect([...out]).toEqual([64, 32, 32, 255, 255, 0, 0, 255]);
  });
  it("makes hidden classes transparent", () => {
    const out = paintClasses(ids, CLASSES, new Set([1]), 1);
    expect([out[3], out[7]]).toEqual([0, 255]);
  });
  it("marks only the pixels that differ", () => {
    const out = paintDifference(ids, Uint8Array.from([0, 0]));
    expect([...out]).toEqual([0, 0, 0, 150, 255, 170, 0, 255]);
  });
  it("starts the confidence scale at chance level", () => {
    const [low, high] = [51, 255].map((v) => [...paintConfidence(Uint8Array.from([v]), 5)]);
    expect(low).toEqual([20, 24, 27, 255]);
    expect(high).toEqual([106, 171, 241, 255]);
  });
});
