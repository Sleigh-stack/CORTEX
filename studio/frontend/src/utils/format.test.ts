import { describe, expect, it } from "vitest";
import { formatBytes, formatNumber, formatShape, shortOp } from "./format";

describe("format helpers", () => {
  it("formats losses with fixed precision", () => {
    expect(formatNumber(0.1234, 3)).toBe("0.123");
    expect(formatNumber(null)).toBe("—");
    expect(formatNumber(0.00012)).toBe("1.20e-4");
  });

  it("scales byte counts", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(4096)).toBe("4.0 KB");
    expect(formatBytes(5 * 1024 * 1024)).toBe("5.0 MB");
  });

  it("renders shapes and op names", () => {
    expect(formatShape([2, 3])).toBe("[2 × 3]");
    expect(shortOp("MatmulBackward")).toBe("Matmul");
    expect(shortOp("LayerNormBackward")).toBe("Layer Norm");
  });
});
