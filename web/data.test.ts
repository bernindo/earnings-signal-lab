import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const data = JSON.parse(readFileSync("outputs/dashboard_data.json", "utf8"));

describe("published dashboard data", () => {
  it("matches metadata to call rows", () => {
    expect(data.calls).toHaveLength(data.metadata.calls);
    expect(new Set(data.calls.map((row: { ticker: string }) => row.ticker)).size).toBe(data.metadata.companies);
  });

  it("contains no transcript text fields", () => {
    for (const row of data.calls.slice(0, 10)) {
      expect(row).not.toHaveProperty("prepared_remarks");
      expect(row).not.toHaveProperty("questions_and_answers");
      expect(row).not.toHaveProperty("participants");
    }
  });

  it("publishes the required robustness outputs", () => {
    expect(data.results.leave_one_ticker_out.length).toBe(data.metadata.companies);
    expect(data.results.signal_screen).toHaveLength(24);
    expect(data.results.influential_calls.length).toBeGreaterThan(0);
  });
});
