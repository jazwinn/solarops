import { describe, expect, it } from "vitest";
import { faultLabel, featureLabel, formatValue, parseStatement } from "./format";

describe("parseStatement", () => {
  it("separates prose, citation tags and guardrail flags", () => {
    const s = parseStatement("Isolate within 24 hours [IEC 62446-1 Sec 7.2] [UNVERIFIED: 30 C not found in cited sources]");
    expect(s).toEqual({
      text: "Isolate within 24 hours",
      citations: ["IEC 62446-1 Sec 7.2"],
      flags: ["UNVERIFIED: 30 C not found in cited sources"],
    });
  });

  it("keeps sentence punctuation tidy when a tag sat before it", () => {
    expect(parseStatement("Open the AC breaker [IEC 62446-1 Sec 4.1].").text).toBe("Open the AC breaker.");
  });

  it("deduplicates repeated citations and leaves plain text alone", () => {
    expect(parseStatement("A [X Sec 1] and B [X Sec 1]").citations).toEqual(["X Sec 1"]);
    expect(parseStatement("No tags here.")).toEqual({ text: "No tags here.", citations: [], flags: [] });
  });

  it("parses alarm citations", () => {
    expect(parseStatement("Check the PE cable [Huawei Inverter Alarm 2062].")).toEqual({
      text: "Check the PE cable.", citations: ["Huawei Inverter Alarm 2062"], flags: [],
    });
  });

  it("recognises the uncited flag", () => {
    expect(parseStatement("Open the breaker [UNCITED: no source tag]").flags).toEqual(["UNCITED: no source tag"]);
  });
});

describe("labels", () => {
  it("uses plain language for API identifiers", () => {
    expect(faultLabel("Line_to_Line_Fault")).toBe("Line-to-line fault");
    expect(featureLabel("voltage_ratio")).toBe("Vmp / Voc ratio");
    expect(featureLabel("inv__SUN2000-330KTL-H1")).toBe("Inverter model SUN2000-330KTL-H1");
    expect(faultLabel("Something_New")).toBe("Something New");
  });

  it("formats values with units at sensible precision", () => {
    expect(formatValue("thermal_delta_c", 58.2)).toBe("58.2 °C");
    expect(formatValue("voltage_ratio", 0.8044)).toBe("0.804");
    expect(formatValue("v_oc_v", 1340.3)).toBe("1340 V");
  });
});
