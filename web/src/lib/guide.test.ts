import { describe, expect, it } from "vitest";
import { confidenceWords, describeSource, FAULT_GUIDE, GLOSSARY, READING_GROUPS, SITUATIONS, urgencyFor } from "./guide";

describe("plain-language guide", () => {
  it("covers every fault class the model can predict", () => {
    for (const fault of ["Normal", "Partial_Shading", "Line_to_Line_Fault", "Open_Circuit", "Hotspot_Degradation"]) {
      expect(FAULT_GUIDE[fault]?.headline).toBeTruthy();
    }
  });

  it("never says 'no action' when the model is unsure", () => {
    expect(urgencyFor("Normal", 0.99)).toBe("ok");
    expect(urgencyFor("Normal", 0.4)).toBe("check");
    expect(urgencyFor("Line_to_Line_Fault", 0.4)).toBe("urgent");
    expect(urgencyFor("Something_New", 0.9)).toBe("check");
  });

  it("puts confidence into words", () => {
    expect([0.97, 0.8, 0.65, 0.3].map(confidenceWords)).toEqual(["very sure", "fairly sure", "somewhat sure", "not sure"]);
  });

  it("names sources the way a non-specialist would recognise them", () => {
    expect(describeSource("SUN2000-330KTL Manual Sec 8.3")).toEqual({
      short: "Huawei inverter manual, section 8.3",
      full: "Huawei SUN2000-(250KTL-330KTL) User Manual, section 8.3",
    });
    expect(describeSource("Huawei Inverter Alarm 2062").short).toBe("Huawei alarm guide, alarm 2062");
    expect(describeSource("LONGi Warranty Sec 1.2").short).toBe("LONGi warranty, section 1.2");
    expect(describeSource("Unknown Doc Sec 4").short).toBe("Unknown Doc, section 4");
    expect(describeSource("garbled").short).toBe("garbled");
  });

  it("only links glossary terms that exist, and every situation is complete", () => {
    for (const g of READING_GROUPS) for (const f of g.fields) if (f.term) expect(GLOSSARY[f.term]).toBeDefined();
    for (const s of SITUATIONS) {
      expect(s.title && s.hint).toBeTruthy();
      if (s.id !== "alarm" && s.id !== "question") expect(s.question).toBeTruthy();
    }
  });
});
