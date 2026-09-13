import { describe, expect, it } from "vitest";
import { NO_CURRENT_A, expectedEndpoints, measuredCurve, powerFraction } from "./iv";
import { PRESETS } from "./presets";

const ends = (id: string) => {
  const t = PRESETS.find((p) => p.id === id)!.telemetry;
  return { isc: t.i_sc_a, voc: t.v_oc_v, imp: t.i_mp_a, vmp: t.v_mp_v };
};

describe("measuredCurve", () => {
  it("passes through Isc at 0 V and ends at Voc with zero current", () => {
    const c = measuredCurve(ends("normal"));
    expect(c.kind).toBe("curve");
    expect(c.points[0]).toEqual({ v: 0, i: ends("normal").isc });
    expect(c.points.at(-1)).toEqual({ v: ends("normal").voc, i: 0 });
  });

  it("passes close to the measured maximum power point", () => {
    const e = ends("normal");
    const c = measuredCurve(e, 2000);
    const nearest = c.points.reduce((a, b) => (Math.abs(b.v - e.vmp) < Math.abs(a.v - e.vmp) ? b : a));
    expect(Math.abs(nearest.i - e.imp) / e.imp).toBeLessThan(0.03);
  });

  it("is monotonically non-increasing in current", () => {
    const pts = measuredCurve(ends("shading")).points;
    for (let k = 1; k < pts.length; k++) expect(pts[k]!.i).toBeLessThanOrEqual(pts[k - 1]!.i + 1e-9);
  });

  it("treats a string with no current as not delivering power", () => {
    // Real golden-set row: Imp 0.16 A > Isc 0.02 A (sensor noise around zero).
    const c = measuredCurve(ends("open"));
    expect(c.kind).toBe("no-current");
    expect(Math.max(...c.points.map((p) => p.i))).toBeLessThan(NO_CURRENT_A);
  });

  it("stays defined when noise puts Imp above Isc on a live string", () => {
    const c = measuredCurve({ isc: 4.41, imp: 4.6, voc: 1073.7, vmp: 889.9 });
    expect(c.kind).toBe("curve");
    expect(c.points.every((p) => Number.isFinite(p.i) && p.i >= 0)).toBe(true);
  });

  it("rejects missing or impossible inputs", () => {
    expect(measuredCurve({ isc: Number.NaN, voc: 1000, imp: 5, vmp: 800 }).kind).toBe("invalid");
    expect(measuredCurve({ isc: 5, voc: 0, imp: 5, vmp: 800 }).kind).toBe("invalid");
  });
});

describe("expectedEndpoints", () => {
  it("scales with modules per string and irradiance", () => {
    const small = expectedEndpoints({ inverterModel: "SUN2000-100KTL-M1", irradiance: 1000, ambient: 25 })!;
    const large = expectedEndpoints({ inverterModel: "SUN2000-330KTL-H1", irradiance: 1000, ambient: 25 })!;
    expect(large.voc / small.voc).toBeCloseTo(30 / 22, 5);
    const dim = expectedEndpoints({ inverterModel: "SUN2000-330KTL-H1", irradiance: 500, ambient: 25 })!;
    expect(dim.isc / large.isc).toBeGreaterThan(0.45);
    expect(dim.isc / large.isc).toBeLessThan(0.55);
  });

  it("returns null for an unknown inverter model", () => {
    expect(expectedEndpoints({ inverterModel: "OTHER", irradiance: 900, ambient: 20 })).toBeNull();
  });
});

describe("powerFraction", () => {
  it("reports a healthy string near its expected power and a shaded one well below", () => {
    const frac = (id: string) => {
      const t = PRESETS.find((p) => p.id === id)!.telemetry;
      const exp = expectedEndpoints({ inverterModel: t.inverter_model!, irradiance: t.irradiance_wm2, ambient: t.ambient_temp_c });
      return powerFraction(ends(id), exp)!;
    };
    expect(frac("normal")).toBeGreaterThan(0.85);
    expect(frac("shading")).toBeLessThan(frac("normal"));
    expect(frac("open")).toBeLessThan(0.05);
  });
});
