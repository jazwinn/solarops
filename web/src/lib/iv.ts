// I-V curve construction for the string "signature" chart.
//
// Measured curve: the explicit single-exponential PV model, fitted through the three
// points telemetry gives us: (0, Isc), (Vmp, Imp) and (Voc, ~0).
// Expected curve: datasheet physics for a new, clean string of the same inverter model
// at the reported irradiance and the NOCT cell temperature for that ambient. It mirrors
// the backend simulator (scripts/seed_data.py), so it is an estimate, not a measurement.

export interface Point {
  v: number;
  i: number;
}

export interface Endpoints {
  isc: number;
  voc: number;
  imp: number;
  vmp: number;
}

export type CurveKind = "curve" | "no-current" | "invalid";

export interface Curve {
  kind: CurveKind;
  points: Point[];
  endpoints: Endpoints;
}

/** Modules per string by inverter model in the simulated fleet (scripts/seed_data.py). */
export const MODULES_PER_STRING: Record<string, number> = {
  "SUN2000-100KTL-M1": 22,
  "SUN2000-215KTL-H3": 28,
  "SUN2000-330KTL-H1": 30,
};

// ~550 W mono-PERC module at STC (same values as the simulator).
const MODULE = {
  vocStc: 49.6, vmpStc: 41.7, iscStc: 13.95, impStc: 13.2,
  alphaIsc: 0.00048, betaVoc: -0.0027, noct: 45, cells: 72, ideality: 1.2, vt: 0.0257,
};

/** Below this string current the string is treated as not delivering power. */
export const NO_CURRENT_A = 0.5;

const finitePositive = (x: number) => Number.isFinite(x) && x > 0;

/** Fit the explicit PV model through the measured endpoints. */
export function measuredCurve(e: Endpoints, samples = 60): Curve {
  if (![e.isc, e.voc].every(Number.isFinite) || e.voc <= 0 || e.isc < 0 || e.imp < 0 || e.vmp < 0) {
    return { kind: "invalid", points: [], endpoints: e };
  }
  const current = Math.max(e.isc, e.imp);
  if (current < NO_CURRENT_A) {
    // Open circuit: a flat line at the (near-zero) measured current up to Voc.
    return { kind: "no-current", points: [{ v: 0, i: current }, { v: e.voc, i: current }], endpoints: e };
  }
  // Sensor noise can put Imp >= Isc or Vmp >= Voc; clamp just inside so the fit is defined.
  const iRatio = Math.min(Math.max(e.imp / e.isc, 0.05), 0.98);
  const vRatio = Math.min(Math.max(e.vmp / e.voc, 0.05), 0.98);
  const c2 = (vRatio - 1) / Math.log(1 - iRatio);
  const c1 = (1 - iRatio) * Math.exp(-vRatio / c2);
  const points: Point[] = [];
  for (let k = 0; k <= samples; k++) {
    const v = (e.voc * k) / samples;
    const i = e.isc * (1 - c1 * (Math.exp(v / (c2 * e.voc)) - 1));
    points.push({ v, i: Math.max(i, 0) });
  }
  points[points.length - 1] = { v: e.voc, i: 0 };
  return { kind: "curve", points, endpoints: e };
}

export interface ExpectedInputs {
  inverterModel: string;
  irradiance: number;
  ambient: number;
}

/** Datasheet expectation for a healthy string, or null if the inverter model is unknown. */
export function expectedEndpoints({ inverterModel, irradiance, ambient }: ExpectedInputs): Endpoints | null {
  const modules = MODULES_PER_STRING[inverterModel];
  if (!modules || !finitePositive(irradiance) || !Number.isFinite(ambient)) return null;
  const g = Math.max(irradiance / 1000, 1e-3);
  const cellTemp = ambient + ((MODULE.noct - 20) / 800) * irradiance;
  const dt = cellTemp - 25;
  const iscMod = MODULE.iscStc * g * (1 + MODULE.alphaIsc * dt);
  const vocMod = MODULE.vocStc * (1 + MODULE.betaVoc * dt) + MODULE.cells * MODULE.ideality * MODULE.vt * Math.log(g);
  const vmpRatio = MODULE.vmpStc / MODULE.vocStc - 0.01 * (1 - g);
  const impRatio = MODULE.impStc / MODULE.iscStc;
  return {
    isc: iscMod,
    voc: vocMod * modules,
    imp: iscMod * impRatio,
    vmp: vocMod * vmpRatio * modules,
  };
}

/** Measured MPP power as a fraction of the expected healthy MPP power. */
export function powerFraction(measured: Endpoints, expected: Endpoints | null): number | null {
  if (!expected) return null;
  const expectedPower = expected.vmp * expected.imp;
  if (!finitePositive(expectedPower)) return null;
  return Math.max(0, (measured.vmp * measured.imp) / expectedPower);
}
