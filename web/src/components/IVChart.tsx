import { useMemo } from "react";
import type { Telemetry } from "../api/client";
import { type Curve, type Endpoints, expectedEndpoints, measuredCurve, powerFraction } from "../lib/iv";
import { percent } from "../lib/format";

const W = 640;
const H = 340;
const PAD = { top: 18, right: 22, bottom: 46, left: 56 };
const PLOT_W = W - PAD.left - PAD.right;
const PLOT_H = H - PAD.top - PAD.bottom;

function niceStep(max: number, targetTicks: number): number {
  const raw = max / targetTicks;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  return (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag;
}

function ticks(max: number, target: number): number[] {
  const step = niceStep(max, target);
  const out: number[] = [];
  for (let t = 0; t <= max + 1e-9; t += step) out.push(Number(t.toFixed(6)));
  return out;
}

const path = (c: Curve, x: (v: number) => number, y: (i: number) => number) =>
  c.points.map((p, k) => `${k ? "L" : "M"}${x(p.v).toFixed(1)},${y(p.i).toFixed(1)}`).join(" ");

interface Props {
  telemetry: Telemetry;
}

/** The string's I-V signature: fitted measured curve against a healthy-string estimate. */
export function IVChart({ telemetry: t }: Props) {
  const measured: Endpoints = useMemo(
    () => ({ isc: t.i_sc_a, voc: t.v_oc_v, imp: t.i_mp_a, vmp: t.v_mp_v }),
    [t.i_sc_a, t.v_oc_v, t.i_mp_a, t.v_mp_v],
  );
  const expected = useMemo(
    () => expectedEndpoints({ inverterModel: t.inverter_model ?? "", irradiance: t.irradiance_wm2, ambient: t.ambient_temp_c }),
    [t.inverter_model, t.irradiance_wm2, t.ambient_temp_c],
  );
  const mCurve = useMemo(() => measuredCurve(measured), [measured]);
  const eCurve = useMemo(() => (expected ? measuredCurve(expected) : null), [expected]);
  const fraction = powerFraction(measured, expected);

  if (mCurve.kind === "invalid") {
    return <p className="iv-empty">Enter Voc and Isc to draw the string's I–V curve.</p>;
  }

  const vMax = Math.max(measured.voc, expected?.voc ?? 0) * 1.06 || 1;
  const iMax = Math.max(measured.isc, measured.imp, expected?.isc ?? 0, 1) * 1.12;
  const x = (v: number) => PAD.left + (v / vMax) * PLOT_W;
  const y = (i: number) => PAD.top + PLOT_H - (i / iMax) * PLOT_H;
  const vTicks = ticks(vMax, 6);
  const iTicks = ticks(iMax, 5);
  const noCurrent = mCurve.kind === "no-current";

  const summary = noCurrent
    ? `The string carries ${measured.imp.toFixed(2)} A: it is not delivering power.`
    : fraction === null
      ? `Operating point ${measured.vmp.toFixed(0)} V at ${measured.imp.toFixed(2)} A.`
      : `Delivering ${percent(fraction)} of the power a new, clean string would at this irradiance.`;

  return (
    <figure className="iv">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`I–V curve. Measured: Isc ${measured.isc} A, operating point ${measured.vmp} V at ${measured.imp} A, Voc ${measured.voc} V. ${summary}`}
      >
        {iTicks.map((i) => (
          <g key={`i${i}`} className="iv-grid">
            <line x1={PAD.left} x2={W - PAD.right} y1={y(i)} y2={y(i)} />
            <text x={PAD.left - 8} y={y(i)} textAnchor="end" dominantBaseline="middle">{i}</text>
          </g>
        ))}
        {vTicks.map((v) => (
          <g key={`v${v}`} className="iv-grid">
            <line x1={x(v)} x2={x(v)} y1={PAD.top} y2={PAD.top + PLOT_H} />
            <text x={x(v)} y={PAD.top + PLOT_H + 16} textAnchor="middle">{v}</text>
          </g>
        ))}
        <text className="iv-axis" x={PAD.left + PLOT_W / 2} y={H - 6} textAnchor="middle">String voltage (V)</text>
        <text className="iv-axis" transform={`translate(14 ${PAD.top + PLOT_H / 2}) rotate(-90)`} textAnchor="middle">Current (A)</text>

        {/* Power is the rectangle under the operating point: compare the areas. */}
        {expected && (
          <rect className="iv-power-expected" x={x(0)} y={y(expected.imp)} width={x(expected.vmp) - x(0)} height={y(0) - y(expected.imp)} />
        )}
        {!noCurrent && (
          <rect className="iv-power-measured" x={x(0)} y={y(measured.imp)} width={x(measured.vmp) - x(0)} height={y(0) - y(measured.imp)} />
        )}

        {eCurve && <path className="iv-expected" d={path(eCurve, x, y)} />}
        <path className="iv-measured" d={path(mCurve, x, y)} />

        {!noCurrent && (
          <>
            <circle className="iv-point" cx={x(0)} cy={y(measured.isc)} r={4.5} />
            <text className="iv-label" x={x(0) + 9} y={y(measured.isc) - 8}>Isc {measured.isc.toFixed(2)} A</text>
          </>
        )}
        <circle className="iv-point iv-mpp" cx={x(measured.vmp)} cy={y(measured.imp)} r={6} />
        <text className="iv-label" x={x(measured.vmp) - 8} y={y(measured.imp) - 12} textAnchor="end">
          MPP {measured.vmp.toFixed(0)} V, {measured.imp.toFixed(2)} A
        </text>
        <circle className="iv-point" cx={x(measured.voc)} cy={y(0)} r={4.5} />
        <text className="iv-label" x={x(measured.voc)} y={y(0) - 10} textAnchor="end">Voc {measured.voc.toFixed(0)} V</text>
      </svg>
      <figcaption>
        <p className="iv-summary">{summary}</p>
        <ul className="iv-legend">
          <li><span className="swatch swatch-measured" />Measured, fitted through Isc, MPP and Voc</li>
          {expected ? (
            <li><span className="swatch swatch-expected" />New, clean string estimate from the module datasheet</li>
          ) : (
            <li>No estimate: unknown inverter model, so modules per string is unknown</li>
          )}
        </ul>
      </figcaption>
    </figure>
  );
}
