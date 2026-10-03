// Plain-language labels for API identifiers. Operators read "Partial shading",
// not "Partial_Shading", and "Vmp / Voc ratio", not "voltage_ratio".

export const FAULT_LABELS: Record<string, string> = {
  Normal: "Normal",
  Partial_Shading: "Partial shading",
  Line_to_Line_Fault: "Line-to-line fault",
  Open_Circuit: "Open circuit",
  Hotspot_Degradation: "Hotspot degradation",
};

export const FAULT_MEANING: Record<string, string> = {
  Normal: "The string is operating within its expected range.",
  Partial_Shading: "Bypass diodes are carrying part of the string: voltage at the operating point is low while Voc holds.",
  Line_to_Line_Fault: "Part of the string is shorted out: Voc is low for this number of modules.",
  Open_Circuit: "The string is delivering almost no current: a break somewhere in the circuit.",
  Hotspot_Degradation: "Modules run hotter than this irradiance explains, with lost current.",
};

export const FEATURE_LABELS: Record<string, string> = {
  irradiance_wm2: "Irradiance",
  ambient_temp_c: "Ambient temperature",
  module_temp_c: "Module temperature",
  v_mp_v: "Voltage at MPP",
  i_mp_a: "Current at MPP",
  v_oc_v: "Open-circuit voltage",
  i_sc_a: "Short-circuit current",
  panel_age_years: "Module age",
  power_actual_w: "String power",
  irradiance_normalized_power: "Power per unit irradiance",
  voltage_ratio: "Vmp / Voc ratio",
  current_ratio: "Imp / Isc ratio",
  thermal_delta_c: "Module temperature above ambient",
  thermal_per_irradiance: "Heating per unit irradiance",
};

export const FEATURE_UNITS: Record<string, string> = {
  irradiance_wm2: "W/m²", ambient_temp_c: "°C", module_temp_c: "°C", v_mp_v: "V", i_mp_a: "A",
  v_oc_v: "V", i_sc_a: "A", panel_age_years: "yr", power_actual_w: "W", irradiance_normalized_power: "W per W/m²",
  thermal_delta_c: "°C", thermal_per_irradiance: "°C per W/m²",
};

export const NODE_LABELS: Record<string, string> = {
  input_guardrail: "Safety screen",
  telemetry_diagnoser: "Fault model",
  rag_retriever: "Document search",
  grade_chunks: "Relevance check",
  rewrite_query: "Search rewrite",
  synthesizer_and_output_guardrail: "Report and source check",
};

export const BLOCK_TITLES: Record<string, string> = {
  unsafe_request: "Request refused for safety",
  prompt_injection: "Request refused",
  out_of_scope: "Outside what this tool covers",
  guardrail_error: "Safety screen unavailable",
};

export const faultLabel = (f: string) => FAULT_LABELS[f] ?? f.replace(/_/g, " ");
export const featureLabel = (f: string) =>
  FEATURE_LABELS[f] ?? (f.startsWith("inv__") ? `Inverter model ${f.slice(5)}` : f.replace(/_/g, " "));
export const nodeLabel = (n: string) => NODE_LABELS[n] ?? n.replace(/_/g, " ");

export function percent(x: number, digits = 0): string {
  return `${(x * 100).toFixed(digits)} %`;
}

export function formatValue(feature: string, value: number): string {
  if (feature.startsWith("inv__")) return value >= 0.5 ? "this model" : "other model";
  const digits = Math.abs(value) >= 100 ? 0 : Math.abs(value) >= 10 ? 1 : Math.abs(value) >= 1 ? 2 : 3;
  const unit = FEATURE_UNITS[feature];
  return unit ? `${value.toFixed(digits)} ${unit}` : value.toFixed(digits);
}

export function seconds(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

// "[SUN2000-330KTL Manual Sec 8.3]" or "[Huawei Inverter Alarm 2062]"
const CITATION_TAG = /\s*\[([^[\]]*?\b(?:Sec|Alarm)\s+\d+(?:\.\d+)*)\]/g;
const FLAG_TAG = /\s*\[(UNVERIFIED|UNCITED)[^\]]*\]/g;

export interface ParsedStatement {
  text: string;
  citations: string[];
  flags: string[];
}

/** Split a report line into prose, its citation tags and any guardrail flags. */
export function parseStatement(raw: string): ParsedStatement {
  const citations: string[] = [];
  const flags: string[] = [];
  let text = raw.replace(FLAG_TAG, (m) => {
    flags.push(m.trim().slice(1, -1));
    return "";
  });
  text = text.replace(CITATION_TAG, (_m, c: string) => {
    if (!citations.includes(c)) citations.push(c);
    return "";
  });
  return { text: text.replace(/\s+([.,;:])/g, "$1").trim(), citations, flags };
}
