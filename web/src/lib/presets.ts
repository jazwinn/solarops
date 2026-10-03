import type { Telemetry } from "../api/client";

export interface Preset {
  id: string;
  label: string;
  expectedFault: string;
  query: string;
  telemetry: Telemetry;
}

// Real rows from data/eval/golden_eval.jsonl: fresh simulator draws on a different seed
// from the training data, so the classifier never saw them.
export const PRESETS: Preset[] = [
  {
    id: "normal",
    label: "Healthy string",
    expectedFault: "Normal",
    query: "Routine check: is this string performing normally?",
    telemetry: {
      string_id: "INV01-S01", inverter_model: "SUN2000-100KTL-M1", irradiance_wm2: 990.7, ambient_temp_c: 21.1,
      module_temp_c: 57.3, v_mp_v: 832.3, i_mp_a: 13.39, v_oc_v: 1000.4, i_sc_a: 14.44, panel_age_years: 3.6,
    },
  },
  {
    id: "shading",
    label: "Afternoon underperformance",
    expectedFault: "Partial_Shading",
    query: "This string underperforms every afternoon. Diagnose it and give next steps.",
    telemetry: {
      string_id: "INV12-S16", inverter_model: "SUN2000-330KTL-H1", irradiance_wm2: 324.8, ambient_temp_c: 38.1,
      module_temp_c: 50.1, v_mp_v: 951.7, i_mp_a: 3.85, v_oc_v: 1273.3, i_sc_a: 4.43, panel_age_years: 8.7,
    },
  },
  {
    id: "l2l",
    label: "Low string voltage",
    expectedFault: "Line_to_Line_Fault",
    query: "String voltage looks wrong on this one. What fault is it and is it safe to work on?",
    telemetry: {
      string_id: "INV08-S03", inverter_model: "SUN2000-215KTL-H3", irradiance_wm2: 296.8, ambient_temp_c: 32.3,
      module_temp_c: 46.9, v_mp_v: 889.9, i_mp_a: 4.4, v_oc_v: 1073.7, i_sc_a: 4.41, panel_age_years: 1.4,
    },
  },
  {
    id: "open",
    label: "String producing nothing",
    expectedFault: "Open_Circuit",
    query: "This string is producing almost nothing. Triage it.",
    telemetry: {
      string_id: "INV06-S01", inverter_model: "SUN2000-330KTL-H1", irradiance_wm2: 811.1, ambient_temp_c: 28.3,
      module_temp_c: 60.1, v_mp_v: 1095.1, i_mp_a: 0.16, v_oc_v: 1364.7, i_sc_a: 0.02, panel_age_years: 9.5,
    },
  },
  {
    id: "hotspot",
    label: "Hot modules on IR scan",
    expectedFault: "Hotspot_Degradation",
    query: "IR drone flagged this string. What do I do and is it a warranty case?",
    telemetry: {
      string_id: "INV06-S04", inverter_model: "SUN2000-330KTL-H1", irradiance_wm2: 902.6, ambient_temp_c: 8.0,
      module_temp_c: 52.1, v_mp_v: 1126.9, i_mp_a: 10.01, v_oc_v: 1421.3, i_sc_a: 11.87, panel_age_years: 9.2,
    },
  },
];

// Answerable from the LONGi / Huawei documents in the knowledge base.
export const DOC_QUESTIONS: string[] = [
  "What temperature difference between cells counts as a hot spot in an infrared inspection?",
  "What does alarm 2062 Low Insulation Resistance mean, and how is it handled?",
  "Before removing PV connectors, what string current must the clamp meter show?",
  "How soon after a defect is found must a LONGi warranty claim be submitted?",
];
