// Plain-language content for people without solar training.
//
// Everything procedural (what to do, thresholds, safety steps) comes from the cited
// LONGi / Huawei documents via the API. The text here only explains *what a fault is*,
// sets expectations and gives an urgency hint; it never states a procedure or a number.

import type { Telemetry } from "../api/client";
import { PRESETS } from "./presets";

// ----------------------------------------------------------------------------
// Step 1: what did you notice?
// ----------------------------------------------------------------------------

export type SituationId = "less_power" | "no_power" | "hot_panels" | "odd_voltage" | "alarm" | "routine" | "question";

export interface Situation {
  id: SituationId;
  title: string;
  hint: string;
  /** Example readings that match this situation (real simulator rows); null = no readings needed. */
  example: Telemetry | null;
  question: string;
}

const preset = (id: string) => PRESETS.find((p) => p.id === id)!.telemetry;

export const SITUATIONS: Situation[] = [
  {
    id: "less_power",
    title: "Making less power than its neighbours",
    hint: "Often shade, dirt or debris on the panels.",
    example: preset("shading"),
    question: "This string makes less power than the others. What's wrong and what should we do?",
  },
  {
    id: "no_power",
    title: "Making no power at all",
    hint: "A string reading zero, or close to it.",
    example: preset("open"),
    question: "This string is producing almost nothing. What should we check?",
  },
  {
    id: "hot_panels",
    title: "Hot panels found on a thermal scan",
    hint: "A drone or handheld infrared camera showed hot spots.",
    example: preset("hotspot"),
    question: "A thermal scan found hot panels on this string. What should we do, and is it covered by warranty?",
  },
  {
    id: "odd_voltage",
    title: "Voltage readings look wrong",
    hint: "Lower than the same string usually shows.",
    example: preset("l2l"),
    question: "The voltage on this string looks wrong. Is it safe, and what should we do?",
  },
  {
    id: "alarm",
    title: "The inverter shows an alarm code",
    hint: "A number on the inverter screen or monitoring app.",
    example: null,
    question: "",
  },
  {
    id: "routine",
    title: "Routine check, nothing obviously wrong",
    hint: "Confirm a string is healthy.",
    example: preset("normal"),
    question: "Routine check: is this string performing normally?",
  },
  {
    id: "question",
    title: "I just have a question",
    hint: "About safety, maintenance, alarms or warranty.",
    example: null,
    question: "",
  },
];

export const alarmQuestion = (code: string) =>
  `The inverter is showing alarm ${code.trim()}. What does it mean, and what should we do?`;

export const QUESTION_IDEAS: string[] = [
  "What protective equipment do we need before touching the panels?",
  "How should the panels be cleaned, and when?",
  "What must be checked before unplugging a string from the inverter?",
  "How soon must a warranty claim be made after finding a fault?",
];

// ----------------------------------------------------------------------------
// The verdict, per fault the model can predict
// ----------------------------------------------------------------------------

export type Urgency = "ok" | "check" | "soon" | "urgent";

export const URGENCY: Record<Urgency, { label: string; detail: string }> = {
  ok: { label: "No action needed", detail: "Keep to the normal maintenance schedule." },
  check: { label: "Check when convenient", detail: "Not dangerous on its own, but it costs energy until fixed." },
  soon: { label: "Arrange a technician soon", detail: "The string is losing output or being damaged until it is fixed." },
  urgent: { label: "Treat as urgent: make safe first", detail: "There may be a live electrical fault. Don't touch cables or connectors." },
};

export interface FaultGuide {
  headline: string;
  meaning: string;
  causes: string[];
  urgency: Urgency;
  who: string;
}

export const FAULT_GUIDE: Record<string, FaultGuide> = {
  Normal: {
    headline: "This string looks healthy",
    meaning: "Its power, voltage and temperature are where they should be for today's sunlight.",
    causes: [],
    urgency: "ok",
    who: "No one needs to visit for this string.",
  },
  Partial_Shading: {
    headline: "Something is shading or covering part of this string",
    meaning:
      "Part of the string is getting less light than the rest, so the panels' bypass diodes are routing power around the shaded part.",
    causes: ["Shade from vegetation, buildings or other rows", "Dirt, dust or bird droppings on the glass", "Something lying on the panels"],
    urgency: "check",
    who: "Site staff can look for shade and dirt; cleaning should follow the manual.",
  },
  Line_to_Line_Fault: {
    headline: "There may be a wiring fault inside this string",
    meaning:
      "The string's voltage is too low for the number of panels it has, as if part of it were short-circuited. Damaged cables can carry current even when the inverter is off.",
    causes: ["Cable insulation damaged by rodents, abrasion or installation", "Water in a connector or junction box", "A shorted panel"],
    urgency: "urgent",
    who: "A qualified electrician only. Keep everyone else away from the string's cables.",
  },
  Open_Circuit: {
    headline: "This string is disconnected and isn't producing power",
    meaning: "Almost no current is flowing, so the circuit is broken somewhere between the panels and the inverter.",
    causes: ["A loose or unplugged connector", "A blown string fuse", "A broken cable"],
    urgency: "soon",
    who: "A qualified technician, following the inverter manual's power-off steps first.",
  },
  Hotspot_Degradation: {
    headline: "Some panels are overheating",
    meaning:
      "Panels on this string are hotter than today's sunlight explains and are losing output. Hot spots can permanently damage a panel.",
    causes: ["A damaged or cracked cell", "A failed bypass diode", "Long-lasting shade or dirt on one area"],
    urgency: "soon",
    who: "A technician with a thermal camera, to confirm and mark the panels.",
  },
};

export const LOW_CONFIDENCE = 0.6;

/** The model's confidence, in words. */
export function confidenceWords(p: number): string {
  if (p >= 0.9) return "very sure";
  if (p >= 0.75) return "fairly sure";
  if (p >= LOW_CONFIDENCE) return "somewhat sure";
  return "not sure";
}

/** Urgency to show: the fault's own, but never "no action" when the model is unsure. */
export function urgencyFor(fault: string, confidence: number): Urgency {
  const base = FAULT_GUIDE[fault]?.urgency ?? "check";
  return confidence < LOW_CONFIDENCE && base === "ok" ? "check" : base;
}

// ----------------------------------------------------------------------------
// Step 2: readings, in plain words
// ----------------------------------------------------------------------------

export type ReadingKey = Exclude<keyof Telemetry, "string_id" | "inverter_model">;

export interface ReadingField {
  key: ReadingKey;
  label: string;
  unit: string;
  step: string;
  help: string;
  term?: TermId;
}

export const READING_GROUPS: { title: string; fields: ReadingField[] }[] = [
  {
    title: "Weather at the time",
    fields: [
      { key: "irradiance_wm2", label: "Sunlight strength", unit: "W/m²", step: "0.1", term: "irradiance",
        help: "From the site's sun sensor. Full summer sun is roughly 1000." },
      { key: "ambient_temp_c", label: "Air temperature", unit: "°C", step: "0.1", help: "Outdoor temperature." },
      { key: "module_temp_c", label: "Panel temperature", unit: "°C", step: "0.1",
        help: "From the sensor on the back of a panel." },
    ],
  },
  {
    title: "Electrical readings",
    fields: [
      { key: "v_mp_v", label: "Working voltage", unit: "V", step: "0.1", term: "vmp",
        help: "String voltage while it is producing power." },
      { key: "i_mp_a", label: "Working current", unit: "A", step: "0.01", term: "imp",
        help: "String current while it is producing power." },
      { key: "v_oc_v", label: "No-load voltage", unit: "V", step: "0.1", term: "voc",
        help: "Voltage with nothing drawing power. Often listed as Voc." },
      { key: "i_sc_a", label: "Short-circuit current", unit: "A", step: "0.01", term: "isc",
        help: "Often listed as Isc." },
    ],
  },
  {
    title: "Equipment",
    fields: [
      { key: "panel_age_years", label: "Panel age", unit: "years", step: "0.1", help: "Years since the panels were installed." },
    ],
  },
];

// ----------------------------------------------------------------------------
// Glossary
// ----------------------------------------------------------------------------

export type TermId =
  | "string" | "inverter" | "irradiance" | "vmp" | "imp" | "voc" | "isc" | "hotspot"
  | "bypass" | "insulation" | "ppe" | "clamp" | "thermal" | "alarm";

export const GLOSSARY: Record<TermId, { term: string; definition: string }> = {
  string: { term: "String", definition: "A chain of solar panels wired one after another, connected to the inverter as one unit." },
  inverter: { term: "Inverter", definition: "The box that turns the panels' DC electricity into AC for the grid. It also monitors each string and raises alarms." },
  irradiance: { term: "Sunlight strength (irradiance)", definition: "How much sunlight reaches the panels, in watts per square metre. More sunlight means more power." },
  vmp: { term: "Working voltage (Vmp)", definition: "The string's voltage while it is producing power, at its best operating point." },
  imp: { term: "Working current (Imp)", definition: "The current flowing while the string produces power. Close to zero means no power." },
  voc: { term: "No-load voltage (Voc)", definition: "The voltage when nothing is drawing power. Too low suggests part of the string is cut out or shorted." },
  isc: { term: "Short-circuit current (Isc)", definition: "The highest current the string can push. It rises and falls with sunlight." },
  hotspot: { term: "Hot spot", definition: "Part of a panel running much hotter than the rest. It wastes power and can damage the panel." },
  bypass: { term: "Bypass diode", definition: "A small part in each panel's junction box that lets power flow around a shaded or damaged section." },
  insulation: { term: "Insulation resistance", definition: "How well the cables are insulated from the ground. Low values mean a leak to earth, which is a safety risk." },
  ppe: { term: "PPE", definition: "Personal protective equipment: insulated gloves, safety footwear, eye protection and the like." },
  clamp: { term: "Clamp meter", definition: "A meter that measures current by clamping around a cable, without disconnecting it." },
  thermal: { term: "Thermal (infrared) scan", definition: "A camera image showing temperature, used to find panels that run hotter than they should." },
  alarm: { term: "Alarm code", definition: "A number the inverter shows when it detects a problem, e.g. 2015 for a lost string." },
};

// ----------------------------------------------------------------------------
// Sources, named the way a non-specialist would recognise them
// ----------------------------------------------------------------------------

const SOURCE_NAMES: Record<string, { short: string; full: string }> = {
  "LONGi Maintenance Manual": { short: "LONGi panel maintenance manual", full: "LONGi PV Module Maintenance Manual V2.0" },
  "LONGi Module User Manual": { short: "LONGi panel user manual", full: "LONGi PV Module User Manual (double-glass bifacial)" },
  "LONGi Warranty": { short: "LONGi warranty", full: "LONGi Limited Warranty (Hi-MO 9, Hi-MO 7 and others)" },
  "SUN2000-100KTL Manual": { short: "Huawei inverter manual", full: "Huawei SUN2000-(75KTL-125KTL) User Manual" },
  "SUN2000-215KTL Manual": { short: "Huawei inverter manual", full: "Huawei SUN2000-(196KTL-215KTL-H3) User Manual" },
  "SUN2000-330KTL Manual": { short: "Huawei inverter manual", full: "Huawei SUN2000-(250KTL-330KTL) User Manual" },
  "Huawei Inverter": { short: "Huawei alarm guide", full: "Huawei Inverter Alarm Reference" },
};

/** "SUN2000-330KTL Manual Sec 8.3" -> { short: "Huawei inverter manual, section 8.3", full: ... } */
export function describeSource(citation: string): { short: string; full: string } {
  const m = citation.match(/^(.*) (Sec|Alarm) (\S+)$/);
  if (!m) return { short: citation, full: citation };
  const [, prefix, kind, id] = m;
  const names = SOURCE_NAMES[prefix!] ?? { short: prefix!, full: prefix! };
  const where = kind === "Alarm" ? `alarm ${id}` : `section ${id}`;
  return { short: `${names.short}, ${where}`, full: `${names.full}, ${where}` };
}
