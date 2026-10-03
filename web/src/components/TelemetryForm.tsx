import type { DocType, Telemetry } from "../api/client";
import { MODULES_PER_STRING } from "../lib/iv";
import { DOC_QUESTIONS, PRESETS, type Preset } from "../lib/presets";

type NumericField = Exclude<keyof Telemetry, "string_id" | "inverter_model">;

interface FieldSpec {
  key: NumericField;
  label: string;
  unit: string;
  step: string;
  /** Full row: "W/m²" plus a 4-digit value does not fit a half-width input. */
  wide?: boolean;
}

const GROUPS: { legend: string; fields: FieldSpec[] }[] = [
  {
    legend: "Conditions",
    fields: [
      { key: "irradiance_wm2", label: "Irradiance", unit: "W/m²", step: "0.1", wide: true },
      { key: "ambient_temp_c", label: "Ambient", unit: "°C", step: "0.1" },
      { key: "module_temp_c", label: "Module", unit: "°C", step: "0.1" },
    ],
  },
  {
    legend: "Electrical",
    fields: [
      { key: "v_mp_v", label: "Vmp", unit: "V", step: "0.1" },
      { key: "i_mp_a", label: "Imp", unit: "A", step: "0.01" },
      { key: "v_oc_v", label: "Voc", unit: "V", step: "0.1" },
      { key: "i_sc_a", label: "Isc", unit: "A", step: "0.01" },
    ],
  },
];

const DOC_TYPE_OPTIONS: { value: DocType; label: string }[] = [
  { value: "module", label: "Module O&M (LONGi)" },
  { value: "inverter", label: "Inverter manuals (Huawei)" },
  { value: "warranty", label: "Module warranty (LONGi)" },
];

export interface FormState {
  telemetry: Telemetry;
  useTelemetry: boolean;
  query: string;
  docTypes: DocType[];
}

interface Props {
  state: FormState;
  onChange: (next: FormState) => void;
  onPredict: () => void;
  onTriage: () => void;
  busy: "predict" | "triage" | null;
  fieldErrors: Record<string, string>;
  activePreset: string | null;
  onPreset: (preset: Preset) => void;
}

export function TelemetryForm({ state, onChange, onPredict, onTriage, busy, fieldErrors, activePreset, onPreset }: Props) {
  const t = state.telemetry;
  const setTelemetry = (patch: Partial<Telemetry>) => onChange({ ...state, telemetry: { ...t, ...patch } });
  const toggleDocType = (value: DocType) => {
    const has = state.docTypes.includes(value);
    const next = has ? state.docTypes.filter((d) => d !== value) : [...state.docTypes, value];
    onChange({ ...state, docTypes: next });
  };
  const canTriage = state.query.trim().length > 0 || state.useTelemetry;
  const errorId = (k: string) => (fieldErrors[k] ? `err-${k}` : undefined);

  return (
    <form
      className="workbench"
      onSubmit={(e) => {
        e.preventDefault();
        if (canTriage && !busy) onTriage();
      }}
    >
      <section className="presets" aria-label="Example strings">
        <h2>Load an example</h2>
        <div className="preset-list">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className="preset"
              aria-pressed={activePreset === p.id}
              onClick={() => onPreset(p)}
            >
              {p.label}
            </button>
          ))}
        </div>
      </section>

      <fieldset className="asset">
        <legend>String</legend>
        <div className="field field-wide">
          <label htmlFor="f-string_id">String ID</label>
          <input
            id="f-string_id"
            value={t.string_id ?? ""}
            onChange={(e) => setTelemetry({ string_id: e.target.value })}
            aria-invalid={!!fieldErrors.string_id}
            aria-describedby={errorId("string_id")}
            autoComplete="off"
            spellCheck={false}
          />
          {fieldErrors.string_id && <small id="err-string_id" className="field-error">{fieldErrors.string_id}</small>}
        </div>
        <div className="field field-wide">
          <label htmlFor="f-inverter_model">Inverter model</label>
          <select id="f-inverter_model" value={t.inverter_model ?? ""} onChange={(e) => setTelemetry({ inverter_model: e.target.value })}>
            {Object.entries(MODULES_PER_STRING).map(([model, n]) => (
              <option key={model} value={model}>{model}, {n} modules</option>
            ))}
          </select>
        </div>
        <NumberField spec={{ key: "panel_age_years", label: "Module age", unit: "yr", step: "0.1" }}
          value={t.panel_age_years} onValue={(v) => setTelemetry({ panel_age_years: v })} error={fieldErrors.panel_age_years} />
      </fieldset>

      {GROUPS.map((g) => (
        <fieldset key={g.legend} className={`group group-${g.legend.toLowerCase()}`}>
          <legend>{g.legend}</legend>
          {g.fields.map((f) => (
            <NumberField key={f.key} spec={f} value={t[f.key]} onValue={(v) => setTelemetry({ [f.key]: v })} error={fieldErrors[f.key]} />
          ))}
        </fieldset>
      ))}

      <div className="actions-predict">
        <button type="button" className="btn btn-secondary" onClick={onPredict} disabled={busy !== null}>
          {busy === "predict" ? "Diagnosing…" : "Diagnose fault"}
        </button>
        <p className="hint">Classifies this string in under a second. No AI text, no documents.</p>
      </div>

      <fieldset className="question">
        <legend>Ask for a triage report</legend>
        <div className="field field-wide">
          <label htmlFor="f-query" className="visually-hidden">Question</label>
          <textarea
            id="f-query"
            rows={3}
            value={state.query}
            maxLength={2000}
            placeholder="What should the crew do about this string?"
            onChange={(e) => onChange({ ...state, query: e.target.value })}
            aria-invalid={!!fieldErrors.query}
            aria-describedby={errorId("query")}
          />
          {fieldErrors.query && <small id="err-query" className="field-error">{fieldErrors.query}</small>}
        </div>
        <div className="suggestions" aria-label="Documentation questions">
          {DOC_QUESTIONS.map((q) => (
            <button key={q} type="button" className="suggestion" onClick={() => onChange({ ...state, query: q, useTelemetry: false })}>
              {q}
            </button>
          ))}
        </div>
        <label className="check">
          <input type="checkbox" checked={state.useTelemetry} onChange={(e) => onChange({ ...state, useTelemetry: e.target.checked })} />
          Include this string's telemetry
        </label>
        <div className="doc-types" role="group" aria-label="Search in">
          <span>Search in</span>
          {DOC_TYPE_OPTIONS.map((o) => (
            <label key={o.value} className="check">
              <input type="checkbox" checked={state.docTypes.includes(o.value)} onChange={() => toggleDocType(o.value)} />
              {o.label}
            </label>
          ))}
        </div>
        <button type="submit" className="btn btn-primary" disabled={busy !== null || !canTriage || state.docTypes.length === 0}>
          {busy === "triage" ? "Running triage…" : "Run triage"}
        </button>
        {state.docTypes.length === 0 && <p className="hint">Choose at least one document type to search.</p>}
      </fieldset>
    </form>
  );
}

interface NumberFieldProps {
  spec: FieldSpec;
  value: number;
  onValue: (v: number) => void;
  error?: string | undefined;
}

function NumberField({ spec, value, onValue, error }: NumberFieldProps) {
  const id = `f-${spec.key}`;
  // The label holds only the name (plus the unit for screen readers); the visible
  // unit inside the input is decorative. Wrapping the unit in the label made the
  // accessible name run together as "IrradianceW/m²".
  return (
    <div className={spec.wide ? "field field-wide" : "field"}>
      <label htmlFor={id}>
        {spec.label}
        <span className="visually-hidden">, {spec.unit}</span>
      </label>
      <span className="input-unit">
        <input
          id={id}
          type="number"
          inputMode="decimal"
          step={spec.step}
          value={Number.isFinite(value) ? value : ""}
          onChange={(e) => onValue(e.target.value === "" ? Number.NaN : Number(e.target.value))}
          aria-invalid={!!error}
          aria-describedby={error ? `err-${spec.key}` : undefined}
        />
        <span className="unit" aria-hidden="true">{spec.unit}</span>
      </span>
      {error && <small id={`err-${spec.key}`} className="field-error">{error}</small>}
    </div>
  );
}
