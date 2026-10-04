import type { ReactNode } from "react";
import type { Telemetry } from "../api/client";
import { MODULES_PER_STRING } from "../lib/iv";
import { QUESTION_IDEAS, READING_GROUPS, type ReadingField, SITUATIONS, type SituationId } from "../lib/guide";
import { Term } from "./Term";

/** One numbered step of the guided flow (the steps really are a sequence). */
export function Step({ n, title, children, hint }: { n: number; title: string; hint?: ReactNode; children: ReactNode }) {
  return (
    <fieldset className="step">
      <legend className="step-legend">
        <span className="step-num" aria-hidden="true">{n}</span>
        <span>
          <span className="visually-hidden">Step {n}: </span>
          {title}
        </span>
      </legend>
      {hint && <p className="step-hint">{hint}</p>}
      {children}
    </fieldset>
  );
}

// ----------------------------------------------------------------------------
// Step 1
// ----------------------------------------------------------------------------

export function SituationPicker({ value, onChange }: { value: SituationId | null; onChange: (id: SituationId) => void }) {
  return (
    <div className="situations">
      {SITUATIONS.map((s) => (
        <label key={s.id} className={`situation${value === s.id ? " is-selected" : ""}`}>
          <input type="radio" name="situation" value={s.id} checked={value === s.id} onChange={() => onChange(s.id)} />
          <SituationIcon id={s.id} />
          <span className="situation-text">
            <span className="situation-title">{s.title}</span>
            <span className="situation-hint">{s.hint}</span>
          </span>
        </label>
      ))}
    </div>
  );
}

/** Small line pictograms, drawn for this tool (not an icon font). */
function SituationIcon({ id }: { id: SituationId }) {
  const common = { width: 32, height: 32, viewBox: "0 0 32 32", "aria-hidden": true, className: "situation-icon" } as const;
  switch (id) {
    case "less_power":
      return (<svg {...common}><path d="M6 24h20" /><path d="M9 24v-6M14 24v-10M19 24v-4M24 24v-8" /><path d="M20 6l4 3-4 3" /></svg>);
    case "no_power":
      return (<svg {...common}><path d="M6 16h7M19 16h7" /><path d="M13 12v8M19 12v8" /><path d="M14 6l4 4M18 6l-4 4" /></svg>);
    case "hot_panels":
      return (<svg {...common}><rect x="5" y="9" width="22" height="14" rx="1" /><path d="M5 16h22M12 9v14M20 9v14" /><circle cx="16" cy="12.5" r="2.2" className="fill" /></svg>);
    case "odd_voltage":
      return (<svg {...common}><path d="M4 18h5l3-8 4 14 3-9 2 3h7" /></svg>);
    case "alarm":
      return (<svg {...common}><rect x="7" y="5" width="18" height="22" rx="2" /><path d="M11 11h10M11 15h6" /><path d="M16 19v3" /><circle cx="16" cy="24.5" r=".6" className="fill" /></svg>);
    case "routine":
      return (<svg {...common}><circle cx="16" cy="16" r="10" /><path d="M11 16.5l3.5 3.5L21 13" /></svg>);
    case "question":
      return (<svg {...common}><circle cx="16" cy="16" r="10" /><path d="M13 13a3 3 0 1 1 4.2 2.8c-.8.4-1.2 1-1.2 1.9v.8" /><circle cx="16" cy="21.5" r=".6" className="fill" /></svg>);
  }
}

// ----------------------------------------------------------------------------
// Step 2
// ----------------------------------------------------------------------------

interface ReadingsProps {
  haveReadings: boolean;
  onHaveReadings: (v: boolean) => void;
  telemetry: Telemetry;
  onTelemetry: (t: Telemetry) => void;
  usingExample: boolean;
  fieldErrors: Record<string, string>;
}

export function Readings({ haveReadings, onHaveReadings, telemetry: t, onTelemetry, usingExample, fieldErrors }: ReadingsProps) {
  const set = (patch: Partial<Telemetry>) => onTelemetry({ ...t, ...patch });
  return (
    <>
      <div className="choice" role="radiogroup" aria-label="Do you have readings?">
        <label className={`choice-opt${haveReadings ? " is-selected" : ""}`}>
          <input type="radio" name="have-readings" checked={haveReadings} onChange={() => onHaveReadings(true)} />
          Yes, I have readings
        </label>
        <label className={`choice-opt${!haveReadings ? " is-selected" : ""}`}>
          <input type="radio" name="have-readings" checked={!haveReadings} onChange={() => onHaveReadings(false)} />
          No, just answer from the manuals
        </label>
      </div>

      {haveReadings && (
        <div className="readings">
          {usingExample && (
            <p className="example-note">
              Example readings are filled in so you can try it. Replace them with your own from the monitoring system.
            </p>
          )}
          <div className="reading-group">
            <h3 className="reading-group-title">Which <Term id="string">string</Term>?</h3>
            <div className="field-row">
              <div className="field">
                <label htmlFor="f-string_id">String name or ID</label>
                <input id="f-string_id" value={t.string_id ?? ""} autoComplete="off" spellCheck={false}
                  onChange={(e) => set({ string_id: e.target.value })}
                  aria-invalid={!!fieldErrors.string_id}
                  aria-describedby={fieldErrors.string_id ? "err-string_id" : undefined} />
                {fieldErrors.string_id && <small id="err-string_id" className="field-error">{fieldErrors.string_id}</small>}
              </div>
              <div className="field">
                <span className="label-row">
                  <label htmlFor="f-inverter_model">Inverter model</label>
                  <Term id="inverter" label="What is an inverter?">?</Term>
                </span>
                <select id="f-inverter_model" value={t.inverter_model ?? ""} onChange={(e) => set({ inverter_model: e.target.value })}>
                  {Object.keys(MODULES_PER_STRING).map((m) => <option key={m} value={m}>{m}</option>)}
                </select>
                <small className="field-help">Printed on the inverter's label.</small>
              </div>
            </div>
          </div>
          {READING_GROUPS.map((g) => (
            <div key={g.title} className="reading-group">
              <h3 className="reading-group-title">{g.title}</h3>
              <div className="field-row">
                {g.fields.map((f) => (
                  <NumberField key={f.key} field={f} value={t[f.key]} error={fieldErrors[f.key]}
                    onValue={(v) => set({ [f.key]: v })} />
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </>
  );
}

function NumberField({ field: f, value, onValue, error }: { field: ReadingField; value: number; onValue: (v: number) => void; error?: string | undefined }) {
  const id = `f-${f.key}`;
  const helpId = `help-${f.key}`;
  return (
    <div className="field">
      <span className="label-row">
        <label htmlFor={id}>
          {f.label}
          <span className="visually-hidden">, {f.unit}</span>
        </label>
        {f.term && <Term id={f.term} label={`What is ${f.label.toLowerCase()}?`}>?</Term>}
      </span>
      <span className="input-unit">
        <input id={id} type="number" inputMode="decimal" step={f.step}
          value={Number.isFinite(value) ? value : ""}
          onChange={(e) => onValue(e.target.value === "" ? Number.NaN : Number(e.target.value))}
          aria-invalid={!!error}
          aria-describedby={[helpId, error ? `err-${f.key}` : ""].filter(Boolean).join(" ")} />
        <span className="unit" aria-hidden="true">{f.unit}</span>
      </span>
      <small id={helpId} className="field-help">{f.help}</small>
      {error && <small id={`err-${f.key}`} className="field-error">{error}</small>}
    </div>
  );
}

// ----------------------------------------------------------------------------
// Step 3
// ----------------------------------------------------------------------------

interface AskProps {
  situation: SituationId | null;
  query: string;
  onQuery: (q: string) => void;
  alarmCode: string;
  onAlarmCode: (c: string) => void;
  error?: string | undefined;
}

export function Ask({ situation, query, onQuery, alarmCode, onAlarmCode, error }: AskProps) {
  return (
    <>
      {situation === "alarm" && (
        <div className="field alarm-field">
          <span className="label-row">
            <label htmlFor="f-alarm">Which alarm code does it show?</label>
            <Term id="alarm" label="What is an alarm code?">?</Term>
          </span>
          <input id="f-alarm" inputMode="numeric" pattern="[0-9]*" maxLength={6} placeholder="e.g. 2015"
            value={alarmCode} onChange={(e) => onAlarmCode(e.target.value.replace(/\D/g, ""))} />
        </div>
      )}
      <div className="field">
        <label htmlFor="f-query">Your question, in your own words</label>
        <textarea id="f-query" rows={3} maxLength={2000} value={query}
          placeholder="For example: is it safe to go near this string?"
          onChange={(e) => onQuery(e.target.value)}
          aria-invalid={!!error} aria-describedby={error ? "err-query" : undefined} />
        {error && <small id="err-query" className="field-error">{error}</small>}
      </div>
      {situation === "question" && (
        <div className="ideas">
          <p className="ideas-title">Or pick one:</p>
          {QUESTION_IDEAS.map((q) => (
            <button key={q} type="button" className="idea" onClick={() => onQuery(q)}>{q}</button>
          ))}
        </div>
      )}
    </>
  );
}
