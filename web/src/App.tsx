import { useEffect, useRef, useState } from "react";
import { ApiError, api, type FaultPrediction, type Telemetry, type TriageResponse } from "./api/client";
import { HealthBadge } from "./components/HealthBadge";
import { ActionPlan, Refused, TechnicalDetails, Verdict } from "./components/Results";
import { Ask, Readings, SituationPicker, Step } from "./components/Steps";
import { alarmQuestion, FAULT_GUIDE, SITUATIONS, type SituationId } from "./lib/guide";
import { PRESETS } from "./lib/presets";

interface Failure {
  message: string;
  requestId: string | null;
}

interface Outcome {
  triage: TriageResponse | null;
  prediction: FaultPrediction | null;
  telemetry: Telemetry | null;
  note?: string;
}

const DEFAULT_READINGS = PRESETS.find((p) => p.id === "normal")!.telemetry;

export function App() {
  const [situation, setSituation] = useState<SituationId | null>(null);
  const [haveReadings, setHaveReadings] = useState(false);
  const [telemetry, setTelemetry] = useState<Telemetry>(DEFAULT_READINGS);
  const [usingExample, setUsingExample] = useState(true);
  const [query, setQuery] = useState("");
  const [alarmCode, setAlarmCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const abortRef = useRef<AbortController | null>(null);
  const resultsRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!busy) return;
    const started = performance.now();
    const id = window.setInterval(() => setElapsed((performance.now() - started) / 1000), 250);
    return () => window.clearInterval(id);
  }, [busy]);

  const chooseSituation = (id: SituationId) => {
    const s = SITUATIONS.find((x) => x.id === id)!;
    setSituation(id);
    setQuery(s.question);
    setHaveReadings(s.example !== null);
    if (s.example) {
      setTelemetry(s.example);
      setUsingExample(true);
    }
    setFieldErrors({});
  };

  const fullQuestion = (): string => {
    if (situation === "alarm" && alarmCode) return [alarmQuestion(alarmCode), query.trim()].filter(Boolean).join(" ");
    return query.trim();
  };
  const canSubmit = !busy && (fullQuestion().length > 0 || haveReadings);

  const reveal = () => {
    const smooth = !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    requestAnimationFrame(() => resultsRef.current?.scrollIntoView?.({ behavior: smooth ? "smooth" : "auto", block: "start" }));
  };

  const submit = async () => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const sent = haveReadings ? telemetry : null;
    setBusy(true);
    setFailure(null);
    setFieldErrors({});
    setOutcome(null);
    setElapsed(0);
    reveal();
    try {
      const res = await api.triage({ query: fullQuestion(), telemetry: sent, doc_types: null }, ctrl.signal);
      setOutcome({ triage: res, prediction: res.prediction ?? null, telemetry: sent });
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      // The advice service may be down while the fault model still works: give a novice
      // the plain verdict rather than only an error.
      if (err instanceof ApiError && err.status !== 422 && sent) {
        try {
          const p = await api.predictFault(sent, ctrl.signal);
          setOutcome({ triage: null, prediction: p, telemetry: sent,
            note: "Step-by-step advice is unavailable right now, so this is the fault check only. Try again later for the manufacturer's steps." });
          return;
        } catch {
          /* fall through to the original error */
        }
      }
      if (err instanceof ApiError) {
        setFailure({ message: err.message, requestId: err.requestId });
        setFieldErrors(err.fieldErrors);
      } else {
        setFailure({ message: "Something went wrong in the browser. Reload the page and try again.", requestId: null });
      }
    } finally {
      setBusy(false);
    }
  };

  const triage = outcome?.triage ?? null;
  const headline = outcome?.prediction
    ? FAULT_GUIDE[outcome.prediction.predicted_fault]?.headline ?? outcome.prediction.predicted_fault
    : "Answer from the manufacturers' manuals";

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="/">
          <svg viewBox="0 0 32 32" aria-hidden="true" className="brand-mark">
            <rect x="3" y="7" width="26" height="18" rx="2" />
            <path d="M3 13h26M3 19h26M11.7 7v18M20.3 7v18" />
          </svg>
          <span>SolarOps Triage</span>
        </a>
        <HealthBadge />
      </header>

      <main className="page">
        <section className="intro" aria-labelledby="intro-title">
          <h1 id="intro-title">What's going on with your solar panels?</h1>
          <p className="lede">
            Answer three quick questions. You'll get a plain-English explanation, how urgent it is, and the
            manufacturer's own safety steps, with the manual each step comes from.
          </p>
        </section>

        <form className="flow" onSubmit={(e) => { e.preventDefault(); if (canSubmit) void submit(); }}>
          <Step n={1} title="What did you notice?">
            <SituationPicker value={situation} onChange={chooseSituation} />
          </Step>

          <Step n={2} title="Do you have readings from the monitoring system?"
            hint="Optional. Readings let the tool check the string itself, not just the manuals.">
            <Readings haveReadings={haveReadings} onHaveReadings={setHaveReadings} telemetry={telemetry}
              onTelemetry={(t) => { setTelemetry(t); setUsingExample(false); }}
              usingExample={usingExample} fieldErrors={fieldErrors} />
          </Step>

          <Step n={3} title="Anything to add?">
            <Ask situation={situation} query={query} onQuery={setQuery} alarmCode={alarmCode}
              onAlarmCode={setAlarmCode} error={fieldErrors.query ?? fieldErrors.body} />
          </Step>

          <div className="submit-row">
            <button type="submit" className="btn btn-primary" disabled={!canSubmit}>
              {busy ? "Working on it…" : "Get advice"}
            </button>
            {!canSubmit && !busy && <p className="hint">Pick what you noticed, or type a question.</p>}
          </div>
        </form>

        <section className="results" ref={resultsRef} aria-live="polite" aria-busy={busy}>
          {busy && (
            <div className="working" role="status">
              <span className="working-sun" aria-hidden="true" />
              <div>
                <p><strong>Checking the string and reading the manuals…</strong></p>
                <p className="muted">This usually takes about 10 seconds ({elapsed.toFixed(0)} s so far).</p>
              </div>
              <button type="button" className="btn btn-quiet" onClick={() => { abortRef.current?.abort(); setBusy(false); }}>
                Cancel
              </button>
            </div>
          )}

          {failure && (
            <div className="notice notice-error" role="alert">
              <p>{failure.message}</p>
              {failure.requestId && <p className="muted">Reference {failure.requestId}</p>}
            </div>
          )}

          {outcome && (
            <>
              {outcome.note && <p className="notice notice-warn">{outcome.note}</p>}
              {triage?.status === "blocked" ? (
                <Refused result={triage} />
              ) : (
                <>
                  <Verdict prediction={outcome.prediction} telemetry={outcome.telemetry}
                    answer={triage?.report?.operator_answer ?? null} />
                  {triage && <ActionPlan key={triage.trace.request_id} result={triage} headline={headline} />}
                </>
              )}
              <TechnicalDetails result={triage} prediction={outcome.prediction} telemetry={outcome.telemetry} />
            </>
          )}
        </section>
      </main>

      <footer className="footer">
        <p>
          Guidance only. Electrical work on solar equipment must be done by trained, authorised people
          following the manufacturer's current documentation. Readings in the examples are simulated.
        </p>
      </footer>
    </div>
  );
}
