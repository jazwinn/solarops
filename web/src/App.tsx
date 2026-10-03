import { useEffect, useRef, useState } from "react";
import { ApiError, api, type FaultPrediction, type TriageResponse } from "./api/client";
import { Diagnosis } from "./components/Diagnosis";
import { HealthBadge } from "./components/HealthBadge";
import { IVChart } from "./components/IVChart";
import { Blocked, Report } from "./components/Report";
import { type FormState, TelemetryForm } from "./components/TelemetryForm";
import { faultLabel } from "./lib/format";
import { PRESETS, type Preset } from "./lib/presets";

const firstPreset = PRESETS.find((p) => p.id === "hotspot") ?? PRESETS[0]!;

interface Failure {
  message: string;
  requestId: string | null;
}

export function App() {
  const [form, setForm] = useState<FormState>({
    telemetry: firstPreset.telemetry,
    useTelemetry: true,
    query: firstPreset.query,
    docTypes: ["module", "inverter", "warranty"],
  });
  const [activePreset, setActivePreset] = useState<string | null>(firstPreset.id);
  const [busy, setBusy] = useState<"predict" | "triage" | null>(null);
  const [prediction, setPrediction] = useState<{ value: FaultPrediction; latencyMs: number | null } | null>(null);
  const [triage, setTriage] = useState<TriageResponse | null>(null);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [elapsed, setElapsed] = useState(0);
  const abortRef = useRef<AbortController | null>(null);
  const outputRef = useRef<HTMLElement | null>(null);

  // On a single-column (phone/tablet) layout the result appears below the whole form;
  // bring it into view so the tap visibly did something.
  const revealResult = () => {
    if (!window.matchMedia?.("(max-width: 900px)").matches) return;
    const smooth = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    requestAnimationFrame(() => outputRef.current?.scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "start" }));
  };

  useEffect(() => {
    if (busy !== "triage") return;
    const started = performance.now();
    const id = window.setInterval(() => setElapsed((performance.now() - started) / 1000), 250);
    return () => window.clearInterval(id);
  }, [busy]);

  const begin = (kind: "predict" | "triage") => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(kind);
    setFailure(null);
    setFieldErrors({});
    setElapsed(0);
    return ctrl;
  };

  const fail = (err: unknown) => {
    if ((err as Error).name === "AbortError") return;
    if (err instanceof ApiError) {
      setFailure({ message: err.message, requestId: err.requestId });
      setFieldErrors(err.fieldErrors);
    } else {
      setFailure({ message: "Something went wrong in the browser. Reload the page and try again.", requestId: null });
    }
  };

  const onPredict = async () => {
    const ctrl = begin("predict");
    try {
      const res = await api.predictFault(form.telemetry, ctrl.signal);
      setPrediction({ value: res, latencyMs: res.latency_ms });
      setTriage(null);
      revealResult();
    } catch (err) {
      fail(err);
    } finally {
      setBusy(null);
    }
  };

  const onTriage = async () => {
    const ctrl = begin("triage");
    try {
      const res = await api.triage(
        {
          query: form.query,
          telemetry: form.useTelemetry ? form.telemetry : null,
          doc_types: form.docTypes.length === 3 ? null : form.docTypes,
        },
        ctrl.signal,
      );
      setTriage(res);
      setPrediction(res.prediction ? { value: res.prediction, latencyMs: null } : null);
      revealResult();
    } catch (err) {
      fail(err);
    } finally {
      setBusy(null);
    }
  };

  const onPreset = (p: Preset) => {
    setActivePreset(p.id);
    setForm({ ...form, telemetry: p.telemetry, query: p.query, useTelemetry: true });
    setPrediction(null);
    setTriage(null);
    setFailure(null);
    setFieldErrors({});
  };

  const onFormChange = (next: FormState) => {
    if (next.telemetry !== form.telemetry) setActivePreset(null);
    setForm(next);
  };

  const showTelemetry = form.useTelemetry || !triage;
  const stringId = form.telemetry.string_id || "this string";

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <svg viewBox="0 0 32 32" aria-hidden="true" className="brand-mark">
            <rect width="32" height="32" rx="6" />
            <path d="M5 9h22M5 9v14h22V9M5 16h22M12 9v14M20 9v14" className="brand-grid" />
            <path d="M6 21c6 0 11-1 14-4.5S24 9 26 8" className="brand-curve" />
          </svg>
          <div>
            <h1>SolarOps Triage</h1>
            <p className="tagline">Diagnose a PV string, then get a sourced, safety-first procedure.</p>
          </div>
        </div>
        <HealthBadge />
      </header>

      <main className="layout">
        <aside className="input-pane" aria-label="String telemetry and question">
          <TelemetryForm
            state={form}
            onChange={onFormChange}
            onPredict={onPredict}
            onTriage={onTriage}
            busy={busy}
            fieldErrors={fieldErrors}
            activePreset={activePreset}
            onPreset={onPreset}
          />
        </aside>

        <section className="output-pane" aria-live="polite" aria-busy={busy !== null} ref={outputRef}>
          {showTelemetry && (
            <div className="signature">
              <div className="signature-head">
                <h2>I–V signature of {stringId}</h2>
                {prediction && <p className="signature-verdict">Model diagnosis: {faultLabel(prediction.value.predicted_fault)}</p>}
              </div>
              <IVChart telemetry={form.telemetry} />
            </div>
          )}

          {failure && (
            <div className="notice notice-error" role="alert">
              <p>{failure.message}</p>
              {failure.requestId && <p className="muted">Request ID {failure.requestId}</p>}
            </div>
          )}

          {busy === "triage" && (
            <div className="working" role="status">
              <p>
                Screening the request, diagnosing the string, searching the documents and checking every source.
                This usually takes about 10 seconds ({elapsed.toFixed(0)} s so far).
              </p>
              <button type="button" className="btn btn-quiet" onClick={() => { abortRef.current?.abort(); setBusy(null); }}>
                Cancel
              </button>
            </div>
          )}

          {prediction && <Diagnosis prediction={prediction.value} latencyMs={prediction.latencyMs} />}
          {triage?.status === "blocked" && <Blocked result={triage} />}
          {triage?.status === "completed" && <Report result={triage} />}

          {!prediction && !triage && !busy && !failure && (
            <p className="empty">
              Diagnose the fault to see what the model found and why, or run a triage to get the procedure with its sources.
            </p>
          )}
        </section>
      </main>
    </div>
  );
}
