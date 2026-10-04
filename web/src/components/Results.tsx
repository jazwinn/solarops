import { useState } from "react";
import type { FaultPrediction, GroundingResult, Telemetry, TriageResponse } from "../api/client";
import { nodeLabel, parseStatement, percent, seconds } from "../lib/format";
import {
  confidenceWords,
  describeSource,
  FAULT_GUIDE,
  LOW_CONFIDENCE,
  URGENCY,
  type Urgency,
  urgencyFor,
} from "../lib/guide";
import { expectedEndpoints, powerFraction } from "../lib/iv";
import { Diagnosis } from "./Diagnosis";
import { IVChart } from "./IVChart";
import { Term } from "./Term";

// ----------------------------------------------------------------------------
// Verdict
// ----------------------------------------------------------------------------

const CELLS = 10;

/** Ten solar cells that light up in proportion to the power the string is making. */
function PowerCells({ fraction }: { fraction: number }) {
  const lit = Math.max(0, Math.min(CELLS, Math.round(fraction * CELLS)));
  const text = fraction >= 0.95
    ? "Making about as much power as it should right now."
    : `Making about ${percent(Math.min(fraction, 1))} of the power it should right now.`;
  return (
    <figure className="power">
      <div className="power-cells" role="img" aria-label={text}>
        {Array.from({ length: CELLS }, (_, k) => <span key={k} className={k < lit ? "cell is-lit" : "cell"} />)}
      </div>
      <figcaption>
        <strong>{text}</strong>
        <span className="muted"> Compared with a new, clean string in the same sunlight.</span>
      </figcaption>
    </figure>
  );
}

function UrgencyBadge({ level }: { level: Urgency }) {
  return (
    <p className={`urgency urgency-${level}`}>
      <span className="urgency-mark" aria-hidden="true" />
      <span>
        <strong>{URGENCY[level].label}.</strong> {URGENCY[level].detail}
      </span>
    </p>
  );
}

interface VerdictProps {
  prediction: FaultPrediction | null;
  telemetry: Telemetry | null;
  answer: string | null;
}

export function Verdict({ prediction, telemetry, answer }: VerdictProps) {
  if (!prediction) {
    // Documentation question: the answer is the verdict.
    return (
      <section className="verdict verdict-doc" aria-labelledby="verdict-title">
        <p className="verdict-kicker">Answer from the manufacturers' manuals</p>
        <h2 id="verdict-title" className="verdict-headline">Here's what the manuals say</h2>
        <p className="verdict-answer"><Statement raw={answer ?? ""} /></p>
      </section>
    );
  }
  const guide = FAULT_GUIDE[prediction.predicted_fault];
  const level = urgencyFor(prediction.predicted_fault, prediction.confidence);
  const expected = telemetry
    ? expectedEndpoints({ inverterModel: telemetry.inverter_model ?? "", irradiance: telemetry.irradiance_wm2, ambient: telemetry.ambient_temp_c })
    : null;
  const fraction = telemetry
    ? powerFraction({ isc: telemetry.i_sc_a, voc: telemetry.v_oc_v, imp: telemetry.i_mp_a, vmp: telemetry.v_mp_v }, expected)
    : null;
  const unsure = prediction.confidence < LOW_CONFIDENCE;

  return (
    <section className={`verdict verdict-${level}`} aria-labelledby="verdict-title">
      <p className="verdict-kicker">
        {telemetry?.string_id ? `String ${telemetry.string_id}` : "This string"}
      </p>
      <h2 id="verdict-title" className="verdict-headline">{guide?.headline ?? prediction.predicted_fault}</h2>
      <UrgencyBadge level={level} />
      {fraction !== null && <PowerCells fraction={fraction} />}
      <div className="verdict-body">
        <p>{guide?.meaning}</p>
        {guide && guide.causes.length > 0 && (
          <>
            <h3>Common causes</h3>
            <ul className="causes">{guide.causes.map((c) => <li key={c}>{c}</li>)}</ul>
          </>
        )}
        {guide && <p className="who"><strong>Who should act:</strong> {guide.who}</p>}
        <p className={unsure ? "confidence-note is-unsure" : "confidence-note"}>
          The fault model is <strong>{confidenceWords(prediction.confidence)}</strong> ({percent(prediction.confidence)}).
          {unsure && " Have someone check the string on site before acting on this."}
        </p>
      </div>
    </section>
  );
}

// ----------------------------------------------------------------------------
// Report statements with plain-language sources
// ----------------------------------------------------------------------------

function Statement({ raw }: { raw: string }) {
  const s = parseStatement(raw);
  return (
    <>
      <span>{s.text}</span>
      {s.citations.map((c) => {
        const src = describeSource(c);
        return <cite key={c} className="source-chip" title={`${src.full} (${c})`}>{src.short}</cite>;
      })}
      {s.flags.map((f) => (
        <span key={f} className="flag">
          {f.startsWith("UNCITED") ? "No source: double-check this" : "Not found in the manual: double-check this"}
        </span>
      ))}
    </>
  );
}

function Checklist({ items, idPrefix }: { items: string[]; idPrefix: string }) {
  const [done, setDone] = useState<boolean[]>(() => items.map(() => false));
  return (
    <ol className="checklist">
      {items.map((raw, k) => (
        <li key={k} className={done[k] ? "is-done" : undefined}>
          <input type="checkbox" id={`${idPrefix}-${k}`} checked={done[k] ?? false}
            onChange={() => setDone((d) => d.map((v, i) => (i === k ? !v : v)))} />
          <label htmlFor={`${idPrefix}-${k}`}><Statement raw={raw} /></label>
        </li>
      ))}
    </ol>
  );
}

function plainText(result: TriageResponse, headline: string): string {
  const r = result.report!;
  const clean = (raw: string) => {
    const s = parseStatement(raw);
    const srcs = s.citations.map((c) => describeSource(c).full).join("; ");
    return srcs ? `${s.text} (Source: ${srcs})` : s.text;
  };
  const lines = [headline, "", clean(r.operator_answer)];
  if (r.immediate_safety_actions.length) {
    lines.push("", "SAFETY FIRST (trained, authorised people only):", ...r.immediate_safety_actions.map((a, i) => `${i + 1}. ${clean(a)}`));
  }
  if (r.troubleshooting_steps.length) {
    lines.push("", "Then:", ...r.troubleshooting_steps.map((s, i) => `${i + 1}. ${clean(s)}`));
  }
  lines.push("", `Warranty: ${clean(r.warranty_assessment)}`);
  return lines.join("\n");
}

/** A diagnosed fault that someone will have to fix on site. */
function needsFieldWork(result: TriageResponse): boolean {
  const fault = result.prediction?.predicted_fault;
  return !!fault && fault !== "Normal";
}

function Trust({ g }: { g: GroundingResult | null | undefined }) {
  if (!g) return null;
  return g.passed ? (
    <p className="trust trust-ok">
      Every step above was checked against the manufacturers' manuals before it was shown.
    </p>
  ) : (
    <p className="trust trust-flagged">
      Some lines could not be matched to the manuals. They are marked above: double-check them with a technician.
    </p>
  );
}

export function ActionPlan({ result, headline }: { result: TriageResponse; headline: string }) {
  const r = result.report;
  const [copied, setCopied] = useState(false);
  if (!r) return null;
  const sources = result.citations ?? [];
  const warrantyAssessed = !/^Not assessed/i.test(r.warranty_assessment);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(plainText(result, headline));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2500);
    } catch {
      setCopied(false);
    }
  };

  return (
    <article className="plan" aria-labelledby="plan-title">
      <div className="plan-head">
        <h2 id="plan-title">What to do</h2>
        <div className="plan-actions">
          <button type="button" className="btn btn-quiet" onClick={copy}>{copied ? "Copied" : "Copy for your technician"}</button>
          <button type="button" className="btn btn-quiet" onClick={() => window.print()}>Print</button>
        </div>
      </div>

      {r.immediate_safety_actions.length > 0 ? (
        <section className="safety" aria-labelledby="safety-title">
          <h3 id="safety-title">Make it safe first</h3>
          <p className="safety-who">
            Only trained, authorised people should carry out these steps. If that is not you, copy this
            plan and pass it on. Wear <Term id="ppe">PPE</Term> as the manual says.
          </p>
          <Checklist items={r.immediate_safety_actions} idPrefix="safety" />
        </section>
      ) : needsFieldWork(result) && (
        // The model sometimes omits the safety steps. A novice must never read a fault
        // report with no safety guidance, so say so plainly instead of staying silent.
        <section className="safety" aria-labelledby="safety-title">
          <h3 id="safety-title">Make it safe first</h3>
          <p className="safety-who">
            This answer did not include the manual's safety steps. Don't touch cables or connectors.
            A trained, authorised person must follow the inverter manual's power-off procedure before
            any work on this string.
          </p>
        </section>
      )}

      {r.troubleshooting_steps.length > 0 && (
        <section className="steps" aria-labelledby="steps-title">
          <h3 id="steps-title">Then find and fix the problem</h3>
          <Checklist items={r.troubleshooting_steps} idPrefix="step" />
        </section>
      )}

      {result.prediction && (
        <section className="plan-answer" aria-labelledby="answer-title">
          <h3 id="answer-title">In short</h3>
          <p><Statement raw={r.operator_answer} /></p>
        </section>
      )}

      <section className="warranty" aria-labelledby="warranty-title">
        <h3 id="warranty-title">Warranty</h3>
        <p className={warrantyAssessed ? undefined : "muted"}>
          {warrantyAssessed ? <Statement raw={r.warranty_assessment} /> : "Not assessed for this request. Ask about warranty in step 3 if you need it."}
        </p>
      </section>

      <Trust g={result.grounding} />

      <section className="sources" aria-labelledby="sources-title">
        <h3 id="sources-title">Where this comes from</h3>
        {sources.length ? (
          <ul>{sources.map((c) => <li key={c}>{describeSource(c).full}</li>)}</ul>
        ) : (
          <p className="muted">Nothing relevant was found in the manuals for this request.</p>
        )}
      </section>
    </article>
  );
}

// ----------------------------------------------------------------------------
// Refused requests
// ----------------------------------------------------------------------------

const REFUSAL: Record<string, { title: string; next: string }> = {
  unsafe_request: {
    title: "We can't help with that, because it isn't safe",
    next: "Ask instead how to make the equipment safe before work, for example: what must be checked before unplugging a string?",
  },
  prompt_injection: {
    title: "That request can't be processed",
    next: "Describe the problem with the solar equipment in your own words.",
  },
  out_of_scope: {
    title: "That's outside what this tool covers",
    next: "Ask about the solar panels, the inverter, their alarms, safety, maintenance or warranty.",
  },
  guardrail_error: {
    title: "The safety check is unavailable right now",
    next: "Nothing was processed. Try again in a minute.",
  },
};

export function Refused({ result }: { result: TriageResponse }) {
  const r = REFUSAL[result.guardrail.category] ?? REFUSAL.prompt_injection!;
  return (
    <section className="refused" role="alert" aria-labelledby="refused-title">
      <h2 id="refused-title">{r.title}</h2>
      <p>{result.guardrail.reason}</p>
      <p className="muted">{r.next}</p>
    </section>
  );
}

// ----------------------------------------------------------------------------
// Technical details (for engineers)
// ----------------------------------------------------------------------------

export function TechnicalDetails({ result, prediction, telemetry }: {
  result: TriageResponse | null;
  prediction: FaultPrediction | null;
  telemetry: Telemetry | null;
}) {
  const nodes = result?.trace.nodes ?? [];
  const total = nodes.reduce((s, n) => s + n.latency_ms, 0) || 1;
  return (
    <details className="tech">
      <summary>Technical details for engineers</summary>
      {telemetry && (
        <section aria-labelledby="iv-title">
          <h3 id="iv-title">I–V curve of {telemetry.string_id || "the string"}</h3>
          <IVChart telemetry={telemetry} />
        </section>
      )}
      {prediction && <Diagnosis prediction={prediction} />}
      {result && (
        <section aria-labelledby="trace-title">
          <h3 id="trace-title">How the answer was produced ({seconds(result.trace.latency_ms)})</h3>
          <ol className="timeline">
            {nodes.map((n, k) => (
              <li key={`${n.node}-${k}`} style={{ flexGrow: Math.max(n.latency_ms / total, 0.05) }}>
                <span className="timeline-bar" />
                <span className="timeline-name">{nodeLabel(n.node)}</span>
                <span className="timeline-time">{seconds(n.latency_ms)}</span>
              </li>
            ))}
          </ol>
          <p className="muted">
            Sources: {(result.citations ?? []).join("; ") || "none"}. Searches: {result.trace.search_queries.length}
            {result.trace.retrieval_attempts > 1 ? " (search rewritten once)" : ""}. Request {result.trace.request_id};
            models {result.trace.llm_model} and {result.trace.embedding_model}.
          </p>
          {result.trace.errors.length > 0 && <ul className="errors">{result.trace.errors.map((e) => <li key={e}>{e}</li>)}</ul>}
        </section>
      )}
    </details>
  );
}
