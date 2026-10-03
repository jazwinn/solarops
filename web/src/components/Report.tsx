import type { GroundingResult, TriageResponse } from "../api/client";
import { BLOCK_TITLES, nodeLabel, parseStatement, seconds } from "../lib/format";

// Citation prefix -> the document a technician would recognise (data/raw/docs/sources.json).
const DOC_NAMES: Record<string, string> = {
  "LONGi Maintenance Manual": "LONGi PV Module Maintenance Manual",
  "LONGi Module User Manual": "LONGi PV Module User Manual",
  "LONGi Warranty": "LONGi Limited Warranty (Hi-MO 9, Hi-MO 7)",
  "SUN2000-100KTL Manual": "Huawei SUN2000-(75-125KTL) User Manual",
  "SUN2000-215KTL Manual": "Huawei SUN2000-(196-215KTL-H3) User Manual",
  "SUN2000-330KTL Manual": "Huawei SUN2000-(250-330KTL) User Manual",
  "Huawei Inverter": "Huawei Inverter Alarm Reference",
};

function docName(citation: string): string {
  const prefix = citation.split(/ (?:Sec|Alarm) /)[0] ?? citation;
  return DOC_NAMES[prefix] ?? prefix;
}

function Statement({ raw }: { raw: string }) {
  const s = parseStatement(raw);
  return (
    <>
      <span>{s.text}</span>
      {s.citations.map((c) => (
        <cite key={c} className="source-chip" title={docName(c)}>{c}</cite>
      ))}
      {s.flags.map((f) => (
        <span key={f} className="flag">{f.startsWith("UNCITED") ? "No source given" : f.replace(/^UNVERIFIED: /, "Not found in sources: ")}</span>
      ))}
    </>
  );
}

export function Blocked({ result }: { result: TriageResponse }) {
  const g = result.guardrail;
  return (
    <section className="blocked" role="alert" aria-labelledby="blocked-title">
      <h2 id="blocked-title">{BLOCK_TITLES[g.category] ?? "Request refused"}</h2>
      <p>{g.reason}</p>
      <p className="muted">
        {g.category === "out_of_scope"
          ? "Ask about PV faults, inverter alarms, safety procedures or module warranty."
          : g.category === "guardrail_error"
            ? "Nothing was processed. Try again shortly."
            : "Ask about the safe procedure instead, for example how to isolate the string before work."}
      </p>
    </section>
  );
}

function GroundingAudit({ g }: { g: GroundingResult }) {
  const issues = [
    ...(g.removed_citations ?? []).map((c) => `Removed a citation that was not retrieved: ${c}`),
    ...(g.unsupported_numbers ?? []).map((n) => `Flagged a value not found in its source: ${n}`),
    ...(g.uncited_statements ?? []).map(() => "Flagged a step with no source"),
    // The re-attribution note is informational and shown in its own line below.
    ...(g.notes ?? []).filter((n) => !n.startsWith("Cross-referenced")),
  ];
  const reattributed = Object.entries(g.reattributed_citations ?? {});
  return (
    <div className={`audit ${g.passed ? "audit-ok" : "audit-flagged"}`}>
      <p className="audit-title">
        {g.passed
          ? "Every citation and number in this report was checked against the retrieved sources."
          : "Some statements could not be verified against the retrieved sources."}
      </p>
      {issues.length > 0 && (
        <ul>
          {[...new Set(issues)].map((i) => <li key={i}>{i}</li>)}
        </ul>
      )}
      {reattributed.length > 0 && (
        <p className="muted">
          {reattributed.map(([from, to]) => `${from} is cited through ${to}`).join("; ")}.
        </p>
      )}
    </div>
  );
}

export function Report({ result }: { result: TriageResponse }) {
  const r = result.report;
  if (!r) return null;
  const citations = result.citations ?? [];
  const warrantyAssessed = !/^Not assessed/i.test(r.warranty_assessment);
  const nodes = result.trace.nodes;
  const total = nodes.reduce((s, n) => s + n.latency_ms, 0) || 1;

  return (
    <article className="report" aria-labelledby="report-title">
      <h2 id="report-title">Triage report</h2>
      <p className="answer"><Statement raw={r.operator_answer} /></p>

      {r.immediate_safety_actions.length > 0 && (
        <section className="safety" aria-labelledby="safety-title">
          <h3 id="safety-title">Before anyone touches the equipment</h3>
          <ol>
            {r.immediate_safety_actions.map((a, k) => <li key={k}><Statement raw={a} /></li>)}
          </ol>
        </section>
      )}

      {r.troubleshooting_steps.length > 0 && (
        <section className="steps" aria-labelledby="steps-title">
          <h3 id="steps-title">Troubleshooting</h3>
          <ol>
            {r.troubleshooting_steps.map((s, k) => <li key={k}><Statement raw={s} /></li>)}
          </ol>
        </section>
      )}

      <section className="warranty" aria-labelledby="warranty-title">
        <h3 id="warranty-title">Warranty</h3>
        <p className={warrantyAssessed ? undefined : "muted"}><Statement raw={r.warranty_assessment} /></p>
      </section>

      {result.grounding && <GroundingAudit g={result.grounding} />}

      <section className="sources" aria-labelledby="sources-title">
        <h3 id="sources-title">Sources retrieved</h3>
        {citations.length ? (
          <ul>
            {citations.map((c) => (
              <li key={c}><cite>{c}</cite> <span className="muted">{docName(c)}</span></li>
            ))}
          </ul>
        ) : (
          <p className="muted">No relevant documentation was found for this request.</p>
        )}
      </section>

      <details className="trace">
        <summary>
          How this report was produced <span className="muted">({seconds(result.trace.latency_ms)}, {nodes.length} steps
          {result.trace.retrieval_attempts > 1 ? ", search retried once" : ""})</span>
        </summary>
        <ol className="timeline">
          {nodes.map((n, k) => (
            <li key={`${n.node}-${k}`} style={{ flexGrow: Math.max(n.latency_ms / total, 0.04) }}>
              <span className="timeline-bar" />
              <span className="timeline-name">{nodeLabel(n.node)}</span>
              <span className="timeline-time">{seconds(n.latency_ms)}</span>
            </li>
          ))}
        </ol>
        <h4>Searches run</h4>
        <ul className="queries">
          {result.trace.search_queries.map((q, k) => <li key={k}>{q}</li>)}
        </ul>
        <p className="muted">
          Request {result.trace.request_id}. Language model {result.trace.llm_model}, embeddings {result.trace.embedding_model}.
        </p>
        {result.trace.errors.length > 0 && (
          <ul className="errors">{result.trace.errors.map((e) => <li key={e}>{e}</li>)}</ul>
        )}
      </details>
    </article>
  );
}
