import { useEffect, useState } from "react";
import { api, type HealthResponse } from "../api/client";

type State = { kind: "loading" } | { kind: "ok"; health: HealthResponse } | { kind: "offline" };

const POLL_MS = 30_000;

function describe(h: HealthResponse): { label: string; detail: string; tone: "ok" | "warn" | "bad" } {
  if (h.status === "unavailable") return { label: "Fault model missing", detail: "Train the model, then restart the API.", tone: "bad" };
  if (!h.pinecone.ok) return { label: "Document search offline", detail: "Diagnosis works; triage reports cannot cite sources.", tone: "warn" };
  if (!h.llm_configured) return { label: "Reports unavailable", detail: "No language model key is configured on the server.", tone: "warn" };
  return { label: "All systems ready", detail: `Fault model ${h.model.family ?? ""}, document index connected.`, tone: "ok" };
}

export function HealthBadge() {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    const ctrl = new AbortController();
    const check = () =>
      api.health(ctrl.signal)
        .then((health) => setState({ kind: "ok", health }))
        .catch((err: Error) => { if (err.name !== "AbortError") setState({ kind: "offline" }); });
    void check();
    const id = window.setInterval(check, POLL_MS);
    return () => { ctrl.abort(); window.clearInterval(id); };
  }, []);

  if (state.kind === "loading") return <p className="health health-loading" aria-live="polite">Checking service…</p>;
  if (state.kind === "offline") {
    return (
      <p className="health health-bad" aria-live="polite" title="Start it with: uvicorn api.main:app">
        <span className="dot" aria-hidden="true" />API not reachable
      </p>
    );
  }
  const d = describe(state.health);
  return (
    <p className={`health health-${d.tone}`} aria-live="polite" title={d.detail}>
      <span className="dot" aria-hidden="true" />{d.label}
    </p>
  );
}
