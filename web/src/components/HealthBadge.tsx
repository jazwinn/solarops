import { useEffect, useState } from "react";
import { api, type HealthResponse } from "../api/client";

type State = { kind: "loading" } | { kind: "ok"; health: HealthResponse } | { kind: "offline" };

const POLL_MS = 30_000;

function describe(h: HealthResponse): { label: string; detail: string; tone: "ok" | "warn" | "bad" } {
  if (h.status === "unavailable") return { label: "Fault check unavailable", detail: "The fault model is not loaded on the server.", tone: "bad" };
  if (!h.pinecone.ok) return { label: "Manuals unavailable", detail: "Readings can be checked, but advice from the manuals can't be given right now.", tone: "warn" };
  if (!h.llm_configured) return { label: "Advice unavailable", detail: "Readings can be checked, but step-by-step advice is switched off.", tone: "warn" };
  return { label: "Ready", detail: "Fault check and manufacturers' manuals are both available.", tone: "ok" };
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
