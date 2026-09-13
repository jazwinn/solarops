import type { FaultPrediction } from "../api/client";
import { FAULT_MEANING, faultLabel, featureLabel, formatValue, percent, seconds } from "../lib/format";

const LOW_CONFIDENCE = 0.6;

interface Props {
  prediction: FaultPrediction;
  latencyMs?: number | null | undefined;
}

export function Diagnosis({ prediction: p, latencyMs }: Props) {
  const probabilities = Object.entries(p.class_probabilities).sort((a, b) => b[1] - a[1]);
  const maxMagnitude = Math.max(...p.top_drivers.map((d) => d.magnitude), 1e-9);
  const healthy = p.predicted_fault === "Normal";

  return (
    <section className="diagnosis" aria-labelledby="diagnosis-title">
      <div className="diagnosis-head">
        <h2 id="diagnosis-title" className={`fault fault-${healthy ? "ok" : "bad"}`}>{faultLabel(p.predicted_fault)}</h2>
        <p className="confidence">
          <strong>{percent(p.confidence)}</strong> model confidence
          {latencyMs != null && <span className="muted">, {seconds(latencyMs)}</span>}
        </p>
      </div>
      <p className="fault-meaning">{FAULT_MEANING[p.predicted_fault] ?? ""}</p>
      {p.confidence < LOW_CONFIDENCE && (
        <p className="notice notice-warn" role="note">
          Low confidence. Verify the string in the field before acting on this diagnosis.
        </p>
      )}

      <div className="diagnosis-grid">
        <div>
          <h3>Why the model thinks so</h3>
          <ol className="drivers">
            {p.top_drivers.map((d) => (
              <li key={d.feature}>
                <span className="driver-name">{featureLabel(d.feature)}</span>
                <span className="driver-value">{formatValue(d.feature, d.value)}</span>
                <span className="driver-bar" aria-hidden="true">
                  <span
                    className={d.direction === "increases" ? "toward" : "away"}
                    style={{ width: `${(d.magnitude / maxMagnitude) * 100}%` }}
                  />
                </span>
                <span className="driver-effect">
                  {d.direction === "increases" ? "points toward" : "points away from"} {faultLabel(p.predicted_fault).toLowerCase()}
                </span>
              </li>
            ))}
          </ol>
          <p className="footnote">Ranked by SHAP contribution ({p.explanation_units.replace("_", "-")}).</p>
        </div>
        <div>
          <h3>All fault classes</h3>
          <ul className="probabilities">
            {probabilities.map(([fault, prob]) => (
              <li key={fault} className={fault === p.predicted_fault ? "top" : undefined}>
                <span>{faultLabel(fault)}</span>
                <span className="prob-bar" aria-hidden="true"><span style={{ width: `${prob * 100}%` }} /></span>
                <span className="prob-value">{percent(prob, prob > 0 && prob < 0.01 ? 1 : 0)}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </section>
  );
}
