# SolarOps Triage: operator console

A TypeScript (React + Vite) web interface for the SolarOps Triage Copilot API.
Load a string's telemetry, see its I–V signature against a healthy-string estimate, get
the fault diagnosis with the features that drove it, then run a triage for a sourced,
safety-first procedure.

## Run it

The console talks to the FastAPI service, so start that first (from the repo root):

```bash
uvicorn api.main:app --port 8000          # or: docker compose up -d
```

Then, in `web/`:

```bash
npm install
npm run dev                               # http://localhost:5173
```

The dev server proxies `/api/*` to `http://127.0.0.1:8000`, so the browser makes
same-origin requests and the API needs no CORS configuration. Point it elsewhere with
`SOLAROPS_API_URL=http://host:8000 npm run dev`. For a production build served from
another origin, set `VITE_API_BASE` at build time.

| Script | What it does |
|---|---|
| `npm run dev` | Dev server with hot reload |
| `npm run build` | Type-check, then build to `dist/` |
| `npm test` | Vitest: I–V math, parsing, API client, UI flows (mocked `fetch`) |
| `npm run typecheck` | `tsc -b` over app and tooling configs |
| `npm run gen:api` | Regenerate `src/api/schema.ts` from the FastAPI OpenAPI schema |

## Typed against the backend

`src/api/schema.ts` is generated from the FastAPI app's own OpenAPI schema
(`npm run gen:api`, which imports the Python app directly; no running server needed).
Request and response types therefore come from the same Pydantic models the API
validates with. Re-run it after changing `api/schemas.py`; a mismatch then fails
`npm run typecheck`.

## What the screen shows

- **I–V signature.** The measured curve is fitted through Isc, the maximum power point
  and Voc. The dashed curve is a datasheet estimate for a new, clean string of the same
  inverter model at the reported irradiance. The shaded rectangles are power: their areas
  compare actual and expected output. Each fault has a recognisable shape (shading pulls
  Vmp in, a line-to-line fault shortens Voc, an open circuit flattens to zero current).
- **Diagnosis.** Predicted fault, confidence, all class probabilities and the top three
  SHAP drivers in plain language. Below 60 % confidence the screen asks for field
  verification.
- **Triage report.** Safety actions first, on an amber hazard band, then numbered
  troubleshooting steps and the warranty assessment. Every statement carries its source
  section; anything the backend's grounding check could not verify is flagged inline.
- **How it was produced.** Per-step timing of the agent, the searches it ran, and the
  models used, for auditing a report.

## Design

The palette and type come from the subject, not a template: cell navy and frame
aluminium from PV hardware, ISO 7010 warning amber for safety actions, lockout-tag red
for faults. Headings use Barlow Semi Condensed (modelled on highway signage) and body
text Atkinson Hyperlegible (designed for legibility), both self-hosted. The layout is
high-contrast and light for tablets used outdoors, collapses to one column on phones, and
scrolls to the result after a tap. Keyboard focus is always visible, and reduced-motion
preferences are respected.
