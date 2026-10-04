# SolarOps Triage: console

A guided web interface for the SolarOps Triage Copilot API, written for people **without
solar training** (site managers, asset owners, new technicians) as much as for engineers.

1. **What did you notice?** Plain situations such as "Making less power than its
   neighbours" or "The inverter shows an alarm code".
2. **Do you have readings?** Optional. Fields have plain names ("No-load voltage") with a
   one-line explanation and a tap-to-open glossary; example readings are filled in to try it.
3. **Anything to add?** A question in your own words, or an alarm code.

The result leads with a verdict in everyday words: what is wrong, how urgent it is, and who
should act, plus a strip of ten solar cells showing how much of its expected power the string
is making. Below it is the manufacturer's procedure as a checklist, safety steps first, each
tied to the LONGi or Huawei document it comes from ("Huawei inverter manual, section 8.3"),
with *Copy for your technician* and *Print*. The I–V curve, model drivers and agent trace are
kept under **Technical details for engineers**.

Explanations, urgency hints and the glossary live in `src/lib/guide.ts` and never state a
procedure or a threshold: those come only from the cited documents. If a fault report
arrives without safety steps, the page says so and tells the reader not to touch cables or
connectors, rather than showing a plan with no safety guidance.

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

## Design

Plain language first, detail on demand. One readable column; the three steps sit on a
numbered rail because they are a sequence. Colour always carries meaning: blue is interactive
or selected, amber is reserved for safety steps, and green / blue / orange / red mark
urgency. Headings use Barlow Semi Condensed (modelled on road signage) and text uses Atkinson
Hyperlegible (designed for legibility), both self-hosted. Every control is a real form
element with a label, keyboard focus is always visible, reduced-motion preferences are
respected, the layout works down to phone width, and the plan prints as a clean handout.
