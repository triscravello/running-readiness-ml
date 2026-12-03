# Running Readiness dashboard (web)

Synthetic educational feature experiment, not a validated coaching system.

## Purpose and scope
A local, development-only interface for exploring the model behind this repository. Level 11 milestone 1
provides an overview page, typed contracts, a fixture client and tests. It does not call any backend.

## Commands (run inside `web/`)
Requires Node 22.12 or later (developed on 22.17.1).

| Command | Purpose |
|---|---|
| `npm ci` | Install the locked dependencies |
| `npm run dev` | Development server on 127.0.0.1:3000 |
| `npm run build` then `npm start` | Production build, served on loopback |
| `npm run lint` / `npm run typecheck` | Static checks |
| `npm test` | Unit and component tests (Vitest) |
| `npx playwright install --only-shell chromium` | One-time browser download |
| `npm run build && npm run test:e2e` | Browser smoke tests (needs a current build; uses port 3100) |

The npm scripts disable Next.js telemetry. If you run `next` directly, set `NEXT_TELEMETRY_DISABLED=1`.

## Fixture mode
There is only fixture mode. `FixtureClient` (`src/lib/client/`) answers known preset inputs from
`src/fixtures/` without network access. Other valid inputs return `no_fixture`; invalid inputs and inputs
outside explanation eligibility are rejected. Failures can be forced with
`new FixtureClient({ simulate: { explain: "overloaded" } })`. Every result carries `source: "fixture"`.

## Fixture limitations
- All values are hand-chosen or derived once from hand-chosen logits and attributions. No model produced them.
- The baseline values, artifact digest (all zeros, matching no file) and model metadata are placeholders.
- `device: "cpu"` and Captum version `0.9.0` only mirror the contract's shape.
- Passing tests show the UI code agrees with the transcribed contracts, not with a running service.

## Contract sources
The Python sources are authoritative; `src/lib/contracts/` is a hand transcription.
- `src/level7_service.py`, `src/level7_runtime.py`: health, predict, request bounds, decision rule
- `src/level8_service.py`, `src/level8_dispatch.py`: routes, error codes, statuses, `Retry-After`
- `src/level8_schemas.py`, `src/level8_explain.py`: `explanation.v1`, units, eligibility ranges
- `src/level8_compare.py`: `comparison.v1`
- `docs/level-8-explain.md`: limitations and verification status

Unresolved: feature units, the soreness scale's direction and anchors, and the meaning or time window of
`prior_injury` are not defined in these sources, so labels are neutral.

## Planned
Prediction form (L11-2), explanation view (L11-3), scenario comparison (L11-4), optional local history of
predefined synthetic fixtures (L11-5), development-service integration (L11-6), final accessibility and
documentation (L11-7).

## Not included
Live service access, proxy, database, persistence, charts, accounts, deployment and real personal data.
No accessibility conformance is claimed.

## Local resources
Measured on an Intel Mac: about 0.6 GB for `node_modules`, plus build output and the Chromium headless shell.
Keep several GiB free.
