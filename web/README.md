# Running Readiness dashboard (web)

Synthetic educational feature experiment, not a validated coaching system.

## Purpose and scope
A local, development-only interface for exploring the model behind this repository. It has an overview page
(`/`), a fixture-only prediction workflow (`/predict`), typed contracts and tests. It does not call any backend.

## Commands (run inside `web/`)
Requires Node 22.12 or later (developed on 22.17.1).

| Command | Purpose |
|---|---|
| `npm ci` | Install the locked dependencies |
| `npm run dev` | Development server on 127.0.0.1:3000 |
| `npm run build` then `npm start` | Production build, served on loopback |
| `npm run lint` / `npm run typecheck` | Static checks |
| `npm test` | Unit and component tests (Vitest), including form parsing and the prediction workflow |
| `npx playwright install --only-shell chromium` | One-time browser download |
| `npm run build && npm run test:e2e` | Browser smoke tests (needs a current build; uses port 3100) |

The npm scripts disable Next.js telemetry. If you run `next` directly, set `NEXT_TELEMETRY_DISABLED=1`.

## Fixture mode
There is only fixture mode. `FixtureClient` (`src/lib/client/`) answers known preset inputs from
`src/fixtures/` without network access. Other valid inputs return `no_fixture`; invalid inputs and inputs
outside explanation eligibility are rejected. Failures can be forced with
`new FixtureClient({ simulate: { explain: "overloaded" } })`. Every result carries `source: "fixture"`.

## Prediction route (`/predict`)

**Presets** (from `src/fixtures/presets.ts`), in the order weekly km, sleep hours, resting HR, soreness, prior injury:

| Preset | Inputs | Sample class |
|---|---|---|
| Class 0 example | 28, 7.5, 49, 2, 0 | 0 |
| Class 0, small change | 29, 7.5, 49, 2, 0 | 0 |
| Class 1 example | 42, 5.8, 56, 8, 1 | 1 |
| Near the threshold | 33, 6.9, 51, 4.5, 0 | 0 |
| Outside the explanation domain | 60, 7, 62, 3, 0 | 1 |

**Validation.** All five fields are required. Numbers use plain decimal notation with an optional exponent;
blank, whitespace-only, non-numeric and non-finite text is rejected and never read as zero. Parsed values are
then checked by the unchanged request schema. Prior injury is the integer 0 or 1.

**Eligibility.** Explanation ranges are narrower than prediction bounds. An input outside them is flagged but
can still be submitted. Neither set of ranges describes healthy, safe or recommended values.

**Matching.** Only an input equal to a preset (after parsing, so `28.0` equals `28`) has a result. Any other
valid input shows "No fixture available"; nothing is estimated or interpolated.

**Result.** The class is the response's `decision`, and the threshold is the response's `threshold`; neither is
recomputed. Class 1 is `needs_recovery_next_day`. Class 0 does not establish readiness or health. Extra
decimals are shown when four would make the probability and threshold look equal. All results are synthetic.

**State.** Editing, choosing a preset or resetting clears the result, and a late response is ignored. Values
stay in page memory only: no storage, cookies, URL parameters, analytics or logging. Reloading clears them.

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
Explanation view (L11-3), scenario comparison (L11-4), optional local history of
predefined synthetic fixtures (L11-5), development-service integration (L11-6), final accessibility and
documentation (L11-7).

## Not included
Live service access, proxy, database, persistence, charts, accounts, deployment and real personal data.
No accessibility conformance is claimed. Screen readers have not been tested. The prediction form needs
JavaScript. Units are shown only where a field name states them (km, hours).

## Local resources
Measured on an Intel Mac: about 0.6 GB for `node_modules`, plus build output and the Chromium headless shell.
Keep several GiB free.
