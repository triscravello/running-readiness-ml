# Running Readiness dashboard (web)

Synthetic educational feature experiment, not a validated coaching system.

## Purpose and scope
A local, development-only interface for exploring the model behind this repository. It has an overview page
(`/`), fixture-only prediction (`/predict`), explanation (`/explain`) and scenario comparison (`/scenarios`) workflows, typed contracts and tests. It is fixture-only: it calls no backend, runs no model and is not a
production inference application. Every page states "Synthetic sample data; no model is running."

## Commands (run inside `web/`)
Requires Node 22.12 or later (developed on 22.17.1).

| Command | Purpose |
|---|---|
| `npm ci` | Install the locked dependencies |
| `npm run dev` | Development server on 127.0.0.1:3000 |
| `npm run build` then `npm start` | Production build, served on loopback |
| `npm run lint` / `npm run typecheck` | Static checks |
| `npm test` | Unit and component tests (Vitest), including form parsing and all three workflows |
| `npx playwright install --only-shell chromium` | One-time browser download |
| `npm run build && npm run test:e2e` | Browser tests, including the automated accessibility scan (needs a current build; uses port 3100) |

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

**State.** Editing, choosing a preset that fills the inputs, or resetting clears the result, and a late response is ignored. Values
stay in page memory only: no storage, cookies, URL parameters, analytics or logging. Reloading clears them.

## Explanation route (`/explain`)

**Eligibility.** Input must be a valid request *and* inside the explanation domain: weekly km 20 to 45, sleep
hours 5.5 to 8, resting HR 45 to 57, soreness 0 to 10, prior injury 0 or 1 (inclusive). The form does not call
the client for anything else. Invalid input and valid-but-ineligible input are reported differently. These are
limits of the explanation method, not recommended values.

**Matching.** Four presets have explanations: class 0, class 0 small change, class 1 and near the threshold.
Other eligible inputs show "No fixture available".

**Chart.** [Recharts](https://recharts.org) 3.10.1 (with `react-is` pinned to the React version) draws a
horizontal diverging bar chart: positive right of zero, negative left, on a symmetric axis. Names and signed
values are printed beside the bars; nothing depends on hover. Animation is off. Colours (blue, amber-brown)
carry no good or bad meaning. A table repeats every value, and a selector shows one feature at a time.

**Order.** Canonical order by default. "Largest magnitude first" is sorting done in the browser for display,
with ties in canonical order. `explanation.v1` has no ranking.

**Reading the values.** Attributions are logit units relative to baseline B0, not probabilities, and not causes.
Positive contributes toward the `needs_recovery_next_day` logit; negative contributes away from it.

**Baseline.** B0 is a zero vector in standardized space, which is the development-feature means in raw space.
It is not an all-zero raw input and not an ideal or healthy runner. The fractional prior injury value is a
mean. Fixture baseline numbers are synthetic.

**Completeness.** The sum of attributions approximately equals output logit minus baseline logit. The documented
tolerance is `|residual| <= 0.002 + 0.005 * |logit difference|`. The returned diagnostics are shown as they are;
the response has no pass/fail field. This says nothing about accuracy, causality or usefulness.

**Failures.** Field validation, domain violation, no fixture, overloaded, unavailable, numerical check failed,
deadline exceeded, cancelled, transport failure and contract mismatch each have a message, with status, code
and `Retry-After` when present. Nothing retries automatically. All are fixtures or test stand-ins; none comes
from a live service, and the interface has no control for forcing them.

**Test coverage of messages.** The explanation component tests render every family above, including the
numerical-failure and domain-violation messages. Cancellation without a status is tested with a stand-in
client. All error wording is written for fixtures and must be revisited before live integration.

## Scenario comparison route (`/scenarios`)

**Supported pairs** (order matters; a reversed or other combination shows "No fixture available"):

| Pair | Original | Modified |
|---|---|---|
| `small_change` | `class0` | `class0_small_change` |
| `decision_change` | `class0` | `class1` |
| `identical` | `near_threshold` | `near_threshold` |

Other identical inputs have no fixture. The identical fixture ranks no features.

**Inputs.** Two forms with five features each. "Copy original to modified" and "Swap scenarios" only edit the
inputs. Any edit, selection of a preset or supported pair (which replaces inputs), copy, swap or reset clears the
result and ignores a pending one.

**Custom values.** Choosing "Custom values" in a preset or pair selector changes no input, so a displayed result
and its submitted-input snapshot stay as they are. This applies to all three workflows.

**Validation.** Both sides must be valid and inside the explanation domain, or nothing is sent. Focus goes to the
first invalid field (original before modified, canonical order); if all are valid, to the first ineligible field
in the same order.

**Atomic.** One `compare` call returns the whole comparison or a failure. No partial result is shown, and
`predict` and `explain` are not called. Every difference is modified minus original.

**Policy `comparison-interpretation.v1`.** Applies only to original attributions, modified attributions and
attribution differences, in **logit** units: above +0.02 is `toward_class_1`, below −0.02 is `toward_class_0`,
otherwise `negligible` (both boundaries inclusive). The returned labels are shown; the browser does not
classify. Overall probability and logit differences have **no materiality classification**. The class
transition is shown as returned. For example, `small_change` moves probability by +0.0052 (no label) while the
weekly km attribution difference of +0.03 logit is `toward_class_1`.

**Charts.** "Original and modified" draws both series on one shared symmetric axis (upper light bar original,
lower dark bar modified). "Attribution differences" draws the returned deltas on their own symmetric axis.

**Ranking.** The response ranks only non-negligible differences. "Returned ranking" (differences view only)
keeps that order, then lists the other features in canonical order, marked "Unranked".

**Failures.** Server-side comparison validation is `invalid_comparison_request`, not the field list used by
prediction and explanation; a body in that other shape is a contract mismatch. Unsupported media type, request
too large, malformed JSON, duplicate keys, domain violation, overload, unavailability, numerical failure,
deadline, cancellation, transport failure and contract mismatch are covered by component tests with simulated
fixture errors or stand-in clients. Nothing retries automatically.

**Privacy and interpretation.** Use hypothetical values; nothing is stored or put in URLs. No scenario is better
or safer than another, and changing an input here says nothing about what would happen to a person.

**Coverage.** Component tests use the three fixtures; altered values, negative differences, a ranking that differs
from magnitude order, returned directions, threshold, probabilities, logits, margins, input differences and class
transition, and late responses use stand-ins. A stand-in test shows only that the browser displays what it is
given; it says nothing about what a backend would send.

**Malformed ranking.** The wire schema allows a ranking that repeats a feature. The page then shows "Malformed
ranking" and no result; the ranking is not de-duplicated. Other ranking rules are not checked.

**Geometry coverage.** No fixture has a negative comparison difference or a zero explanation attribution. Chromium tests draw both views, including the zero
differences of `small_change` and the all-zero differences of `identical`. Negative *difference* bars are checked
only in jsdom. This does not cover zero-value geometry on the separate `/explain` chart, which remains
unverified in Chromium.

## Visualizations
- `/predict`: a plain CSS bar showing probability against the threshold. Near the threshold the end of the
  bar and the marker are hard to tell apart; read the printed numbers.
- `/explain`: the Recharts chart above. At 360 px the plot is narrow, so very small attributions are only a
  few pixels wide; read the printed values. A zero value has no visible bar, and that
  geometry is not verified in Chromium for this chart.
- `/scenarios`: grouped and difference Recharts charts. At 360 px, small bars are only a few pixels wide and
  direction labels wrap onto two lines.

**Reduced text on very narrow screens.** The explanation table's submitted-value cells and the scenario comparison
direction-label table's feature names and labels use 10 px text under the `max-[359px]` responsive variant. Other
numerical columns retain their normal text sizing. Automated reflow checks passed at a 320 px viewport width. 10 px
text is still harder to read.

On narrow screens all three workflow routes place the result below the form, so you must scroll to it; focus does not move.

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

## Failure handling and request lifecycle
Each failure family has its own message. Nothing retries. A second submission while one is pending is ignored; a
response for inputs that have since changed is discarded; a pending request is aborted on reset or unmount. All
error wording is written for fixtures.

## Privacy
Inputs and results live only in page memory. One Chromium test walks twelve states: the overview; the three input
forms; successful prediction, explanation, comparison and differences-view results; validation errors on the three
workflows; and an explanation-ineligible input. In those states it found no `localStorage`, `sessionStorage`,
cookies, IndexedDB databases, Cache Storage entries, service workers, query strings or console messages, and only
same-origin `GET` requests. **Unsupported-fixture failure results were not covered by this walk.**

Separately, a pattern search of the non-test source found no analytics or logging calls. That is static inspection,
not a runtime result. This is not a comprehensive privacy or security audit.

## Accessibility
Practical checks, oriented to WCAG 2.2 AA. **No conformance is claimed.**
- axe-core 4.13.0 (via `@axe-core/playwright`), tags `wcag2a`, `wcag2aa`, `wcag21a`, `wcag21aa`, `wcag22aa`,
  twelve page states at 1280 and 360 px: no violations, nothing suppressed.
- **Incomplete:** at each width the `color-contrast` rule could not decide 14 nodes on the explanation result, 19 on
  the comparison result and 14 on the differences view. Their identities were not recorded; that they are chart text
  is an inference. The differences chart was not manually inspected during L11-7, and no manual inspection resolved
  these findings.
- Chromium tests also cover the skip link, keyboard journeys, focus on the first invalid field, one `h1` and no
  skipped heading levels, unique IDs, 3:1 contrast against white of input, selector and secondary-button borders and
  of the paired comparison chart marks, and no horizontal overflow or split numbers at a 320 px viewport.
  Explanation bars and focus indicators were not measured.
- Manual inspection was partial: comparison input forms, validation errors, the lower overview and wrapped navigation
  were not inspected, and final reinspection was incomplete.
- Not done: actual browser zoom (only viewport width was changed), screen readers, other browsers, forced colours,
  text-spacing overrides. Charts disable animation; the app defines no other motion.

## Project status
Full record: [docs/level-11-dashboard.md](../docs/level-11-dashboard.md). Level 11 is formally closed with qualified
local technical acceptance, within its fixture-only scope. The accepted implementation and closure documentation were
integrated into local `main`. The dashboard has no backend integration and executes no model. Publication and remote
CI observation are separate administrative steps.

| Item | Disposition |
|---|---|
| L11-5 optional local history | Deferred by product scope decision; not implemented, not tested |
| L11-6A static integration feasibility | Assessment complete |
| L11-6B live transport | Deferred; not implemented, not tested |
| L11-6C real development-service check | Deferred; not executed |
| Actual backend compatibility | **NOT VERIFIED** |
| Remote web CI | Passed for published commit `85a0e29` only (below) |

Last local run: 220 unit and component tests, 28 Chromium tests.

Remote web CI passed for published Level 11 commit `85a0e29ab4a466199d25622ee500daa6cd00c00c` on December 3, 2026. GitHub Actions
[run 47138905433](https://github.com/triscravello/running-readiness-ml/actions/runs/47138905433) completed successfully, including dependency installation, lint,
type checking, unit and component tests, production build, Chromium installation and browser tests. Remote test steps
passed; exact remote test counts were not independently observed. This result does not cover later commits.

## Not included
Live service access, proxy, database, persistence, accounts, deployment and real personal data. The forms need
JavaScript. Units are shown only where a field name states them (km, hours).

## Local resources
Measured on an Intel Mac: about 0.6 GB for `node_modules`, plus build output and the Chromium headless shell.
Keep several GiB free.
