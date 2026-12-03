# Level 11: Educational dashboard closure record

Synthetic educational feature experiment, not a validated coaching system.

This page records what the Level 11 dashboard is, what was verified locally and what was not. Test results and
observations on this page are **historical reports from the implementation milestones**. They were not rerun for
this page. For day-to-day use see [web/README.md](../web/README.md).

## 1. Status and accepted scope

**Final disposition:** *LEVEL 11 CLOSED — IMPLEMENTATION COMPLETE WITH QUALIFIED LOCAL TECHNICAL ACCEPTANCE;
RESTRICTED TO A FIXTURE-ONLY EDUCATIONAL DASHBOARD.*

Publication and remote CI observation are separately controlled (section 15).

The accepted scope is a local, session-only dashboard that shows hand-authored synthetic response fixtures. It
does not execute the trained model and has no connection to any backend. Every page states:

> Synthetic sample data; no model is running.

## 2. Relationship to Level 8

Level 8 remains closed with restricted development-only acceptance and **incomplete full packaged operational
verification**. See [level-8-explain.md](level-8-explain.md) and the
[closure record](../verification/level8/closure_record.json). Level 11 does not reopen or change any Level 8
disposition and closes no Level 8 verification gap. In particular it does not establish:

- completion of actual C3, C4 or C5, or full packaged operational acceptance (recorded as FAIL);
- dataset-free runtime behaviour;
- restored holdout independence;
- historical dataset non-access or content preservation beyond the existing evidence;
- model generalization, medical validity or coaching validity.

The inherited preprocessing limitation stands: the historical v1 process used development-wide mean imputation
before splitting, and the full inherited history is not claimed to be leakage-free.

The Python service is the source the frontend contracts were transcribed from. The dashboard never calls it.

## 3. Implemented architecture

- **Next.js 16.4.6** (App Router), **React 19.2.9** and strict **TypeScript**, in `web/`.
- **Typed contracts.** Zod schemas in `src/lib/contracts/` are a hand transcription of the Python request and
  response contracts. The Python sources remain authoritative.
- **`DashboardClient`** is the interface (`health`, `predict`, `explain`, `compare`). **`FixtureClient`** is its
  only implementation. No live client or proxy exists.
- **Deterministic matching.** Only an input equal, after parsing, to a supported preset or pair has a result.
  Nothing is estimated or interpolated.
- **Charts** use Recharts 3.10.1. The prediction probability bar is plain CSS.
- **Session only.** State lives in page memory.

Validation is **structural**: request bounds, explanation eligibility, and strict response shapes, fixed values and
fixed notices. **Comprehensive semantic validation is not implemented**: the frontend does not check response
arithmetic, correspondence between request and response, direction labels or ranking rules.

One narrow presentation guard exists. If a comparison ranking names a feature more than once, the comparison page
shows "Malformed ranking" and no result. The ranking is not de-duplicated, the wire schema is unchanged, and no
other ranking rule is checked.

The frontend performs no model inference, computes no Integrated Gradients and verifies nothing about backend
operation.

## 4. Route and workflow inventory

All four application routes are statically prerendered. The build also emits `/_not-found` and `/icon.svg`.

| Route | Workflow | Supported fixtures |
|---|---|---|
| `/` | Overview of scope and inputs | none |
| `/predict` | Class, probability and returned threshold | five presets |
| `/explain` | Signed Integrated Gradients attributions, baseline and completeness diagnostics | four presets inside the explanation domain |
| `/scenarios` | Atomic comparison of an original and a modified input | pairs `small_change`, `decision_change`, `identical` |

**Eligibility.** Explanation ranges are narrower than prediction bounds. An input outside them can still be
predicted but is not sent for explanation or comparison. Neither range describes healthy or recommended values.

**Atomic comparison.** One `compare` call returns the whole comparison or a failure. No partial result is shown.

## 5. Contract and scientific interpretation boundaries

- All responses are hand-authored synthetic fixtures. No trained model produced them.
- Class 1 represents `needs_recovery_next_day`. It is not a diagnosis or a coaching instruction.
- Class 0 does not establish clearance to train.
- Probability is not a validated readiness score.
- Returned decisions and thresholds are displayed as given.
- Attributions are in **logit units**. Their signs describe contribution toward or away from the positive-class
  logit relative to the baseline; they do not establish causal effects.
- The baseline is a zero vector in standardized space, that is, the development-feature means. It is not an ideal
  or healthy athlete. Fixture baseline numbers are synthetic.
- Completeness diagnostics do not establish model accuracy or generalization. No pass/fail status is added.

**Comparison policy `comparison-interpretation.v1`.** It applies only to original attributions, modified
attributions and attribution differences, in **logit units**: above +0.02 is `toward_class_1`, below −0.02 is
`toward_class_0`, otherwise `negligible` (both boundaries inclusive). **Overall probability and overall logit
differences have no materiality label.** Every difference is modified minus original. The returned ranking and
direction labels are authoritative; the browser does not classify or re-rank.

## 6. Privacy and request lifecycle

**Lifecycle.** A second submission while one is pending is ignored. Changing inputs, resetting or leaving the page
releases the pending request, and a late response is discarded. Nothing retries automatically. Choosing "Custom
values" in a selector changes no input, so a displayed result stays.

**Browser privacy walk** (`web/tests/e2e/quality.spec.ts`, Chromium, desktop viewport). Twelve states:

| Kind | States |
|---|---|
| Overview | overview |
| Input forms | predict, explain, scenarios |
| Successful results | predict, explain, scenarios, scenarios differences view |
| Validation errors | predict, explain, scenarios |
| Ineligible input | explain |

**Unsupported-fixture ("No fixture available") and other failure results were not covered by this walk.**

*Runtime assertions in those states:* `localStorage`, `sessionStorage`, cookies, IndexedDB, Cache Storage, service
workers, query strings and hashes were empty; console messages were none; every observed request was a same-origin
`GET`. The prediction, explanation and scenario browser tests separately assert empty web storage and cookies in
their own journeys.

*Static inspection:* a pattern search of non-test source under `web/src` found no console, storage, cookie, beacon,
`fetch`, analytics, service-worker, XHR or WebSocket calls. This does not cover framework or dependency code.

Privacy verification is bounded to that source and those states. It is not a comprehensive privacy or security audit.

## 7. Milestone dispositions

| Milestone | Disposition |
|---|---|
| L11-0 | Requirements and architecture complete |
| L11-1 | TECHNICAL PASS — QUALIFIED ACCEPTANCE; **STRICT PROCEDURAL COMPLIANCE FAIL** |
| L11-2 | TECHNICAL PASS — FIXTURE-ONLY ACCEPTANCE; STRICT PROCEDURAL COMPLIANCE PASS BASED ON REPORTED OBSERVATIONS |
| L11-3 | TECHNICAL PASS — FIXTURE-ONLY ACCEPTANCE; STRICT PROCEDURAL COMPLIANCE PASS BASED ON REPORTED OBSERVATIONS |
| L11-4 | TECHNICAL PASS — FIXTURE-ONLY ACCEPTANCE; STRICT PROCEDURAL COMPLIANCE PASS BASED ON REPORTED OBSERVATIONS |
| L11-5 | DEFERRED BY PRODUCT SCOPE DECISION; NOT IMPLEMENTED; NOT TESTED |
| L11-6A | STATIC INTEGRATION FEASIBILITY ASSESSMENT COMPLETE |
| L11-6B | DEFERRED BY PRODUCT SCOPE DECISION; NOT IMPLEMENTED; NOT TESTED |
| L11-6C | DEFERRED; NOT EXECUTED; ACTUAL BACKEND COMPATIBILITY NOT VERIFIED |
| L11-6 overall | Dispositioned with restricted fixture-only scope |
| L11-7 | TECHNICAL PASS; QUALIFIED LOCAL ACCEPTANCE; PROCEDURAL COMPLIANCE QUALIFIED BY INCOMPLETE MANUAL VERIFICATION |
| L11-8A | TECHNICAL PASS; QUALIFIED ACCEPTANCE; **STRICT PROCEDURAL COMPLIANCE FAIL** LIMITED TO AUTOMATIC HARNESS-GENERATED SCRATCH OUTPUT |
| L11-8B | TECHNICAL PASS; FINAL DOCUMENTATION COMMITTED LOCALLY; STRICT PROCEDURAL COMPLIANCE PASS BASED ON REPORTED OBSERVATIONS |
| L11-8C | PREFLIGHT PASS; CONTROLLED STOP (authorization sequencing discrepancy); PROCEDURAL COMPLIANCE PASS BASED ON REPORTED OBSERVATIONS |
| L11-8C-R1 | TECHNICAL PASS; LOCAL INTEGRATION COMPLETE; STRICT PROCEDURAL COMPLIANCE PASS BASED ON REPORTED OBSERVATIONS |

- **L11-1** deviation: scratch output not authorized by that step was created. The failure is preserved.
- **L11-4** history: the first authorization applied the materiality policy to probability, which the contract does
  not do. Work stopped correctly, and the authorization was corrected before implementation. Section 5 states the
  accepted policy.
- There is **no unconditional overall strict procedural compliance PASS** for Level 11. Deferred work is neither
  implemented nor passed.

## 8. Local implementation commit history

Linear, no merges, on branch `level11/l11-1-foundation`, from Level 8 baseline
`4131bbe61a56db64ef16e574c37c0fe0c007a6ce`.

| Milestone | Commit | Subject |
|---|---|---|
| L11-1 | `26ed221460fb3822f2edfe37dd25d1ef9d953290` | feat(web): add dashboard foundation with typed contracts and fixtures |
| L11-2 | `d87d4a5802ec409e56766827a58295ee4ef1db6a` | feat(web): add fixture-only prediction workflow |
| L11-3 | `8e2a0a9603d82a6412781b185d30c9d6432ca296` | feat(web): add fixture-only explanation workflow |
| L11-4 | `3461216e48cdd4a1c81daa0588a5535bab448b33` | feat(web): add fixture-only scenario comparison |
| L11-7 | `2014e81e93186660089f3f5eb3c1e50cbba1b6eb` | feat(web): finish fixture-only dashboard QA and documentation |

Against the baseline these five commits touch 67 unique paths: 65 added, 2 modified (`.gitignore`, `README.md`),
none deleted. The commits are unsigned. This page and its README edits are not part of those five.

A sixth commit, the closure documentation commit, added this page:
`9916ecd03e4ea7eb0ee5af51b21de74f556efa2e`, *docs(web): reconcile Level 11 closure and verification limits*. With it
the paths total 68: 66 added, 2 modified. Later status-only documentation changes are not listed here.

**Local integration (as reported).** The target was commit `9916ecd03e4ea7eb0ee5af51b21de74f556efa2e`, tree
`a2db7204bfb43e2c8058a9862e66112cab3d3ca3`.

- A first attempt (L11-8C) stopped before changing anything: switching to the old `main` first would have exposed
  ignored frontend build output as untracked files. This was a flaw in the authorized sequence.
- In L11-8C-R1, ancestry was verified, then `git update-ref`, given the expected old `main` reference, advanced
  `main` to the accepted descendant. With both branches at the same commit, `git switch main` succeeded.
- Integration created or rewrote no commit and made no merge commit. The feature branch was preserved, and the
  working tree and index were clean afterward.

## 9. Local verification evidence

| Milestone | Unit and component tests | Browser tests |
|---|---|---|
| L11-1 | 70 | 4 |
| L11-2 | 125 | 11 |
| L11-3 | 167 | 16 |
| L11-4 | 212 | 22 |
| L11-7 | 220 | 28 |

Each row is the suite size at that milestone, not additional tests. The final suite is 248 tests (220 + 28).

Final results, **as reported by the L11-7 implementation report**:

| Command (in `web/`) | Result |
|---|---|
| `npm run lint` | exit 0 |
| `npm run typecheck` | exit 0 |
| `npm test` | exit 0, 220/220 in 12 files |
| `npm run build` | exit 0 |
| `npm run test:e2e` | exit 0, 28/28 |

Test quantity does not establish production readiness. Tests using stand-in clients show only that the browser
displays what it is given; they are not evidence of backend compatibility.

**Dependencies.** Runtime: `next`, `react`, `react-dom` (application), `recharts` with `react-is` (charts), `zod`
(contract schemas). Development: TypeScript, ESLint, Tailwind CSS, Vite, Vitest, Testing Library and jsdom (unit
and component tests), Playwright (browser tests), and `@axe-core/playwright` 4.13.0 with transitive `axe-core`
4.13.0 (accessibility scan). Versions are pinned in `web/package.json`. Installing the accessibility dependency
reported 0 vulnerabilities **at that time**; this is not a current audit.

**CI.** [`.github/workflows/web.yml`](../.github/workflows/web.yml) runs on `push` and `pull_request` when `web/**`
or the workflow file changes, with `contents: read` permission, on `ubuntu-24.04` with Node 22.17.1 and a 15 minute
limit. It runs `npm ci`, lint, typecheck, test, build, a headless Chromium install and the browser tests. This is a
static reading. **Remote CI is NOT VERIFIED.**

## 10. Accessibility assessment

**Accessibility conformance is NOT ESTABLISHED.**

**Automated scan:** axe-core 4.13.0, tags `wcag2a`, `wcag2aa`, `wcag21a`, `wcag21aa`, `wcag22aa`, the twelve states
of section 6 at 1280 and 360 px. Zero violations detected; no finding suppressed.

**Incomplete `color-contrast` results,** the same at each width:

| State | Incomplete nodes |
|---|---|
| Explanation result | 14 |
| Comparison result | 19 |
| Comparison differences view | 14 |

The identities of these nodes were not recorded. That they are chart text is an **inference** (the counts match the
number of chart labels), not an observation. The attribution-differences chart was not manually inspected during
L11-7. Manual inspection did not resolve these findings, which are neither violations nor passes.

**Measured contrast:** input, selector and secondary-button borders, and the marks of the paired comparison chart,
met 3:1 against white. Explanation bars and focus indicators were not measured.

**Other automated checks:** document language, route titles, one `h1`, heading order, unique IDs, skip link,
keyboard journeys, focus on the first invalid field, and reflow at a 320 px viewport (no horizontal overflow, no
clipped table cells, no numbers split across lines).

**Reduced text size.** The explanation table's submitted-value cells and the scenario comparison direction-label
table's feature names and labels use 10 px text under the `max-[359px]` responsive variant. Other numerical columns
retain their normal text sizing. Automated reflow checks passed at a 320 px viewport width. This is read from the
source classes; compiled CSS was not inspected. Readability at 10 px remains a limitation.

**Manual inspection** was partial. Comparison input forms, validation-error states, the lower overview and wrapped
navigation were not inspected, and final reinspection was incomplete. Actual browser zoom, screen readers, other
browsers and forced colours were not verified.

## 11. Reporting and documentation reconciliation

The L11-7 commit review found four inaccuracies. They invalidate no reported automated result and show no material
functional defect. The original reports and commit are left as historical observations; these are the corrections.

| # | Earlier statement | Correction |
|---|---|---|
| 1 | L11-7 report: text below 360 px is 10 px in the affected tables | Only the cells listed in section 10, under the `max-[359px]` condition |
| 2 | `web/README.md` noted 10 px text under `/scenarios` only | The explanation submitted-value cells are affected too |
| 3 | Report and `web/README.md`: incomplete-contrast chart text was inspected by eye | Node identities are unrecorded and the differences chart was not inspected (section 10) |
| 4 | `web/README.md`: the privacy walk covered every form and result state | Twelve listed states; no unsupported-fixture failure result (section 6) |

**L11-8A procedural finding.** The closure audit's reads of the Level 8 documentation were authorized, but one was
oversized and the harness automatically saved its output outside the repository. No intentional scratch-file
creation was reported, and this event establishes no unauthorized access to protected artifacts. The no-scratch
requirement was nevertheless not fully satisfied. The technical closure audit remains accepted, with the
disposition shown in section 7.

## 12. Deferred capabilities

- Optional local history (L11-5).
- A live client and server-side proxy (L11-6B). The L11-6A assessment judged this feasible without new
  dependencies from static reading; nothing was built.
- Running against the actual service (L11-6C). **Actual backend compatibility is NOT VERIFIED.**

## 13. Remaining limitations

These are accepted for the restricted fixture-only scope.

- Actual backend compatibility and remote CI: NOT VERIFIED.
- Accessibility conformance: NOT ESTABLISHED.
- Chromium geometry not verified for negative comparison differences or zero explanation attributions; no
  existing fixture produces them.
- Incomplete contrast checks with unrecorded node identities; explanation bar and focus-ring contrast unmeasured.
- Partial manual inspection (section 10).
- Zoom, screen readers, other browsers and forced colours: not verified.
- Very small attribution bars on mobile; on narrow screens results appear below the form and need scrolling.
- 10 px text in the locations listed in section 10.
- Bounded privacy verification; unsupported-fixture failure results were outside the privacy walk.
- No comprehensive semantic response validation.
- Failure wording is written for fixtures and would need revision before any live integration.

## 14. Local development and verification commands

Run inside `web/` with Node 22.12 or later.

```bash
npm ci
npm run dev                # development server on 127.0.0.1:3000
npm run lint
npm run typecheck
npm test
npm run build
npx playwright install --only-shell chromium   # one-time browser download
npm run test:e2e           # needs a current build; uses port 3100
```

## 15. Closure and publication status

Level 11 is formally closed with qualified local technical acceptance. The accepted implementation and closure
documentation were integrated into local main. Publication and remote CI observation are separately controlled
administrative steps. This document records the local closure evidence and does not establish a successful remote
publication or CI run.

Remote CI was not verified at the time of the local closure assessment. Closure establishes no deployment, release
or production readiness, and removes none of the limitations in section 13.
