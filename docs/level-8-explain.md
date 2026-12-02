# Level 8: Explanations, scenario comparison, and verification limits

This page describes the Level 8 explanation and comparison service as it exists in the repository, and records what has and has not been verified. It separates **implemented functionality**, **synthetic verification**, **measured operational results**, **historical observations** and **unverified claims**. The Level 7 page, [level-7-serve.md](level-7-serve.md), is only a structural reference; it is not evidence of Level 8 behavior. The machine-readable counterpart of this page is [../verification/level8/closure_record.json](../verification/level8/closure_record.json).

## 1. Status and scope (read first)

**Governing disposition (accepted 2026-12-02):** *IMPLEMENTATION COMPLETE WITH RESTRICTED DEVELOPMENT-ONLY ACCEPTANCE; RUNTIME CONSTRUCTION COMPLETE WITH QUALIFIED ACCEPTANCE; FULL PACKAGED OPERATIONAL VERIFICATION INCOMPLETE.*

* This is a **restricted closure contract**, written prospectively. It is not equivalence to the original L8-4D or L8-5 definitions, which were not recovered.
* This page is a **pre-commit closure record**. Two exact local commits have been authorized. Formal closure is established only after both commits are created and a final repository audit passes, and that is reported by the execution report, not by this page.
* **Qualified final content acceptance:** this documentation has been accepted with a limitation. Its technical claims rely on bounded source reads and selected historical-record reads. They do not rest on fresh application testing or on independent re-verification of the complete evidence history.
* **Full operational acceptance is FAIL** in the repository's own records (section 8), and **actual packaged operational verification (C3) was never run**. Nothing here claims production readiness.
* Scope is a **synthetic educational feature experiment**, development-only. It is not a validated coaching system.

**Terminology used on this page and in the closure record:**

* **Implementation completion:** the explanation and comparison functionality exists in the repository.
* **Qualified runtime construction acceptance:** the runtime image was accepted only under the restricted C2 contract (section 10). It is not full packaging acceptance, which was **not achieved**.
* **Actual C3 NOT CONSUMED:** no actual C3 attempt occurred, so it did not run and fail. Its operational behavior is **NOT VERIFIED**.
* **C4 and C5 NOT COMPLETED.** Original C3 specification equivalence is **NOT ESTABLISHED**.
* **Restricted Level 8 closure depends on the two authorized local commits and the final audit.** It is not established by this page.

**Procedural qualification (L8-5):** the L8-5 documentation step passed its reported 13/13 mandatory audit items, but strict procedural compliance is **FAIL**. Two scratch files that were not authorized were created in the session scratchpad, outside the repository, and later deleted. The deletion does not retrospectively authorize their creation. No repository contamination was reported. Qualified final content acceptance has been given; the two local commits are authorized but not yet reflected in this record.

## 2. Model and data limitations

* **Synthetic, development-only model.** Selected approach `partial` (Level 6), decision threshold read from the verified Level 7 handoff (0.5 per [level-7-serve.md](level-7-serve.md)) and returned in each response. `evidence_scope` is `development_only`.
* **Inherited preprocessing limitation.** The historical v1 process used development-wide mean imputation before splitting; the full inherited history is not claimed to be leakage-free.
* **Holdout independence is not restored.** An earlier interrupted L8-2DSV attempt ran a repository-root recursive search that did not exclude the data directory; content access is presumed read and is recorded permanently in the committed stability evidence. Model contamination from that incident is NOT ESTABLISHED, and historical non-access is NOT VERIFIED.
* **No demonstrated generalization, no medical or coaching validity.** Numerical agreement (section 4) is separate from model validity.
* **No dataset-free runtime claim.** The runtime image is a derivative of the Level 7 image, whose inherited layers are carried unchanged and are not claimed dataset-free.

## 3. Explainability architecture

* `src/level8_explain.py`: Integrated Gradients engine over a **private deep copy** of the verified Level 7 model. `ModelRuntime` stays the authoritative prediction source.
* `src/level8_worker.py`: a dedicated worker **process** with length-prefixed IPC (maximum message 65,536 bytes).
* `src/level8_dispatch.py`: a bounded parent-side dispatcher. One dispatcher thread owns the worker handle, all IPC and termination.
* `src/level8_schemas.py`: strict `explanation.v1` models and the parent-side check of worker payloads against a trusted reference.
* `src/level8_compare.py`: a pure layer over two `explanation.v1` responses (`comparison.v1`). It runs no inference and starts no process.
* `src/level8_service.py`: a new FastAPI application (version 5.0.0). It re-registers the Level 7 `/health` and `/predict` routes and the Level 7 validation handler without modifying Level 7.

**Features, in fixed order:** `weekly_km_to_date`, `sleep_hours_last_night`, `resting_hr_morning`, `soreness_score_evening`, `prior_injury`.

## 4. Integrated Gradients method

* Library Captum 0.9.0, `riemann_middle` integration, **800 steps**, one input per call.
* The target is the **pre-sigmoid logit**. Attributions are in logit units, relative to baseline B0.
* **Baseline B0** is the standardized zero vector, i.e. every feature at its development mean. It includes a fractional `prior_injury` of about 0.167. It is **not** a healthy-runner or ideal-athlete reference and is not a valid request input.
* **Completeness gate:** `abs(residual) <= 0.002 + 0.005 * abs(logit difference)`. Prediction and logit parity with `ModelRuntime`: 2e-6.
* **Attribution is not causation.** Attributions describe how this model's output behaves relative to the baseline. They do not show what would happen if a person changed a behavior, and the positive class (`needs_recovery_next_day`) is not a general readiness score.
* **Explanation eligibility** is a check against inclusive development ranges (below). It does not establish clinical validity or statistical in-distribution status.

| Feature | Eligible range | `/predict` bound |
|---|---|---|
| `weekly_km_to_date` | 20 to 45 | 0 to 200 |
| `sleep_hours_last_night` | 5.5 to 8 | 0 to 14 |
| `resting_hr_morning` | 45 to 57 | 30 to 220 |
| `soreness_score_evening` | 0 to 10 | 0 to 10 |
| `prior_injury` | 0 to 1 (integer) | 0 to 1 (integer) |

## 5. Bounded worker and admission control

Source defaults (`DispatcherConfig`). The source labels them **provisional implementation settings, not verified production guarantees**.

* Active jobs at most 1, waiting at most 8, admitted at most 9.
* Request deadline 0.5 s, execution timeout 0.25 s, startup deadline 20 s, shutdown grace 2 s.
* At most 3 worker restarts per 60 s window; breaker cooldown 60 s.
* The worker initializes in the background, so Level 7 stays available while explanations answer 503 until the worker is ready.
* **Supported launch:** one server worker process, no reload. More server workers would each own a worker.
* The HTTP layer never releases dispatcher capacity itself. On timeout, cancellation or client disconnect it only asks the dispatcher to cancel.

## 6. Explanation API contract

Four routes exist. The Level 7 routes are unchanged; there is no `/v1/predict` alias.

* `GET /health`: Level 7 response. It is a **liveness** signal and does **not** show that the explanation worker is ready.
* `POST /predict`: Level 7 response (probability, decision, threshold, device, selected approach).
* `POST /v1/explanations`: body is the Level 7 `PredictionRequest` (strict, no extra fields, finite numbers). Success is `explanation.v1` with `Cache-Control: no-store`: model info, prediction (probability, decision, threshold, logit, decision margin), method, baseline, units, five attributions in canonical order, completeness, eligibility and nine fixed interpretation notices.
* `POST /v1/comparisons`: see section 7.

**Errors (from `src/level8_service.py`):**

| Code | Status | Notes |
|---|---|---|
| Level 7 request validation | 422 | `{"detail": [...]}` shape; never echoes client input |
| `outside_explanation_domain` | 422 | includes bounded violations |
| `explanation_overloaded` | 503 | `Retry-After: 1` |
| `explanation_unavailable` | 503 | `Retry-After: 5` |
| `explanation_numerical_check_failed` | 503 | no `Retry-After` |
| `explanation_deadline_exceeded` | 504 | a success is never returned at or after its deadline |
| client disconnect | 499 | `client_disconnected` |

Structured errors set `Cache-Control: no-store`, except the explanation 499 body, which sets no header.

## 7. Scenario comparison contract

* `POST /v1/comparisons`: body is `{original, modified}`, each a full Level 7 `PredictionRequest`. Body at most **4,096 bytes**; uncompressed `application/json` (UTF-8). Duplicate keys and non-strict JSON are rejected, and errors never echo client text.
* Extra errors: 413 `comparison_request_too_large`, 415 `unsupported_media_type`, 422 `malformed_comparison_json`, `duplicate_json_key`, `invalid_comparison_request`. The explanation codes and statuses above also apply.
* **Admission:** both scenarios are validated before any capacity is taken. Distinct scenarios are admitted atomically (both or neither); identical scenarios use one evaluation.
* Schema `comparison.v1`, policy `comparison-interpretation.v1`. **Every difference is modified minus original**, as unrounded float64.
* **Materiality:** an attribution or difference is `toward_class_1` above +0.02 logit, `toward_class_0` below -0.02, otherwise `negligible`. The ranking is the material attribution differences by descending magnitude, then canonical feature order. Near-ties are not grouped.
* Comparing hypothetical inputs describes this model only. Changing one input can change other features' attributions, and a decision change has no demonstrated real-world meaning.
* **Trust boundary:** `build_comparison` re-checks structure and arithmetic but does not authenticate model execution. Same-worker-generation is an execution requirement of the service.

## 8. Testing and evidence map

All counts below are **historical records**. No test was rerun for this page.

| Milestone | Recorded disposition | Record |
|---|---|---|
| L8-1 numerical | Engine matched an independent exact oracle on 500 development-range inputs (all gates pass, top-1 agreement 1.0) | `numerical_verification.json` |
| L8-2D mixed load | **FAIL** | `mixed_load.json` |
| L8-2DF fault diagnostic | **FAIL** (diagnostic, not an acceptance) | `fault_recovery.json` |
| L8-2DS stability | **NOT VERIFIED** (191 PASS, 10 N/A, 1 NOT VERIFIED; no mandatory gate failed) | `stability_characterization.json` |
| L8-2DSV resource lifecycle | PASS | `stability_characterization.json` |
| Load generator hardening | PASS (measurement system only, not a service result) | `loadgen_verification.json` |
| L8-2DA operational acceptance | **FAIL** (382 PASS, 4 FAIL, 3 NOT VERIFIED, 4 N/A; P4 generator validity and P5 memory growth) | `operational_acceptance.json` |
| L8-2DAV reconciliation | FAIL (original result unchanged) | `operational_acceptance.json` |
| L8-3 comparison | IMPLEMENTATION COMPLETE, restricted development-only scope; **L8-3D and L8-3DI remain FAIL overall** (procedural) | `comparison_verification.json` |
| L8-3DIV real-artifact check | PASS, limited to four staged serving artifacts | `comparison_verification.json`, `frozen_classification.json` |

* **Full operational acceptance: FAIL.** Comparison mixed-load performance: NOT VERIFIED. The comparison work changed the dispatcher, so earlier operational measurements are not guarantees for it.
* L8-2DA's recorded repository-layout run was 222 tests (219 passed, 3 skipped), before the comparison work. L8-3C's submitted reports list 84 dispatcher, 39 worker, 89 API, 56 comparison and 30 engine tests passing.
* L8-0 has no retained record in this repository, so this page does not restate its scope.

## 9. Container packaging

* `Dockerfile.level8`: a local derivative of `running-readiness-level7:4.0.0` (checked as `sha256:2335bca6985513d1db7079f3cf43391da91b193dd475fe5f7303dadde9c2d099`). Built from a staged context, not the repository root. Target `linux/amd64`, intended tag `running-readiness-level8:5.0.0`. Adds ten hash-locked packages, user `10001:10001`, port 8000, one server worker, no reload.
* The container `HEALTHCHECK` is liveness only.
* **Intended run flags:** read-only root, `/tmp` tmpfs (`rw,noexec,nosuid,nodev,size=64m,mode=1777`), `--cap-drop ALL`, `no-new-privileges`, `--init`, no mounts.
* `packaging/level8_stage.py`: positive-allowlist staging (profiles A to D) with pinned sources and no discovery or globbing.
* `Dockerfile.level8-verify` and `requirements-level8-test.lock`: test-only verification targets, never shipped.
* `tests/level8_packaged_client.py` is the **corrected C3R client** (49,986 bytes, SHA-256 `9b9cfccc4e1f80bc0086fbce45db08724049956a949e638614123e091702a4dd`). It replaced the original (44,014 bytes, `6b78e89d451a6d500ba8d1ec89a9c408dfe231f40e53739c12293d6846eebef1`). Its synthetic results apply to that exact source. Adoption does not establish compatibility in this repository context or live packaged behavior.
* The recorded runtime image ID is `sha256:2265f3a076ccc0456af1a586c6c7013ffbab30184a50aedbb1813e0fb6388d28`, from sealed evidence. Docker was not queried for this page.
* The tracked Level 8 requirements lock is `requirements-level8.lock`.

## 10. Historical checkpoint dispositions

Campaigns overlap and are **not** summed into a count of distinct requirements. Historical failures stay failures, and deviations are not retrospectively authorized.

| Checkpoint | Disposition |
|---|---|
| C1 | CLOSED under its accepted consolidated scope |
| C2 | CLOSED under qualified, restricted, point-in-time acceptance |
| C3R | 16/16 synthetic PASS, with procedural qualifications |
| C3P | 15/15 synthetic PASS, with procedural qualifications |
| C3E | technical FAIL, procedural FAIL |
| Resource evaluator | 16/16 synthetic PASS |
| C3ER | 22/22 synthetic PASS, qualified progression; strict original acceptance FAIL; procedural FAIL |
| C3F | 47/48 recorded cases PASS; overall technical FAIL, procedural FAIL, pre-freeze FAIL; unfrozen and unsealed |
| Actual C3 | **NOT CONSUMED**, discontinued |
| C4, C5 | NOT COMPLETED |

* **D03 (C3F):** the helper exited 1 with no report; `helper_alive_at_stop` was True; the fixture's `stall_established` and `stopping` were both True; the stop took 0.395 s; no `held_s` value existed. The earlier attribution to the 1.5 s threshold is withdrawn. The probable cause is a synthetic fixture shared-state race. The exact exception is NOT ESTABLISHED because helper stderr was not retained. No production judge defect is demonstrated, and D03 remains FAIL.
* **Observability limit:** helper liveness and a later server-closed report do not independently prove the stalled upload existed throughout the required interval.
* **Historical inventory** (last established, not freshly verified): 31 normal sealed sets and 38,180 entries (19 engine sets, 23,090 entries; 12 successor sets, 15,090 entries). The damaged C2BR4B set has 93 original entries, 92 matching and one known mismatch; its original seal is INVALID. Combined: 32 sets, 38,273 original entries. Gate A is frozen and unsealed.
* **C3F** is a failed, unsealed checkpoint outside the sealed totals: 3,461 entries and 64,840 KiB as last reported, with two fixture ledgers of 12,689,522 and 12,689,529 bytes (mode 0600). No content digests were ever recorded for them.

## 11. Uncompleted operational verification

All of the following are **NOT VERIFIED**: live API behavior of the packaged runtime, the live burst overload, live shutdown and stalled-upload behavior, live process and descendant observations, live startup-failure behavior, and container-mode `prctl` behavior. Original C3 specification equivalence is **NOT ESTABLISHED**. The adopted client has run only synthetically, and the adopted-client results do not make these claims true.

## 12. Known limitations

* Operational acceptance FAIL (section 8); no availability, capacity, latency or SLO guarantee.
* One-worker, one-active-job design: overload responses (503) are expected under concurrency.
* Explanation eligibility is narrower than `/predict` bounds, so valid predictions can be refused for explanation.
* The comparison trust boundary does not authenticate execution (section 7).
* Load generator deadlines are cooperative, not wall-clock guarantees.
* No continuous preservation claim: historical preservation observations are point-in-time.
* The explanation is a statement about the model, not medical advice and not a causal determination.

## 13. Level 11 integration boundaries

A dashboard may eventually use **deterministic fixtures** or a **separately authorized development-only service**. It may not claim packaged readiness or availability. It must account for:

* `GET /health` (liveness) versus explanation readiness (503 until the worker is ready).
* Strict input validation, and the narrower explanation-eligibility ranges.
* Structured errors, including `Retry-After` 1 and 5 on 503, and 504 deadline responses.
* Schema versions `explanation.v1` and `comparison.v1`, the fixed feature order, and `no-store` responses.
* Development-only model limitations (section 2).

No dashboard, scaffolding, database or dependency is part of Level 8.
