# PRISM production audit — 2026-12-15

## Scope and baseline
Audit of the Python/FastAPI API, SQLite ledger, episode grouping, authentication, workbench decision boundaries, browser UI, CI, and Render configuration at commit 30d1562fd1ae7dcb56c0386854f0a2e3117d5da1. Render deployment dep-dcgnmunf3r2c73dh1akg was live; the preceding suite had 199 passing tests and controlled-provider browser smoke success.

## Findings and implemented mitigations
| Priority | Finding | Mitigation |
|---|---|---|
| High | Shared SQLite connection could be read during a multi-table rebuild | Serialize connection operations and multi-step API reads with one reentrant lock. |
| High | A model response could arrive after approval, correction, policy change or erasure | Per-user revision gate discards stale response; no action authorization. |
| High | Erasure could expose a weaker suppressed claim on replay | Delete matching source windows for affected evidence episodes, retain replay tombstones. |
| High | Confirming a negative assertion could invert or retract it; conditional feedback could affect another context | Preserve assertion polarity; reject review safely; refuse unsupported context-sensitive corrections. |
| High | Unbounded bodies or malformed inputs could destabilize the API | 128 KiB pre-decoding limit, bounded fields, sanitized validation, fail-closed authentication. |
| Medium | Missing signal cap omitted when only claim quality was supplied | Apply the cap to effective episode evidence quality. |
| Medium | Cubic context-recurrence check | Equivalent run-count computation. |
| Medium | Legacy statement path could attempt implicit extraction | Hosted explicit draft-review requirement; remote legacy endpoints require secure configuration. |
| Medium | UI could retain a stale decision after erasure or conflict | Clear stale advice and score on unavailable historical basis. |
| Medium | Archived evaluation appeared current | Expose commit, date, dataset and protocol provenance; rerun frozen offline protocol in CI. |
| Medium | Render could activate untested code | Blueprint requests checksPass auto-deploy behavior. |
| Low | Workbench framing and browser capabilities were unrestricted | Deny framing, camera/microphone/geolocation; narrow demo CSP. |

## Validation gates
Run full pytest, dashboard JavaScript syntax check, controlled-provider browser E2E, and actual frozen offline diagnostic. Verify current Render commit and health after CI. The audit is not a penetration test or proof that every possible defect is absent. Exact outcomes are recorded by the CI job and deployment, not asserted in advance.

## Remaining production blockers
- Hosted free-tier memory is deliberately ephemeral and single-persona; durable encrypted storage, backup/restore, migration and multi-tenant isolation certification are not implemented.
- Action confidence is not calibrated. YES is an evidence/citation check, not correctness or permission. General semantic conflict/entailment and context-aware correction require further work.
- Worklet 1 official schema and real multimodal ingestion have not been validated. No real personal data should enter this demonstration.
- Controlled provider tests do not measure actual Groq quality or capacity; external requests already sent cannot be recalled.
- Official public-dataset comparisons, calibration, dependency vulnerability review, independent security testing, long-running load/fault testing and resource limits at 10k memories remain outstanding.
- Offline test measurements are synthetic and should not be presented as current real-world accuracy. CI artifacts retain source provenance.
- Any disclosed API key should be rotated by the owner. No secrets are embedded in these changes.
