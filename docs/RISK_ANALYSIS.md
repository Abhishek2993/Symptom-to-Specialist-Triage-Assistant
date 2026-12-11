# Risk analysis

**Version 0.6 (draft, Phase 4).** Written in the spirit of ISO 14971 (hazard → cause →
control → residual risk). This is a lightweight, lifecycle document: it was started before
any model was built and is updated at the end of each phase, with residual-risk estimates
replaced by measured values as the evaluation produces them.

Severity (S): 1 negligible · 2 minor · 3 serious · 4 critical · 5 catastrophic.
Probability (P), before controls: 1 improbable … 5 frequent. Estimates are the author's
judgement until replaced by evaluation results.

| ID | Hazard | Cause | S | P | Control (implemented in) | Verification | Residual |
|---|---|---|---|---|---|---|---|
| H1 | Emergency classified as ROUTINE/URGENT (under-triage) | Model error; missing question; atypical presentation | 5 | 3 | Red-flag rules before any model (P1 ✅); monotone rules, three-valued logic, gate-soundness check at load (P1 ✅); risk-weighted urgency over full differential with calibrated probabilities and validation-tuned thresholds (P2 ✅); escalate-only policy (P2 ✅ `combine`, P5) | 57 rule cases; property tests: screening urgency = full-knowledge urgency (P1 ✅); under-triage rate + emergency sensitivity with CIs (P2, P3, P8) | TBD – measured |
| H2 | Red flag missed because it was only in free text | Free-text understanding failure | 5 | 3 | Checklist shown to everyone regardless of free text; trip-wire can only add a confirmation question, never clear one (P1 ✅) | 62 must-catch phrasings, all caught (P1 ✅) | Low (checklist is the safety net); trip-wire is English-only |
| H3 | Confident answer for a condition outside the 49 modelled | Closed-world classifier | 4 | 4 | Complaint-level gate: only the 93 DDXPlus chief complaints are accepted (P3 ✅); answer-level check and never-ROUTINE default for out-of-scope (P7/P8) | Out-of-scope vignettes (P8) | Medium: complaint gate cannot see e.g. knee pain under "pain somewhere" |
| H4 | Fabricated or unsupported explanation | LLM hallucination | 3 | 3 | Grounding-support rule: a candidate is explained only if its sources rank among the top conditions for the patient's symptoms, else "insufficient information" (P4 ✅); mandatory citations + post-hoc citation validator (P5) | Faithfulness evaluation (P5) | TBD |
| H5 | Wrong symptom in the doctor summary | LLM rewriting user input | 3 | 2 | Summary is a deterministic template of the user's answers (P7) | Unit tests (P7) | Low |
| H6 | User treats output as a diagnosis and delays care | Over-reliance | 4 | 3 | Non-dismissable disclaimers; wording guidelines; emergency numbers everywhere (P7) | UI review checklist (P7) | Medium (inherent to self-triage) |
| H7 | Health data disclosed to third parties | Cloud LLM; logs; Overpass / map tiles | 3 | 3 | Stateless backend; no answer logging; local default; coarse generic facility queries; disclosure (P5–P7) | DATA_FLOW.md audit; log-content test (P7) | Low (local) / Medium (cloud) |
| H8 | User sent to a closed or wrong facility | Sparse / stale OpenStreetMap data | 3 | 4 | Show "hours unknown"; emergency number shown before any facility list (P6) | Fixture tests; manual spot-check (P6) | Medium |
| H9 | Wrong specialist recommended | Mapping error | 2 | 2 | Deterministic, reviewable map; clinician review (P0 → review) | Specialist-match rate (P8) | Low |
| H10 | Child or pregnant user gets adult-calibrated advice | Out-of-population use | 4 | 2 | Population gate: under 18, pregnant or *possibly* pregnant → excluded from model path; red-flag screening still runs (P1 ✅); exclusion message (P7) | Unit tests (P1 ✅) | Low |
| H11 | Silent change of dataset or model changes results | Upstream file change; model update | 2 | 2 | Dataset lock file with SHA-256 (P0 ✅); pinned model digests (P5) | `make data` fails on mismatch (P0 ✅) | Low |
| H12 | Self-harm disclosure answered like a physical complaint | Generic emergency path | 5 | 2 | Checklist item on every screening; dedicated `crisis_support` action → crisis line first, emergency number second; confirmed numbers per locale (P1 ✅) | Rule cases; trip-wire phrasings incl. false-positive checks (P1 ✅) | Low, pending clinician review of wording |
| H13 | Rule file error silently disables a red flag | Typo, wrong gate, unused question, YAML type coercion | 5 | 3 | Strict load-time validation: unknown/unused sources, dead questions, type checks, exhaustive gate-soundness check; rule-file checksum recorded in every assessment (P1 ✅) | Mutation tests on the rule file (P1 ✅); caught a real gating bug and a YAML boolean bug during development | Low |
| H14 | Rules based on misremembered guidance | Sources not checked | 4 | 3 | Source registry with per-source verification status; test pins EMERGENCY rules lacking a checked source (4) so the list can only shrink (P1 ✅) | Clinician review (pending) | Medium until review |
| H15 | Under-triage measured against a wrong reference | Author-defined reference urgency per condition; condition-level labels | 4 | 3 | Explicit, justified `reference_urgency` per condition; second reference (DDXPlus severity) with agreement table; vignettes as external check (P2 ✅, P8) | Sensitivity analysis in every report (P2 ✅) | Medium until clinician review |
| H16 | Reported performance better than real (leakage, tuning on test, synthetic numbers quoted) | Process error | 3 | 3 | Protocol fixed in advance (EVALUATION.md); test split only touched by `make eval`; provenance (commit, config, data-lock hashes) in every report; synthetic reports stamped "NOT results" (P2 ✅) | Integration test checks the banner (P2 ✅) | Low |
| H17 | Red flag missed in the app because a questionnaire answer was not linked to a finding | Gap or error in the DDXPlus → finding map | 5 | 2 | Versioned map with every finding mapped or explicitly unmapped with a reason; values resolved by name against the release at load; merge can only escalate (P3 ✅) | Map unit tests, real-release resolution test (P3 ✅) | Medium until clinician review of the map |
| H18 | Questionnaire performance over-estimated | Simulated patients answer truthfully, consistently, from the same generator the model learned | 3 | 5 | Stated as an upper bound in every interactive report; external vignettes (P8) | Vignette evaluation (P8) | High until P8; inherent to synthetic evaluation |
| H19 | Explanation quotes a source whose licence does not allow the use | Licence misread in metadata; "free to read" mistaken for open licence; licence changed | 2 | 3 | Manifest allow-list (no ND, no unstated licence) enforced at load; licence re-read from each downloaded full text and must agree with the manifest, else the article is dropped; licence and attribution stored in every passage; MedlinePlus: only public-domain summaries, A.D.A.M. excluded (P4 ✅) | Unit tests on licence parsing and the shipped manifest; build report lists dropped articles (P4 ✅) | Low |
| H20 | Explanation built from a page about something else | Condition has no specific source; retrieval returns the nearest page | 3 | 3 | Manifest lists only topics that are about the condition or name it; conditions without one get no explanation; support rule abstains when sources do not match the symptoms (P4 ✅) | Per-condition support table in the retrieval report (P4 ✅) | Medium: measured on 3,000 test patients, the true condition is explained for 80.5% and abstained for 19.5%; 7 conditions are never explained (2 with no source, 5 with mismatched sources). A plausible wrong condition also passes the gate 48% of the time, so the gate must not be used to rank candidates |

## Change log

- 0.1 (Phase 0): initial hazard list; H11 control implemented and tested.
- 0.2 (Phase 1): controls for H1 (partial), H2, H10, H12 implemented; H13 and H14 added.
- 0.3 (Phase 2): H1 model-side controls implemented; H15 and H16 added.
- 0.4 (Phase 3): H3 complaint gate; H17 and H18 added.
- 0.5 (Phase 4): H4 support rule; H19 (corpus licences) and H20 (off-topic sources) added.
- 0.6 (Phase 4 results): H20 residual risk updated with measured support rates.
