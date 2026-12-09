# Changelog: red-flag rules, findings and trip-wire

Format: one entry per version. Every change states *why*. Version numbers follow semantic
versioning: a major bump for any change that can lower urgency for some input; a minor bump
for new rules or questions; a patch bump for wording only.

## 1.0.0 (2026-11-03): initial draft

- 24 rules (17 EMERGENCY, 7 URGENT) over 31 findings (20 checklist items, 11 follow-ups).
- Sources: 20 entries; 9 confirmed or checked through secondary sources by web search on
  2026-11-03, and 11 still unverified (nhs.uk and NICE pages were not reachable from the
  build environment).
- Found by the gate-soundness check while drafting: RF-RESP-001 originally fired on "cannot
  finish a sentence" alone, but that question is only asked to breathless people, so the rule
  could never fire that way. It was rewritten as `all: [breathlessness,
  cannot_speak_full_sentences]`.
- Sepsis rule cites NICE NG253 (November 2025), which partially replaces NG51.
- Status: draft, awaiting clinician review.
