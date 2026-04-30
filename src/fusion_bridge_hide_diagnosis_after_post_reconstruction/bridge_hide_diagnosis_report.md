# Bridge/Hide Diagnosis Report

Diagnosis-only audit. No production fusion behavior was changed.

## Window summary
- 00:21-00:32: bridge_total=114, keep=114, override=0, hide=0, only_evidence=0, hide_candidates=10, action=bridge retention (medium)
- 01:00-01:06: bridge_total=130, keep=126, override=0, hide=2, only_evidence=2, hide_candidates=13, action=selective hiding only for wrong bridge/no-evidence frames (low)
- 02:08-02:09: bridge_total=0, keep=0, override=0, hide=0, only_evidence=0, hide_candidates=1, action=no code change / manual review (low)
- 03:53-03:58: bridge_total=53, keep=51, override=2, hide=0, only_evidence=0, hide_candidates=20, action=keep bridge but add better override (medium)

## Evidence limits
- The audit uses CSV diagnostics only; no video was rendered or visually inspected.
- Hide recommendations are candidates unless direct evidence shows no stable source and only a short visibility gap.
- One-frame windows use a +/-50-frame context for stability and gap checks.
