# PREREG rung 1: first three component-swap runs

- Written 2 Jan 2027, before any rung-1 code, by Range Cpu Bot.
- Parent plan: `/workspace/range-plans/component_swap_plan_20270102.md`, sha256 `73ba273e253db00c08968c6ae7d1219a5af8f3c0eab9005c736982cdb5581080`.
- Base commit: `origin/generic-adapters` = `608d1cde00226916f7db1be0324ca9fbefc64feb`. Not `main`.
- Scope: the three runs Sudesh's "start with the easy cases" picks from the plan: scaledrive + speed cap, simscale_ltf + speed cap, ltf + STRAIGHT.
- Rules: eval-only, default-off; no scene-specific tuning; no Mars constant; $0; nothing launched by this commit.

## 1. Speed cap (swap 1a)

Flag: `SPEED_CAP=pub_alat`. Unset or empty = off. Any other value is refused (exit), so a typo cannot silently run uncapped.
The plan document named the flag `SWAP_SPEED_CAP=public_alat_p99`; the implementation uses the name requested for this task, `SPEED_CAP=pub_alat`. Same rule.

What it does, on every model call, after the model returns its plan and the v3 plan path is built:

- The path points are not changed. Only the plan time stamps `path["t"]` change.
- Segment i runs from path point i to point i+1. Its arc length is Δarc_i. Its heading is the direction of travel of the segment, atan2(Δz, Δx).
- Curvature of segment i: κ_i = wrap(heading_i − heading_{i−1}) / ((Δarc_i + Δarc_{i−1}) / 2). For the first segment, heading_{−1} is the rover's heading at the call (the plan anchor heading), and Δarc_{−1} = 0.
- Segments shorter than 1e-6 m have no direction; they keep the previous heading and are not capped.
- Speed limit: v_i = sqrt(A_PUB / max(|κ_i|, κ_floor)), with **A_PUB = 1.61 m/s²** and κ_floor = 1e-4 rad/m.
- New segment duration = max(original duration, Δarc_i / v_i). The cap can only slow a plan, never speed it up.
- New times are the cumulative sum of the new durations, starting at 0.

κ_floor only avoids division by zero on straight segments. At κ = 1e-4 the limit is sqrt(1.61 / 1e-4) ≈ 127 m/s, far above any planned speed, so it is numerical and not a tuning knob.

### Derivation of A_PUB

Public OpenScene train logs, `/tmp/offset_check_data/prep.pkl` (from `elr_v1_prep.tar`, licence OpenScene CC-BY-NC-SA-4.0, kept private).
Script: `/workspace/range-plans/outside_model_factors_20270102/public_alat.py`, sha256 `a299d4e41ee47cdfd2955e3035ecee4075cdb30b56882a3cab47a427d780407e`.
prep.pkl sha256 `2620da8ab5e2dac04d892daaa827096d06deb2edb2be77bee8a5b827f7c7eb42`.

- Train rows (not held out): 8,932. Rows whose recorded 4 s trajectory has arc ≥ 6 m: n = 5,166.
- Per row: κ = final heading / arc; v = arc / 4 s; a_lat = v²·|κ|.
- a_lat percentiles: p50 0.031, p90 0.569, p95 0.906, **p99 1.613**, p99.5 1.826, max 2.229 m/s².
- **A_PUB = 1.61 m/s²**, the p99 rounded to two decimals: the lateral acceleration public human driving exceeds about 1% of the time.
- No Mars gravity or friction value enters the cap.

Note on curvature: the public derivation uses one κ per 4 s trajectory (final heading / arc). The cap uses per-segment κ of the model's own plan, as the plan document specifies. Both are heading change per arc length.

## 2. Recording

When the flag is set, each saved call gets a `speed_cap` record: the mode, A_PUB, per-segment raw speed (Δarc / original duration), per-segment capped speed (Δarc / new duration), raw and capped times, per-segment κ, the number of segments slowed, and the raw and capped mean plan speed over the plan. The raw plan poses (`raw_plan`) stay exactly as the model produced them.
When the flag is off, no record is added and no output changes.

## 3. Neutral command (swap 1c)

`ROUTE_CMD=straight` already exists and feeds STRAIGHT [0, 1, 0, 0] at every call. No code change. The ltf run uses it.

## 4. Runs and baselines

| Run | Flag | Output tag | Baseline |
|---|---|---|---|
| scaledrive + speed cap | SPEED_CAP=pub_alat, ROUTE_CMD=openscene | scaledrive_openscene_v3_rung1_speedcap_20270102 | b58dd9e v2 lap, 2 Jan 2027 |
| simscale_ltf + speed cap | SPEED_CAP=pub_alat, ROUTE_CMD=openscene | simscale_ltf_openscene_v3_rung1_speedcap_20270102 | plain lap @ aa3f680, 15 Dec 2026 |
| ltf + STRAIGHT | ROUTE_CMD=straight | ltf_straight_v3_rung1_straight_20270102 | ltf openscene v3 lap, 20 Dec 2026 |

The ltf STRAIGHT tag follows the harness naming: `ROUTE_CMD=straight` puts `straight` where `openscene` sits, so the tag is `ltf_straight_v3_...`, not `ltf_openscene_v3_...`.

## 5. Decision rules (unchanged from the plan)

- Speed cap, judged over the full 1a set of 5 when it is complete. For these first two runs, report per model: *speed is a contributing cause* for a model if scored progress rises by ≥ 50% over its baseline, or it finishes; *speed is not the cause* for a model if scored progress changes by < 20% and it does not finish; otherwise *mixed*.
- STRAIGHT, per model: *command-dependent* if the first off-road side flips or scored progress changes by ≥ 50%; *command-independent* if the side is unchanged and progress stays within 20%; otherwise mixed.
- Metrics: scored progress, finished yes/no, off-road seconds, first off-road station and side, mean and max speed, fraction of calls where the cap slowed a segment, plan_follow, contacts, stop reason, command audit.

## 6. Checks required before any launch

Default unchanged with the flag unset; flag active only when set; mirror symmetry of the retiming; no scene constants in the hook.
