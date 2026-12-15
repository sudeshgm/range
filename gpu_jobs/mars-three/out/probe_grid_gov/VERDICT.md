# Verdict: does the 1.5 deg/m cap keep hydra's restoring response? (CPU slice, 20 points, v 4 m/s)

Raw plans of this run reproduce the non-governed full grid exactly (every h1 / kappa cell identical), so GOV vs full differences are the cap alone.

- Left-restoring (h1(lat -4) - h1(0) > 0): KEPT in all 4 cells (STRAIGHT/RIGHT x s100/s200). The cap is inactive at all four lat -4 cells (raw max cumulative kappa 1.31 / 1.31 / 0.16 / 0.18 deg/m < 1.5), so the plan there is bit-identical to the ungoverned one. Size at s100: STRAIGHT 2.42 -> 2.07; RIGHT 8.31 -> 1.96 (the RIGHT drop is the lat-0 baseline being clipped from -12.11 to -5.77, not the lat -4 plan changing). s200: 3.34 / 4.68 unchanged.
- Right-restoring (h1(lat +4) - h1(0) < 0): only existed at s100 in the raw plan; kept weakly for STRAIGHT (-2.72 -> -0.47), lost for RIGHT (-2.57 -> +0.37). At s200 it was already absent (+2.23, +0.55).
- Heading -10 correction (h1e(-10) - h1e(0), + = turns back left): STRAIGHT kept (s100 3.38 -> 3.03; s200 1.08 -> 1.08). RIGHT: s100 4.33 -> 0.18 (removed; every RIGHT cell at s100 with lat 0/+4/head +-10 sits at the cap, kappa -1.50, so the plan no longer varies with state); s200 was already the wrong way (-5.97 -> -1.84). It was weak to begin with (at best 3-4 of the 10 deg needed).
- Side effect: heading +10 (turned left) corrections to the right are cut too (STRAIGHT s100 -1.56 -> +0.30, s200 -5.42 -> -2.58), because the cap is symmetric.
- The cap does not remove the right bias: STRAIGHT lat 0 s100 still plans h1 -5.88 deg vs the road tangent.

Overall: the cap does not remove the left-restoring response at lat -4 (the plan there is under the cap); it flattens the over-turning plans (RIGHT command, lat >= 0, head +-10), which also erases the state-dependence of the RIGHT plan at s100, and it clips the right-restoring and left-heading corrections. Slice is only 2 stations; no causal claim beyond these cells.
