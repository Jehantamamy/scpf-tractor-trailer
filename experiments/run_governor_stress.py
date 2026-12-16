"""Articulation governor: discrete-time overshoot bound (Theorem 7, Eq. 19) versus adversarial
closed-loop simulation across both articulation signs, initial steering states, and nominal
commands, plus robustness under reduced actuator authority, command delay, and sensor noise."""
import math
import numpy as np
from collections import Counter
from common import run_all, save_csv, save_json, Params
from scpf.scenarios import escape_starts


def gamma_rate(g, d, p):
    return p.v / p.L1 * math.tan(d) - p.v / p.L2 * math.sin(g)


def analytic_bound(p, delay=0):
    """Exact discrete-time upper bound on max|gamma| - gamma_safe for |delta_nom| <= delta_max,
    zero-order hold, and the 4-stage actuator pipeline of Eq. (17) (`rate_ref_applied=True` or `False`).
    When `rate_ref_applied=True` (Eq. 17), |delta_k - delta_{k-1}| <= alpha_steer * delta_rate_max * dt
    = 0.05 rad (2.865 deg/step), requiring ceil(0.2618 / 0.05) = 6 steps (0.60 s) to reduce steering
    from 45.0 deg to delta_crit(60 deg) = 30.0 deg.
    Returns (bound_rad, realized_filtered_sequence, n_transition_steps).
    """
    step = p.delta_rate_max * p.dt
    d_crit = math.atan(p.L1 / p.L2 * math.sin(p.gamma_safe))
    seq = [p.delta_max] * (1 + delay)
    d_rate, d_filt = p.delta_max, p.delta_max
    while True:
        ref = d_filt if p.rate_ref_applied else d_rate
        d_rate = ref - step
        d_filt = p.alpha_steer * d_rate + (1.0 - p.alpha_steer) * d_filt
        if d_filt <= d_crit:
            break
        seq.append(d_filt)
    # Proportional ramp-up margin delta_gamma_ramp = (delta_rate_max * dt) / k_jk + discrete ZOH sum
    ramp_rad = step / p.k_jk
    zoh_sum_rad = p.dt * sum(gamma_rate(p.gamma_safe, d, p) for d in seq)
    bound = ramp_rad + zoh_sum_rad
    return bound, seq, len(seq)


def adversarial_peak(p, delay=0, n_phase=200, substeps=40):
    """Worst-case closed-loop excursion across:
    - both articulation signs sgn(gamma) in {+1, -1},
    - initial steering states delta_0 in [-delta_max, +delta_max],
    - adversarial nominal command pinned at sgn(gamma)*delta_max,
    - inter-sample entry phases into |gamma| >= gamma_safe.
    """
    step = p.delta_rate_max * p.dt
    worst = 0.0
    g_dot_max = gamma_rate(p.gamma_safe, p.delta_max, p) * p.dt
    for sign in (+1.0, -1.0):
        for d0_frac in (0.5, 0.75, 1.0):
            d0 = sign * d0_frac * p.delta_max
            for g0_abs in np.linspace(p.gamma_safe - g_dot_max, p.gamma_safe, n_phase):
                g = sign * g0_abs
                dr, df = d0, d0
                peak_abs = abs(g)
                buf = [d0] * delay
                for _ in range(80):
                    e = abs(g) - p.gamma_safe
                    tau = -p.k_jk * math.copysign(1.0, g) * e if e > 0 else 0.0
                    d_nom = sign * p.delta_max
                    raw = float(np.clip(d_nom + tau, -p.delta_max, p.delta_max))
                    if delay:
                        buf.append(raw)
                        raw = buf.pop(0)
                    ref = df if p.rate_ref_applied else dr
                    dr = ref + float(np.clip(raw - ref, -step, step))
                    df = p.alpha_steer * dr + (1.0 - p.alpha_steer) * df
                    d = float(np.clip(df, -p.delta_max, p.delta_max))
                    for _ in range(substeps):
                        g += gamma_rate(g, d, p) * p.dt / substeps
                        peak_abs = max(peak_abs, abs(g))
                worst = max(worst, peak_abs - p.gamma_safe)
    return worst


VARIANTS = [
    ("nominal (Eq. 17, 6-step)", {"rate_ref_applied": True}, 0),
    ("internal rate state (4-step)", {"rate_ref_applied": False}, 0),
    ("slew 0.75 rad/s", {"delta_rate_max": 0.75}, 0),
    ("alpha 0.6", {"alpha_steer": 0.6}, 0),
    ("delay 1 step", {}, 1),
    ("k_jk 8", {"k_jk": 8.0}, 0),
    ("k_jk 15", {"k_jk": 15.0}, 0),
]

ROBUST = [
    ("nominal", {}, {}),
    ("slew 0.75 rad/s", {"delta_rate_max": 0.75}, {}),
    ("delay 1 step", {}, {"steer_delay": 1}),
    ("noise 0.05 m", {}, {"noise_std": 0.05}),
    ("noise 0.10 m", {}, {"noise_std": 0.10}),
]

if __name__ == "__main__":
    bound_rows = []
    for name, ov, delay in VARIANTS:
        p = Params(**ov)
        b, seq, n_steps = analytic_bound(p, delay)
        sim = adversarial_peak(p, delay)
        bound_rows.append({
            "variant": name,
            "transition_steps": n_steps,
            "transition_time_s": round(n_steps * p.dt, 2),
            "bound_deg": round(math.degrees(b), 2),
            "simulated_deg": round(math.degrees(sim), 2),
            "peak_bound_deg": round(p.gamma_safe_deg + math.degrees(b), 2),
            "peak_simulated_deg": round(p.gamma_safe_deg + math.degrees(sim), 2),
            "within_limit": (p.gamma_safe_deg + math.degrees(sim)) < p.gamma_max_deg,
            "analytic_within_limit": (p.gamma_safe_deg + math.degrees(b)) < p.gamma_max_deg,
            "filtered_sequence_deg": [round(math.degrees(s), 2) for s in seq],
        })
        print(f"{name:28s} steps={n_steps} ({n_steps*p.dt:.2f}s) | bound={math.degrees(b):5.2f} deg "
              f"| sim={math.degrees(sim):5.2f} deg | seq={[round(math.degrees(s), 2) for s in seq]}")
    save_json(bound_rows, "governor_bound.json")

    cases = []
    for name, ov, kw in ROBUST:
        for (x, y, th) in escape_starts():
            cases.append(dict(planner="SCPF", scene="cshape_escape", start=(x, y), theta0=th,
                              overrides=ov, variant=name, suite="escape_set", **kw))
        for sd in range(100):
            cases.append(dict(planner="SCPF", scene="mc", seed=sd, overrides=ov, variant=name,
                              suite="monte_carlo", **kw))
    rows = run_all(cases)
    for r in rows:
        r.pop("theta0", None)
    save_csv(rows, "robustness.csv")
    summ = {}
    for name, _, _ in ROBUST:
        summ[name] = {}
        for suite in sorted({r["suite"] for r in rows}):
            sel = [r for r in rows if r["variant"] == name and r["suite"] == suite]
            summ[name][suite] = {"n": len(sel), "outcomes": dict(Counter(r["outcome"] for r in sel)),
                                 "peak_gamma_max": max(r["peak_gamma_deg"] for r in sel),
                                 "rate_violations": sum(r["rate_violations"] for r in sel)}
        print(name, {s: (v["outcomes"].get("success", 0), v["n"], round(v["peak_gamma_max"], 1))
                     for s, v in summ[name].items()})
    save_json(summ, "robustness_summary.json")
