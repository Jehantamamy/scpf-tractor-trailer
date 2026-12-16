"""100-trial Monte Carlo benchmark across both Protocol v2 (Dense Clutter, 35-48 obstacles)
and Protocol v1 (Initial Submission Moderate Clutter, 15-30 obstacles), with 2D grid and 4D
articulated kinodynamic feasibility verification and paired statistical tests (Section 4.3, Fig. 11)."""
from collections import Counter
from multiprocessing import Pool
from common import run_all, save_csv, save_json, wilson, mcnemar_exact, PLANNERS, Params
from scpf.scenarios import monte_carlo_scene, monte_carlo_scene_v1, feasible, kinodynamic_feasible

SEEDS = range(100)


def feas_2d_v2(seed):
    sc = monte_carlo_scene(seed)
    p = Params()
    fb = feasible(sc["obstacles"], sc["start"], sc["goal"], p.body_width / 2, res=0.4, extent=(0, 50))
    fs = feasible(sc["obstacles"], sc["start"], sc["goal"], p.W_swept / 2, res=0.4, extent=(0, 50))
    return {"seed": seed, "n_obstacles": sc["n_obstacles"], "feasible_body": fb, "feasible_swept": fs}


def feas_2d_v1(seed):
    sc = monte_carlo_scene_v1(seed)
    p = Params()
    fb = feasible(sc["obstacles"], sc["start"], sc["goal"], p.body_width / 2, res=0.4, extent=(0, 50))
    fs = feasible(sc["obstacles"], sc["start"], sc["goal"], p.W_swept / 2, res=0.4, extent=(0, 50))
    return {"seed": seed, "n_obstacles": sc["n_obstacles"], "feasible_body": fb, "feasible_swept": fs}


def summarize_suite(rows, fz):
    ok = {(r["planner"], r["seed"]): r["outcome"] == "success" for r in rows}
    obs_counts = [f["n_obstacles"] for f in fz.values()]
    summary = {
        "n_trials": len(SEEDS),
        "mean_obstacles": round(sum(obs_counts) / len(obs_counts), 2),
        "min_obstacles": min(obs_counts),
        "max_obstacles": max(obs_counts),
        "n_feasible_body": sum(f["feasible_body"] for f in fz.values()),
        "n_feasible_swept": sum(f["feasible_swept"] for f in fz.values()),
        "n_feasible_kinodynamic": sum(f["feasible_kinodynamic"] for f in fz.values()),
        "infeasible_kinodynamic_seeds": [s for s, f in sorted(fz.items()) if not f["feasible_kinodynamic"]],
        "planners": {},
        "paired": {},
    }
    for pn in PLANNERS:
        sel = [r for r in rows if r["planner"] == pn]
        out = {}
        for den in ("all", "feasible_body", "feasible_swept", "feasible_kinodynamic"):
            s2 = sel if den == "all" else [r for r in sel if r[den]]
            k = sum(r["outcome"] == "success" for r in s2)
            out[den] = {"success": k, "n": len(s2), "rate": k / max(1, len(s2)),
                        "ci95": wilson(k, len(s2))}
        succ = [r for r in sel if r["outcome"] == "success"]
        out["outcomes"] = dict(Counter(r["outcome"] for r in sel))
        out["peak_gamma_max"] = max(r["peak_gamma_deg"] for r in sel)
        out["mean_gamma"] = sum(r["peak_gamma_deg"] for r in sel) / max(1, len(sel))
        out["mean_path_length_success"] = sum(r["path_length"] for r in succ) / max(1, len(succ))
        out["mean_chatter_success"] = sum(r["chatter_deg"] for r in succ) / max(1, len(succ))
        out["min_clearance_success"] = min((r["min_clearance"] for r in succ), default=None)
        summary["planners"][pn] = out
    for other in [pn for pn in PLANNERS if pn != "SCPF"]:
        b = sum(ok[("SCPF", s)] and not ok[(other, s)] for s in SEEDS)
        c = sum(ok[(other, s)] and not ok[("SCPF", s)] for s in SEEDS)
        summary["paired"][f"SCPF_vs_{other}"] = {"scpf_only": b, "other_only": c,
                                                  "mcnemar_p": mcnemar_exact(b, c)}
    return summary


if __name__ == "__main__":
    p = Params()
    print("--- Running Protocol v2 (Dense Clutter: 35-48 obstacles, 100 seeds x 5 planners) ---")
    with Pool(4) as pool:
        fz_v2 = {f["seed"]: f for f in pool.map(feas_2d_v2, SEEDS)}
    cases_v2 = [dict(planner=pn, scene="mc", seed=s) for s in SEEDS for pn in PLANNERS]
    rows_v2 = run_all(cases_v2, processes=4)
    # Any seed solved by a forward-only planner has a constructive witness; verify remaining seeds via 4D Hybrid A*
    solved_v2 = {r["seed"] for r in rows_v2 if r["outcome"] == "success"}
    for s in SEEDS:
        if s in solved_v2:
            fz_v2[s]["feasible_kinodynamic"] = True
        else:
            sc = monte_carlo_scene(s)
            fz_v2[s]["feasible_kinodynamic"] = kinodynamic_feasible(sc["obstacles"], sc["start"], sc["goal"], sc["theta0"], p=p)
    for r in rows_v2:
        r.update({k: fz_v2[r["seed"]][k] for k in ("n_obstacles", "feasible_body", "feasible_swept", "feasible_kinodynamic")})
    save_csv(rows_v2, "monte_carlo.csv")
    summary_v2 = summarize_suite(rows_v2, fz_v2)

    print("--- Running Protocol v1 (Initial Submission Moderate Clutter: 15-30 obstacles, 100 seeds x 5 planners) ---")
    with Pool(4) as pool:
        fz_v1 = {f["seed"]: f for f in pool.map(feas_2d_v1, SEEDS)}
    cases_v1 = [dict(planner=pn, scene="mc_v1", seed=s) for s in SEEDS for pn in PLANNERS]
    rows_v1 = run_all(cases_v1, processes=4)
    solved_v1 = {r["seed"] for r in rows_v1 if r["outcome"] == "success"}
    for s in SEEDS:
        if s in solved_v1:
            fz_v1[s]["feasible_kinodynamic"] = True
        else:
            sc = monte_carlo_scene_v1(s)
            fz_v1[s]["feasible_kinodynamic"] = kinodynamic_feasible(sc["obstacles"], sc["start"], sc["goal"], sc["theta0"], p=p)
    for r in rows_v1:
        r.update({k: fz_v1[r["seed"]][k] for k in ("n_obstacles", "feasible_body", "feasible_swept", "feasible_kinodynamic")})
    save_csv(rows_v1, "monte_carlo_v1.csv")
    summary_v1 = summarize_suite(rows_v1, fz_v1)

    summary_v2["protocol_v1_moderate"] = summary_v1
    save_json(summary_v2, "monte_carlo_summary.json")

    print("\n=== PROTOCOL v2 (Dense Clutter, 35-48 obstacles) ===")
    print(f"Feasibility: 2D-body={summary_v2['n_feasible_body']}/100, 2D-swept={summary_v2['n_feasible_swept']}/100, "
          f"4D-kinodynamic={summary_v2['n_feasible_kinodynamic']}/100 (infeasible seeds: {summary_v2['infeasible_kinodynamic_seeds']})")
    for pn, o in summary_v2["planners"].items():
        a = o["all"]
        fk = o["feasible_kinodynamic"]
        print(f"  {pn:8s}: All={a['success']:2d}/100 (CI=[{a['ci95'][0]*100:.1f}%,{a['ci95'][1]*100:.1f}%]) | "
              f"4D-Feas={fk['success']:2d}/{fk['n']} ({fk['rate']*100:.1f}%) | {o['outcomes']} | max|gamma|={o['peak_gamma_max']:.1f} deg")
    print("Paired McNemar (v2):", summary_v2["paired"])

    print("\n=== PROTOCOL v1 (Moderate Clutter, 15-30 obstacles - Initial Submission Audit) ===")
    print(f"Feasibility: 2D-body={summary_v1['n_feasible_body']}/100, 2D-swept={summary_v1['n_feasible_swept']}/100, "
          f"4D-kinodynamic={summary_v1['n_feasible_kinodynamic']}/100")
    for pn, o in summary_v1["planners"].items():
        a = o["all"]
        print(f"  {pn:8s}: All={a['success']:2d}/100 (CI=[{a['ci95'][0]*100:.1f}%,{a['ci95'][1]*100:.1f}%]) | "
              f"{o['outcomes']} | max|gamma|={o['peak_gamma_max']:.1f} deg")
