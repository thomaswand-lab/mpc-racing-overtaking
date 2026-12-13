"""LaTeX tables + summary numbers from results/*.pkl."""
import pickle, collections, json
import numpy as np
from make_figs import outcome
load = lambda n: pickle.load(open(f"results/{n}.pkl", "rb"))
nom, abl, brk, race = load("solo_nominal"), load("solo_ablation"), load("solo_braking"), load("race_ABC")
S = {}
names = {"NMPC": "NMPC (IPOPT)", "LTV": "LTV-MPC (1 QP)", "LTV-SQP2": "LTV-MPC (2 SQP it.)"}
rows = []
for c in ("NMPC", "LTV", "LTV-SQP2"):
    m = [m for m, _ in nom if m["ctrl"] == c and m["case"] == "nominal"][0]
    wet = [m for m, _ in nom if m["ctrl"] == c and m["case"] == "wet"]
    noi = [m for m, _ in nom if m["ctrl"] == c and m["case"] == "noise"]
    f = lambda v: "--" if v is None else v
    wl = f"{wet[0]['lap_time']:.2f} / {wet[0]['max_viol']:.2f}" if wet else "--"
    if noi:
        lt = [x["lap_time"] for x in noi if not x["dnf"]]
        nl = f"{np.mean(lt):.2f} / {np.max([x['max_viol'] for x in noi]):.2f} ({sum(x['dnf'] for x in noi)} crash)"
    else:
        nl = "--"
    rows.append(f"{names[c]} & {m['lap_time']:.2f} & {m['max_viol']:.2f} & {m['t_mean']:.1f} & {m['t_p95']:.1f} & {m['t_max']:.1f} & {100*m['freq_ok']:.0f}\\% & {wl} & {nl} \\\\")
    S[c] = m
open("report/tab_solo.tex", "w").write("\n".join(rows))
cnt = {}
lines = []
for d in "ABC":
    for e in ("naive", "ibr"):
        ms = [m for m, _ in race if m["def_mode"] == d and m["ego_mode"] == e]
        c = collections.Counter(outcome(m) for m in ms)
        tp = [m["t_overtake"] for m in ms if outcome(m) == "clean overtake"]
        t = np.concatenate([R["t_e"] for m, R in race if m["def_mode"] == d and m["ego_mode"] == e]) * 1e3
        lines.append(f"{d} & {'IBR' if e == 'ibr' else 'naive'} & {c['clean overtake']} & {c['no overtake (safe)']} & {c['contact']} & {c['crash (a car left the track)']} & "
                     f"{(np.mean(tp) if tp else float('nan')):.1f} & {np.median(t):.0f} / {np.percentile(t, 95):.0f} \\\\")
        cnt[f"{d}-{e}"] = dict(c) | {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95))}
open("report/tab_race.tex", "w").write("\n".join(lines))
S["race"] = cnt
S["ablation"] = [{k: m[k] for k in ("N", "term", "lap_time", "max_viol", "dnf", "t_mean")} for m, _ in abl]
S["braking"] = [{k: m[k] for k in ("ctrl", "gap0", "min_dist", "collision_time", "max_viol")} for m, _ in brk]
json.dump(S, open("results/summary.json", "w"), indent=1, default=float)
print(json.dumps(S, indent=1, default=float))
