"""Single-agent benchmarks: NMPC vs LTV-MPC (nominal + robustness), terminal-set ablation, opponent braking."""
import sys, pickle, time
import numpy as np
from multiprocessing import Pool
from params import Vehicle, MPCConfig
from track import Track
from ltvmpc import LTVMPC
from nmpc import NMPC
from sim import run_solo, solo_metrics, run_race, race_metrics

VEH = Vehicle()
WET = (330.0, 430.0, 0.75)  # low-friction patch through the chicane: s-range and mu


def make(name, tr, cfg, **kw):
    if name == "NMPC":
        return NMPC(tr, VEH, cfg, n_obs=0, **kw)
    if name == "LTV-SQP2":
        return LTVMPC(tr, VEH, cfg, n_obs=0, n_iter=2, **kw)
    return LTVMPC(tr, VEH, cfg, n_obs=0, **kw)


def solo(args):
    name, case, seed, N, term = args
    tr, cfg = Track(), MPCConfig(N=N)
    kw = {}
    if term == "none":
        kw["terminal"] = False
    elif term == "strict":
        kw["terminal_kw"] = dict(brake_frac=0.7, line_gain=0.0)
    c = make(name, tr, cfg, **kw)
    mu_fn, noise = None, None
    if case == "wet":
        mu_fn = lambda s: WET[2] if WET[0] <= (s % tr.L) <= WET[1] else VEH.mu
    if case == "noise":
        noise = 0.05
    log = run_solo(tr, VEH, cfg, c, T_max=70.0, laps=1, mu_fn=mu_fn, noise_std=noise, seed=seed)
    m = solo_metrics(log, tr, VEH)
    m.update(ctrl=name, case=case, seed=seed, N=N, term=term)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    return m, {k: log[k] for k in ("t", "z", "u", "t_total", "viol")} | {"X": log["X"][::5]}


def braking(args):
    name, gap0 = args
    tr, cfg = Track(), MPCConfig()
    dv = Vehicle(v_max=26.0, a_max=2.5)
    E = NMPC(tr, VEH, cfg, n_obs=1) if name == "NMPC" else LTVMPC(tr, VEH, cfg, n_obs=1, homotopy=False)
    D = LTVMPC(tr, dv, cfg, n_obs=1)
    # ego follows a defender that slams the brakes on the main straight at t = 3 s for 1.5 s
    R = run_race(tr, cfg, VEH, dv, E, D, None, ego_mode="naive", def_mode="A", gap0=gap0, ey0=(0.0, 0.0),
                 v0=(24.0, 24.0), T_max=8.0, def_brake=(3.0, 4.5))
    m = race_metrics(R, VEH)
    m.update(ctrl=name, gap0=gap0)
    print(m, flush=True)
    return m, R


if __name__ == "__main__":
    what = sys.argv[1]
    with Pool(2) as p:
        if what == "nominal":
            jobs = [(n, "nominal", 0, 25, "relaxed") for n in ("NMPC", "LTV", "LTV-SQP2")]
            jobs += [(n, "wet", 0, 25, "relaxed") for n in ("NMPC", "LTV")]
            jobs += [(n, "noise", s, 25, "relaxed") for n in ("NMPC", "LTV") for s in range(5)]
            out = p.map(solo, jobs, chunksize=1)
        elif what == "ablation":
            jobs = [("LTV", "nominal", 0, N, t) for N in (8, 12, 18, 25) for t in ("none", "strict", "relaxed")]
            out = p.map(solo, jobs, chunksize=1)
        elif what == "braking":
            out = p.map(braking, [(n, g) for n in ("NMPC", "LTV") for g in (10.0, 15.0)], chunksize=1)
    with open(f"results/solo_{what}.pkl", "wb") as f:
        pickle.dump(out, f)
