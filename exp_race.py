"""Overtaking experiments: rules of engagement (A/B/C) x ego reasoning (naive / IBR) over several initial conditions."""
import sys, pickle, itertools, time
import numpy as np
from multiprocessing import Pool
from params import Vehicle, MPCConfig
from track import Track
from ltvmpc import LTVMPC
from sim import run_race, race_metrics

EGO = Vehicle()
DEF = Vehicle(v_max=26.0, a_max=2.5)   # power-limited defender: ego is faster on straights only
GAPS = (12.0, 20.0, 28.0)
EY0 = (-2.0, 0.0, 2.0)
T_MAX = 25.0


def one(args):
    def_mode, ego_mode, gap0, ey_e = args
    tr, cfg = Track(), MPCConfig()
    E = LTVMPC(tr, EGO, cfg, n_obs=1, homotopy=True)
    D = LTVMPC(tr, DEF, cfg, n_obs=1)
    M = LTVMPC(tr, DEF, cfg, n_obs=1)  # ego's internal copy of the defender (used by IBR only)
    t0 = time.time()
    R = run_race(tr, cfg, EGO, DEF, E, D, M, ego_mode=ego_mode, def_mode=def_mode, gap0=gap0,
                 ey0=(ey_e, 0.0), T_max=T_MAX, K_ibr=2)
    m = race_metrics(R, EGO)
    m.update(def_mode=def_mode, ego_mode=ego_mode, gap0=gap0, ey0=ey_e, wall=time.time() - t0)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    return m, R


if __name__ == "__main__":
    modes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["A", "B", "C"]
    jobs = list(itertools.product(modes, ["naive", "ibr"], GAPS, EY0))
    with Pool(2) as p:
        out = p.map(one, jobs, chunksize=1)
    with open(f"results/race_{''.join(modes)}.pkl", "wb") as f:
        pickle.dump(out, f)
