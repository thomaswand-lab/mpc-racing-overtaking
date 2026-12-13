"""Render the video clips (1920x1080 MP4) used in the YouTube video."""
import sys, pickle
import numpy as np
from multiprocessing import Pool
from params import Vehicle, MPCConfig
from track import Track
from ltvmpc import LTVMPC
from nmpc import NMPC
from sim import run_solo
from viz import animate_race
from exp_race import EGO, DEF

tr = Track()
RULES = {"A": "Defender A: unaware (drives its racing line)", "B": "Defender B: aware, exploits the rules (blocks / squeezes)",
         "C": "Defender C: rule enforced (no moving once overlapped)"}


def solo_R(log):
    return dict(t=log["t"], ze=log["z"], Xe=log["X"], t_e=log["t_total"], viol_e=log["viol"], zd=None)


def clip(name):
    cfg = MPCConfig()
    if name == "ghost":
        la = run_solo(tr, EGO, cfg, LTVMPC(tr, EGO, cfg, n_obs=0), T_max=36)
        ln = run_solo(tr, EGO, cfg, NMPC(tr, EGO, cfg, n_obs=0), T_max=36)
        n = min(len(la["t"]), len(ln["t"]))
        R = dict(t=la["t"][:n], ze=la["z"][:n], zd=ln["z"][:n], Xe=la["X"][:n], Xd=ln["X"][:n], Xd_pred=[None] * n,
                 dist=np.full(n, 99.0), collide=np.zeros(n, bool), viol_e=la["viol"][:n], t_e=la["t_total"][:n])
        animate_race(f"videos/01_ghost_LTV_vs_NMPC.mp4", tr, EGO, EGO, R, "Solo lap: LTV-MPC (blue) vs NMPC (orange)",
                     f"Same cost, horizon N=25, constraints; plant = dynamic bicycle + Pacejka tires.  "
                     f"Lap: LTV {la['lap_time']:.2f} s, NMPC {ln['lap_time']:.2f} s", window=90, show_pred=False,
                     labels=("LTV-MPC (OSQP)", "NMPC (IPOPT)"))
    elif name.startswith("abl"):
        term = name.split("_")[1]
        c = MPCConfig(N=12)
        kw = dict(terminal=False) if term == "none" else dict(terminal_kw=dict(brake_frac=0.7, line_gain=0.0))
        log = run_solo(tr, EGO, c, LTVMPC(tr, EGO, c, n_obs=0, **kw), T_max=24)
        sub = "no terminal set: plans end too fast to brake for the next corner" if term == "none" else \
            "terminal set X_f = {v <= v_brake(s)}: every plan ends 'able to brake'"
        animate_race(f"videos/02_ablation_N12_{term}.mp4", tr, EGO, EGO, solo_R(log),
                     f"Short horizon N = 12 (1.2 s), {'WITHOUT' if term == 'none' else 'WITH'} terminal set", sub, window=80)
    else:  # race clip: e.g. race_B_naive_28_2
        _, d, e, g, y = name.split("_")
        out = pickle.load(open("results/race_ABC.pkl", "rb"))
        m, R = [(m, R) for m, R in out if m["def_mode"] == d and m["ego_mode"] == e and m["gap0"] == float(g) and m["ey0"] == float(y)][0]
        ego = "naive ego (constant-velocity prediction)" if e == "naive" else "game-theoretic ego (iterated best response)"
        animate_race(f"videos/03_race_{d}_{e}_{g}_{y}.mp4", tr, EGO, DEF, R, f"{RULES[d]}", f"Ego: {ego}", window=55)
    return name


if __name__ == "__main__":
    names = sys.argv[1:] or ["ghost", "abl_none", "abl_strict", "race_B_naive_28_2", "race_B_ibr_28_2",
                             "race_A_naive_20_0", "race_A_ibr_20_0", "race_C_ibr_20_-2", "race_B_ibr_28_-2"]
    with Pool(2) as p:
        print(p.map(clip, names, chunksize=1))
