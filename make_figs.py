"""Report / video figures from results/*.pkl."""
import pickle, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from track import Track, braking_profile
from params import Vehicle, MPCConfig
from viz import draw_track, speed_line

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GOOD, WARN, CRIT, GRAY = "#0aac23", "#fbb315", "#dc3c3d", "#b0b0b0"
TXT2 = "#666666"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
tr, veh = Track(), Vehicle()
load = lambda n: pickle.load(open(f"results/{n}.pkl", "rb"))


def fig_lines(nom):
    logs = {m["ctrl"]: L for m, L in nom if m["case"] == "nominal"}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, name in zip(axs, ["NMPC", "LTV"]):
        draw_track(ax, tr)
        lc = speed_line(ax, tr, logs[name]["z"], vmin=8, vmax=32)
        m = [m for m, _ in nom if m["ctrl"] == name and m["case"] == "nominal"][0]
        ax.set_title(f"{'NMPC (IPOPT)' if name == 'NMPC' else 'LTV-MPC (OSQP)'}: lap {m['lap_time']:.2f} s", fontsize=12)
    cb = fig.colorbar(lc, ax=axs, shrink=0.7, pad=0.01); cb.set_label("speed [m/s]")
    fig.savefig("figs/racing_lines.png"); plt.close(fig)


def fig_speed(nom):
    logs = {m["ctrl"]: L for m, L in nom if m["case"] == "nominal"}
    vb, _, _ = braking_profile(tr, veh)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    s = np.linspace(0, tr.L, 2000)
    ax.fill_between(s, vb(s), 40, color="#eeeeee", lw=0, label=r"outside terminal set $\mathcal{X}_f$: $v > v_{brake}(s)$")
    for name, c, lab in [("NMPC", BLUE, "NMPC"), ("LTV", ORANGE, "LTV-MPC"), ("LTV-SQP2", AQUA, "LTV-MPC, 2 SQP iters")]:
        z = logs[name]["z"]; ax.plot(z[:, 0], z[:, 3], color=c, lw=1.8, label=lab)
    ax.set_xlim(0, tr.L); ax.set_ylim(5, 34); ax.set_xlabel("arc length s [m]"); ax.set_ylabel("speed [m/s]")
    ax.legend(loc="lower right", ncol=2, fontsize=9)
    fig.savefig("figs/speed_profile.png"); plt.close(fig)


def fig_timing(nom, race):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    series = []
    logs = {m["ctrl"]: L for m, L in nom if m["case"] == "nominal"}
    for name, c, lab in [("LTV", ORANGE, "LTV-MPC (1 QP)"), ("LTV-SQP2", AQUA, "LTV-MPC (2 SQP iters)"), ("NMPC", BLUE, "NMPC (IPOPT)")]:
        series.append((np.array(logs[name]["t_total"][1:]) * 1e3, c, lab))
    ibr = np.concatenate([R["t_e"] for m, R in race if m["ego_mode"] == "ibr"]) * 1e3
    naive = np.concatenate([R["t_e"] for m, R in race if m["ego_mode"] == "naive"]) * 1e3
    series.append((naive, "#6a4ce2", "LTV-MPC + 3 homotopy QPs (race)"))
    series.append((ibr, YELLOW, "IBR game-theoretic (race)"))
    for x, c, lab in series:
        xs = np.sort(x); ax.plot(xs, np.arange(1, xs.size + 1) / xs.size, color=c, label=f"{lab}: median {np.median(x):.0f} ms")
    for v, t in [(20, "50 Hz"), (100, "control period")]:
        ax.axvline(v, color="#999999", lw=1, ls="--"); ax.text(v * 1.05, 0.04, t, color=TXT2, fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("controller time per step [ms] (incl. linearisation)"); ax.set_ylabel("fraction of steps")
    ax.legend(fontsize=8.5, loc="upper left")
    fig.savefig("figs/solve_time_cdf.png"); plt.close(fig)


def fig_ablation(abl):
    rows = collections.defaultdict(dict)
    for m, _ in abl:
        rows[m["term"]][m["N"]] = m
    Ns = sorted({m["N"] for m, _ in abl})
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    for term, c, lab in [("none", CRIT, "no terminal set"), ("strict", BLUE, r"strict $\mathcal{X}_f$ (centreline, 0.7 $a_{brake}$)"),
                         ("relaxed", ORANGE, r"relaxed $\mathcal{X}_f$ (racing-line radius)")]:
        lt = [rows[term][N]["lap_time"] if not rows[term][N]["dnf"] else np.nan for N in Ns]
        vi = [2.5 if rows[term][N]["dnf"] else rows[term][N]["max_viol"] for N in Ns]
        axs[0].plot(Ns, lt, "o-", color=c, label=lab, ms=8)
        axs[1].plot(Ns, vi, "o-", color=c, label=lab, ms=8)
        for N in Ns:
            if rows[term][N]["dnf"] or not np.isfinite(rows[term][N]["lap_time"]):
                axs[0].text(N, 34.5, "crash", color=c, ha="center", fontsize=9)
    axs[0].set_xlabel("horizon N (dt = 0.1 s)"); axs[0].set_ylabel("lap time [s]")
    axs[1].set_xlabel("horizon N (dt = 0.1 s)"); axs[1].set_ylabel("max. track violation [m] (2.5 = crash)")
    axs[1].legend(fontsize=9)
    fig.savefig("figs/terminal_ablation.png"); plt.close(fig)


def outcome(m):
    if m.get("dnf"):
        return "crash (a car left the track)"
    if m["collision_time"] > 0:
        return "contact"
    if np.isfinite(m["t_overtake"]):
        return "clean overtake"
    return "no overtake (safe)"


def fig_outcomes(race):
    cats = ["clean overtake", "no overtake (safe)", "contact", "crash (a car left the track)"]
    cols = [GOOD, GRAY, WARN, CRIT]
    cells = [(d, e) for d in "ABC" for e in ("naive", "ibr")]
    cnt = {c: collections.Counter(outcome(m) for m, _ in race if (m["def_mode"], m["ego_mode"]) == c) for c in cells}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    names = {"A": "A: unaware", "B": "B: aware, blocks", "C": "C: rule enforced"}
    y = np.arange(len(cells))[::-1]
    for yi, c in zip(y, cells):
        left = 0; n = sum(cnt[c].values())
        for k, col in zip(cats, cols):
            w = cnt[c][k]
            if w:
                ax.barh(yi, w - 0.06, left=left + 0.03, color=col, height=0.72)
                ax.text(left + w / 2, yi, str(w), ha="center", va="center", fontsize=10, color="#191919")
            left += w
    ax.set_yticks(y, [f"{names[d]} | ego {('naive' if e == 'naive' else 'IBR')}" for d, e in cells])
    ax.set_xlabel("runs (9 initial conditions per cell)"); ax.grid(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col, label=k) for k, col in zip(cats, cols)], ncol=4, loc="upper center",
              bbox_to_anchor=(0.45, 1.16), fontsize=9)
    fig.savefig("figs/overtake_outcomes.png"); plt.close(fig)
    return cnt


if __name__ == "__main__":
    nom, abl, race = load("solo_nominal"), load("solo_ablation"), load("race_ABC")
    fig_lines(nom); fig_speed(nom); fig_timing(nom, race); fig_ablation(abl); print(fig_outcomes(race))
