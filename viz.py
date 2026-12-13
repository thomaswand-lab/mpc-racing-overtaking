"""Figures and MP4 animations (1920x1080, YouTube-ready)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Ellipse
from matplotlib.collections import LineCollection
from matplotlib.animation import FFMpegWriter

C_EGO, C_DEF, C_EGO2 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})


def draw_track(ax, tr, lw=1.2, fill=True):
    xl, yl, _ = tr.to_xy(tr.s, np.full_like(tr.s, tr.hw))
    xr, yr, _ = tr.to_xy(tr.s, np.full_like(tr.s, -tr.hw))
    if fill:
        ax.fill(np.r_[xl, xr[::-1]], np.r_[yl, yr[::-1]], color="#eceff1", zorder=0)
        xi, yi, _ = tr.to_xy(tr.s, np.zeros_like(tr.s))
    ax.plot(np.r_[xl, xl[0]], np.r_[yl, yl[0]], "k", lw=lw, zorder=1)
    ax.plot(np.r_[xr, xr[0]], np.r_[yr, yr[0]], "k", lw=lw, zorder=1)
    xc, yc, _ = tr.to_xy(tr.s, np.zeros_like(tr.s))
    ax.plot(np.r_[xc, xc[0]], np.r_[yc, yc[0]], color="#b0bec5", lw=0.8, ls="--", zorder=1)
    ax.set_aspect("equal"); ax.axis("off")


def car_poly(tr, veh, z):
    x, y, p = tr.to_xy(z[0], z[1])
    h = p + z[2]
    c, s = np.cos(h), np.sin(h)
    hl, hw = veh.length / 2, veh.width / 2
    return np.array([(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)]])


def speed_line(ax, tr, Z, vmin=8, vmax=32, lw=3, cmap="viridis"):
    x, y, _ = tr.to_xy(Z[:, 0], Z[:, 1])
    pts = np.stack([x, y], 1)
    segs = np.stack([pts[:-1], pts[1:]], 1)
    lc = LineCollection(segs, cmap=cmap, norm=plt.Normalize(vmin, vmax), lw=lw, zorder=3)
    lc.set_array(Z[:-1, 3]); ax.add_collection(lc)
    return lc


def animate_race(path, tr, ego_veh, def_veh, R, title, subtitle="", fps=30, window=70.0, speedup=1.0,
                 t_end=None, show_pred=True, labels=("ego", "defender")):
    """Chase-cam animation of a two-car run (R from sim.run_race) or a solo run (R with 'ze' only)."""
    ze = np.asarray(R["ze"]); zd = np.asarray(R["zd"]) if R.get("zd") is not None else None
    t = np.asarray(R["t"])
    t_end = t[-1] if t_end is None else min(t_end, t[-1])
    frames = np.arange(0, t_end, speedup / fps)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes([0.0, 0.0, 0.72, 0.9]); draw_track(ax, tr)
    axm = fig.add_axes([0.73, 0.50, 0.26, 0.40]); draw_track(axm, tr, lw=0.6)
    axt = fig.add_axes([0.75, 0.06, 0.23, 0.38]); axt.axis("off")
    fig.text(0.02, 0.95, title, fontsize=26, weight="bold")
    fig.text(0.02, 0.915, subtitle, fontsize=16, color="#455a64")
    pe = MPoly(np.zeros((4, 2)), closed=True, fc=C_EGO, ec="k", zorder=6); ax.add_patch(pe)
    me, = axm.plot([], [], "o", color=C_EGO, ms=8, zorder=5)
    tr_e, = ax.plot([], [], color=C_EGO, lw=1.5, alpha=0.5, zorder=2)
    plan_e, = ax.plot([], [], "o-", color=C_EGO, ms=3, lw=1.2, alpha=0.9, zorder=5)
    if zd is not None:
        pdp = MPoly(np.zeros((4, 2)), closed=True, fc=C_DEF, ec="k", zorder=6); ax.add_patch(pdp)
        md, = axm.plot([], [], "o", color=C_DEF, ms=8, zorder=5)
        tr_d, = ax.plot([], [], color=C_DEF, lw=1.5, alpha=0.5, zorder=2)
        plan_d, = ax.plot([], [], "o-", color=C_DEF, ms=3, lw=1.2, alpha=0.9, zorder=5)
        pred_d, = ax.plot([], [], "x", color="#6a4ce2", ms=7, mew=2, zorder=5)
    txt = axt.text(0, 1, "", va="top", family="monospace", fontsize=15)
    if zd is not None:
        ax.plot([], [], "o-", color=C_EGO, label=f"{labels[0]}: car + MPC plan")
        ax.plot([], [], "o-", color=C_DEF, label=f"{labels[1]}: car + MPC plan")
        if show_pred:
            ax.plot([], [], "x", color="#6a4ce2", mew=2, label=f"{labels[0]}'s prediction of {labels[1]}")
        ax.legend(loc="lower left", fontsize=14, frameon=False)

    def interp(Z, tt):
        i = min(int(tt / 0.1), len(Z) - 2); a = tt / 0.1 - i
        return (1 - a) * Z[i] + a * Z[i + 1], i

    W = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"])
    with W.saving(fig, path, dpi=100):
        for tt in frames:
            z1, i = interp(ze, tt)
            pe.set_xy(car_poly(tr, ego_veh, z1))
            x1, y1, _ = tr.to_xy(z1[0], z1[1]); me.set_data([x1], [y1])
            j0 = max(0, i - 60)
            xh, yh, _ = tr.to_xy(ze[j0:i + 1, 0], ze[j0:i + 1, 1]); tr_e.set_data(xh, yh)
            X = R["Xe"][i]; xp, yp, _ = tr.to_xy(X[:, 0], X[:, 1]); plan_e.set_data(xp, yp)
            info = f"t      {tt:6.1f} s\nego v  {z1[3] * 3.6:6.0f} km/h\n"
            if zd is not None:
                z2, _ = interp(zd, tt)
                pdp.set_xy(car_poly(tr, def_veh, z2))
                x2, y2, _ = tr.to_xy(z2[0], z2[1]); md.set_data([x2], [y2])
                xh, yh, _ = tr.to_xy(zd[j0:i + 1, 0], zd[j0:i + 1, 1]); tr_d.set_data(xh, yh)
                Xd = R["Xd"][i]; xp, yp, _ = tr.to_xy(Xd[:, 0], Xd[:, 1]); plan_d.set_data(xp, yp)
                if show_pred and R["Xd_pred"][i] is not None:
                    P = R["Xd_pred"][i]; xp, yp, _ = tr.to_xy(P[::3, 0], P[::3, 1]); pred_d.set_data(xp, yp)
                gap = z1[0] - z2[0]
                info += f"def v  {z2[3] * 3.6:6.0f} km/h\nego ahead {gap:+5.1f} m\nclear  {R['dist'][i]:6.2f} m\n"
                if R["collide"][i]:
                    info += "CONTACT\n"
            if "viol_e" in R and R["viol_e"][i] > 0.05:
                info += f"OFF TRACK {R['viol_e'][i]:.2f} m\n"
            if "t_e" in R:
                info += f"solve  {R['t_e'][i] * 1e3:6.1f} ms\n"
            txt.set_text(info)
            ax.set_xlim(x1 - window * 0.8, x1 + window * 0.8); ax.set_ylim(y1 - window * 0.55, y1 + window * 0.55)
            W.grab_frame()
    plt.close(fig)
