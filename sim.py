"""Closed-loop simulation: solo laps and two-car overtaking with rules of engagement."""
import time
import numpy as np
from shapely.geometry import Polygon
from models import DynamicPlant, NX

# ------------------------------------------------------------------ geometry / metrics
def footprint(track, veh, z):
    x, y, p = track.to_xy(z[0], z[1])
    h = p + z[2]
    c, s = np.cos(h), np.sin(h)
    hl, hw = veh.length / 2, veh.width / 2
    pts = [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in [(hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw)]]
    return Polygon(pts)


def track_violation(track, veh, z):
    """How far (m) the body sticks out of the track (0 if inside). Uses lateral extent incl. heading."""
    ext = abs(z[1]) + veh.width / 2 * abs(np.cos(z[2])) + veh.length / 2 * abs(np.sin(z[2]))
    return max(0.0, ext - track.hw)


def const_vel_prediction(x, N, dt):
    """(N+1, 2) prediction of (s, ey): constant speed along the track, constant lateral offset."""
    k = np.arange(N + 1)
    return np.stack([x[0] + x[3] * np.cos(x[2]) * dt * k, np.full(N + 1, x[1])], axis=1)


# ------------------------------------------------------------------ solo lap
def run_solo(track, veh, cfg, ctrl, T_max=60.0, laps=1, z0=None, mu_fn=None, noise_std=None, seed=0):
    plant = DynamicPlant(track, veh, mu_fn=mu_fn, noise_std=noise_std, rng=np.random.default_rng(seed))
    ctrl.reset()
    z = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0]) if z0 is None else np.array(z0, float)
    log = {k: [] for k in ["t", "z", "u", "X", "t_solve", "t_total", "ok", "iters", "viol", "alat"]}
    log["dnf"] = False
    n = int(round(T_max / cfg.dt))
    lap_time = np.nan
    for i in range(n):
        x = plant.to_mpc_state(z)
        u, info = ctrl.solve(x)
        log["t"].append(i * cfg.dt); log["z"].append(z.copy()); log["u"].append(u)
        log["X"].append(info["X"]); log["t_solve"].append(info["t"]); log["t_total"].append(info["t_total"])
        log["ok"].append(info["ok"]); log["iters"].append(info["iters"])
        log["viol"].append(track_violation(track, veh, z))
        log["alat"].append(z[3] * z[5])  # ~ vx * r
        z_new = plant.step(z, u, cfg.dt)
        if track_violation(track, veh, z_new) > 2.5 or not np.all(np.isfinite(z_new)):
            log["dnf"] = True  # crashed off track
            break
        if z[0] < laps * track.L <= z_new[0]:  # interpolate crossing time
            lap_time = (i + (laps * track.L - z[0]) / max(z_new[0] - z[0], 1e-9)) * cfg.dt
            z = z_new
            break
        z = z_new
    out = {k: np.array(v) for k, v in log.items() if k not in ("X", "dnf")}
    out["dnf"] = log["dnf"]
    out["X"] = log["X"]; out["lap_time"] = lap_time
    return out


def solo_metrics(log, track, veh):
    ts = np.array(log["t_total"])[1:] * 1e3  # first solve = cold start, reported separately
    return dict(dnf=bool(log["dnf"]), t_cold=float(log["t_total"][0] * 1e3), lap_time=log["lap_time"], max_viol=float(np.max(log["viol"])), time_off=float(np.sum(log["viol"] > 0) * 0.1),
                mean_v=float(np.mean(log["z"][:, 3])), max_alat=float(np.max(np.abs(log["alat"]))),
                t_mean=float(np.mean(ts)), t_p95=float(np.percentile(ts, 95)), t_max=float(np.max(ts)),
                fails=int(np.sum(~log["ok"])), freq_ok=float(np.mean(ts < 20.0)))


# ------------------------------------------------------------------ defender policy (rules of engagement)
def defender_solve(dctrl, x_def, ego_pred, mode, cfg, veh, q_block=3.0, block_range=40.0):
    """Rules of engagement for the defender (the ego is always responsible while it is behind/alongside).
    'A': unaware -> drives its own racing line, no reaction to the ego.
    'B': aware and exploiting -> knows the ego must avoid it, so it mirrors the ego's lateral position (blocks)
         whenever the ego is within block_range behind, including when alongside (it can squeeze).
    'C': rule enforced ('one move, then leave a car's width'): may block while the ego is behind, but once the
         ego overlaps it may not move toward the ego, and it shares responsibility for avoiding contact.
    In every mode the defender must avoid the ego once the ego is clearly ahead (car behind is responsible)."""
    gap = x_def[0] - ego_pred[0, 0]  # >0: ego behind
    L = veh.length
    ego_ahead = gap < -L
    alongside = -L <= gap < L + 1.0
    obs = ego_pred[None] if (ego_ahead or (mode == "C" and alongside)) else None
    if mode == "A":
        return dctrl.solve(x_def, obs, q_ey=0.0)
    if mode == "B" or not alongside:
        if 0.0 < gap < block_range or (mode == "B" and alongside):
            return dctrl.solve(x_def, obs, q_ey=q_block, ey_ref=ego_pred[1:, 1])
        return dctrl.solve(x_def, obs, q_ey=0.0)
    # mode C, ego alongside: hold the line or move away only
    if ego_pred[0, 1] > x_def[1]:
        return dctrl.solve(x_def, obs, q_ey=0.0, ey_hi=x_def[1] + 0.2)
    return dctrl.solve(x_def, obs, q_ey=0.0, ey_lo=x_def[1] - 0.2)


# ------------------------------------------------------------------ two-car race
def run_race(track, cfg, ego_veh, def_veh, ego_ctrl, def_ctrl, def_model=None, ego_mode="naive",
             def_mode="A", gap0=20.0, ey0=(0.0, 0.0), v0=(22.0, 22.0), T_max=40.0, K_ibr=3,
             s0=None, def_brake=None):
    """ego_mode 'naive': constant-velocity prediction of opponent.
    'ibr': iterated best response; ego simulates def_model (a copy of the defender's MPC + its rules)."""
    pe, pd = DynamicPlant(track, ego_veh), DynamicPlant(track, def_veh)
    s0 = 5.0 if s0 is None else s0  # default: start of the main (bottom) straight
    ze = np.array([s0, ey0[0], 0.0, v0[0], 0.0, 0.0])
    zd = np.array([s0 + gap0, ey0[1], 0.0, v0[1], 0.0, 0.0])
    for c in (ego_ctrl, def_ctrl, def_model):
        if c is not None:
            c.reset()
    N, dt = cfg.N, cfg.dt
    L = {k: [] for k in ["t", "ze", "zd", "Xe", "Xd", "Xd_pred", "t_e", "ibr_delta", "dist", "collide", "viol_e", "ok_e", "st_e", "it_e"]}
    ego_plan = None
    sides = []
    dnf = None
    responsible = lambda xe, xd: xd[0] - xe[0] > -ego_veh.length  # ego must avoid a car ahead of / alongside it
    for i in range(int(round(T_max / dt))):
        xe, xd = pe.to_mpc_state(ze), pd.to_mpc_state(zd)
        # --- defender acts on a constant-velocity guess of the ego
        ud, dinfo = defender_solve(def_ctrl, xd, const_vel_prediction(xe, N, dt), def_mode, cfg, def_veh)
        if def_brake is not None and def_brake[0] <= i * dt < def_brake[1]:
            ud = np.array([def_veh.a_min, ud[1]])
        # --- ego
        t0 = time.perf_counter()
        if ego_mode == "naive":
            opp = const_vel_prediction(xd, N, dt)
            ue, einfo = ego_ctrl.solve(xe, opp[None] if responsible(xe, xd) else None)
            deltas = []
        else:
            snapE, snapD = ego_ctrl.snapshot(), def_model.snapshot()
            ego_pred = const_vel_prediction(xe, N, dt) if ego_plan is None else ego_plan
            deltas = []
            for _ in range(K_ibr):
                def_model.restore(snapD)
                _, dm = defender_solve(def_model, xd, ego_pred, def_mode, cfg, def_veh)
                opp = dm["X"][:, :2]
                ego_ctrl.restore(snapE)
                ue, einfo = ego_ctrl.solve(xe, opp[None] if responsible(xe, xd) else None)
                new = einfo["X"][:, :2]
                deltas.append(float(np.max(np.abs(new - ego_pred))))
                ego_pred = new
            ego_plan = np.vstack([ego_pred[1:], ego_pred[-1:]])  # shifted for next step's initial guess
        t_ego = time.perf_counter() - t0
        sides.append(einfo.get("side", 0))
        fe, fd = footprint(track, ego_veh, ze), footprint(track, def_veh, zd)
        L["t"].append(i * dt); L["ze"].append(ze.copy()); L["zd"].append(zd.copy())
        L["Xe"].append(einfo["X"]); L["Xd"].append(dinfo["X"]); L["Xd_pred"].append(opp.copy())
        L["t_e"].append(t_ego); L["ibr_delta"].append(deltas)
        L["dist"].append(fe.distance(fd)); L["collide"].append(fe.intersects(fd))
        L["viol_e"].append(track_violation(track, ego_veh, ze)); L["ok_e"].append(einfo["ok"]); L["st_e"].append(str(einfo["status"])); L["it_e"].append(einfo["iters"])
        ze, zd = pe.step(ze, ue, dt), pd.step(zd, ud, dt)
        if track_violation(track, ego_veh, ze) > 2.5 or track_violation(track, def_veh, zd) > 2.5 \
                or not (np.all(np.isfinite(ze)) and np.all(np.isfinite(zd))):
            dnf = "ego" if track_violation(track, ego_veh, ze) > 2.5 else "def"
            break
    L["side"] = sides
    L["dnf"] = dnf
    out = {k: (np.array(v) if k not in ("Xe", "Xd", "Xd_pred", "ibr_delta", "side", "dnf") else v) for k, v in L.items()}
    return out


def race_metrics(R, veh):
    gap = R["zd"][:, 0] - R["ze"][:, 0]
    passed = np.where(gap < -(veh.length + 1.0))[0]
    t_pass = R["t"][passed[0]] if passed.size else np.nan
    return dict(dnf=R.get("dnf"), t_overtake=float(t_pass), final_gap=float(-gap[-1]), min_dist=float(np.min(R["dist"])),
                collision_time=float(np.sum(R["collide"]) * 0.1), max_viol=float(np.max(R["viol_e"])),
                t_ego_mean=float(np.mean(R["t_e"]) * 1e3), t_ego_max=float(np.max(R["t_e"]) * 1e3))
