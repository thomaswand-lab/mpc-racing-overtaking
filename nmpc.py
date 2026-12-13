"""Nonlinear MPC (CasADi + IPOPT), multiple shooting.

CFTOC solved at every step:
  min  -q_prog (s_N - s_0) + sum_k [ r_a a_k^2 + r_d d_k^2 + r_da (da_k)^2 + r_dd (dd_k)^2 + q_ey ey_k^2 ]
       + sum slack penalties (rho_lin * eps + rho_quad * eps^2)
  s.t. x_{k+1} = f(x_k, u_k)                     (RK4 kinematic bicycle, Frenet)
       |ey_k| <= w - eps_ey_k                     (soft track bounds)
       |v_k^2 tan(d_k) / L| <= alat + eps_lat_k   (soft friction / lateral accel)
       sqrt(((s_k-so_k)/A)^2 + ((ey_k-eyo_k)/B)^2) >= 1 - eps_obs_k   (soft ellipsoidal opponent)
       u in U, |u_k - u_{k-1}| <= dt * rate,  0 <= v_k <= v_max,  x_0 = x(t)
"""
import time
import numpy as np
import casadi as ca
from models import kinematic_dt, NX, NU
from track import braking_profile


class NMPC:
    name = "NMPC (IPOPT)"

    def __init__(self, track, veh, cfg, n_obs=1, max_iter=200, ey_max=None, terminal=True, terminal_kw=None):
        self.tr, self.p, self.c = track, veh, cfg
        N, dt = cfg.N, cfg.dt
        self.N, self.n_obs = N, n_obs
        self.F, _ = kinematic_dt(track, veh, dt)
        ey_max = track.hw - veh.width / 2 - cfg.ey_margin if ey_max is None else ey_max
        self.ey_max = ey_max

        X = ca.SX.sym("X", NX, N + 1)
        U = ca.SX.sym("U", NU, N)
        Eey = ca.SX.sym("Eey", N)
        Elat = ca.SX.sym("Elat", N)
        Eob = ca.SX.sym("Eob", N * max(n_obs, 1))
        Eterm = ca.SX.sym("Eterm", 1)
        P_x0 = ca.SX.sym("x0", NX)
        P_up = ca.SX.sym("uprev", NU)
        P_ob = ca.SX.sym("ob", 2 * n_obs * (N + 1))  # predicted opponent (s, ey) per stage
        P_on = ca.SX.sym("on", max(n_obs, 1))          # 1 = obstacle active
        P_qey = ca.SX.sym("qey")                      # runtime centreline weight
        P_eyref = ca.SX.sym("eyref")

        J = -cfg.q_prog * (X[0, N] - X[0, 0])
        g, lbg, ubg = [X[:, 0] - P_x0], [0.0] * NX, [0.0] * NX
        rate = np.array([veh.da_max, veh.dd_max]) * dt
        for k in range(N):
            uk, ukm = U[:, k], (P_up if k == 0 else U[:, k - 1])
            du = uk - ukm
            J += cfg.r_a * uk[0] ** 2 + cfg.r_d * uk[1] ** 2 + cfg.r_da * du[0] ** 2 + cfg.r_dd * du[1] ** 2
            J += P_qey * (X[1, k + 1] - P_eyref) ** 2
            g += [X[:, k + 1] - self.F(X[:, k], uk)]; lbg += [0.0] * NX; ubg += [0.0] * NX
            g += [du]; lbg += list(-rate); ubg += list(rate)
            # soft track bounds on predicted states 1..N
            g += [X[1, k + 1] - Eey[k], X[1, k + 1] + Eey[k]]; lbg += [-ca.inf, -ey_max]; ubg += [ey_max, ca.inf]
            alat = X[3, k] ** 2 * ca.tan(uk[1]) / veh.L
            g += [alat - Elat[k], alat + Elat[k]]; lbg += [-ca.inf, -veh.alat_max]; ubg += [veh.alat_max, ca.inf]
            for j in range(n_obs):
                o = 2 * (j * (N + 1) + k + 1)
                h = ((X[0, k + 1] - P_ob[o]) / cfg.obs_a) ** 2 + ((X[1, k + 1] - P_ob[o + 1]) / cfg.obs_b) ** 2
                # inactive obstacle -> constraint trivially satisfied
                g += [ca.sqrt(h + 1e-9) + Eob[j * N + k] + (1 - P_on[j]) * 1e3]; lbg += [1.0]; ubg += [ca.inf]
        if terminal:  # terminal set X_f: able to brake for every upcoming corner
            _, vb_ca, _ = braking_profile(track, veh, **(terminal_kw or {}))
            g += [X[3, N] - vb_ca(X[0, N]) - Eterm]; lbg += [-ca.inf]; ubg += [0.0]
        for E in (Eey, Elat, Eterm):
            J += cfg.rho_lin * ca.sum1(E) + cfg.rho_quad * ca.sumsqr(E)
        J += cfg.rho_obs_lin * ca.sum1(Eob) + cfg.rho_obs_quad * ca.sumsqr(Eob)

        w = ca.vertcat(ca.vec(X), ca.vec(U), Eey, Elat, Eob, Eterm)
        pr = ca.vertcat(P_x0, P_up, P_ob, P_on, P_qey, P_eyref)
        self.nw = w.shape[0]
        nlp = {"x": w, "f": J, "g": ca.vertcat(*g), "p": pr}
        opts = {"ipopt.print_level": 0, "print_time": 0, "ipopt.max_iter": max_iter,
                "ipopt.tol": 1e-6, "ipopt.acceptable_tol": 1e-4, "ipopt.warm_start_init_point": "yes",
                "ipopt.mu_init": 1e-3, "ipopt.sb": "yes"}
        self.solver = ca.nlpsol("nmpc", "ipopt", nlp, opts)
        self.lbg, self.ubg = np.array(lbg, float), np.array(ubg, float)
        # variable bounds
        lbw = -np.inf * np.ones(self.nw)
        ubw = np.inf * np.ones(self.nw)
        iX = np.arange(NX * (N + 1)).reshape(N + 1, NX)
        lbw[iX[:, 3]], ubw[iX[:, 3]] = 0.0, veh.v_max
        ubw[iX[:5, 3]] = veh.v_max + 0.6  # x0 may sit at v_max with the jerk limit still accelerating
        iU = NX * (N + 1) + np.arange(NU * N).reshape(N, NU)
        lbw[iU[:, 0]], ubw[iU[:, 0]] = veh.a_min, veh.a_max
        lbw[iU[:, 1]], ubw[iU[:, 1]] = -veh.d_max, veh.d_max
        lbw[NX * (N + 1) + NU * N:] = 0.0
        self.lbw, self.ubw, self.iX, self.iU = lbw, ubw, iX, iU
        self.w0, self.lam_g, self.lam_x = None, None, None
        self.u_prev = np.zeros(NU)

    def reset(self):
        self.w0 = self.lam_g = self.lam_x = None
        self.u_prev = np.zeros(NU)

    def _initial_guess(self, x0):
        N = self.N
        if self.w0 is None:  # roll out a gentle constant-speed guess
            Xg = np.zeros((N + 1, NX)); Ug = np.zeros((N, NU)); Xg[0] = x0
            for k in range(N):
                Xg[k + 1] = np.array(self.F(Xg[k], Ug[k])).ravel()
        else:  # shift previous solution by one stage
            Xp = self.w0[self.iX]; Up = self.w0[self.iU]
            Ug = np.vstack([Up[1:], Up[-1:]])
            Xg = np.vstack([x0, Xp[2:], np.array(self.F(Xp[-1], Up[-1])).ravel()])
        w = np.zeros(self.nw)
        w[self.iX] = Xg; w[self.iU] = Ug
        return w

    def solve(self, x0, obs=None, q_ey=None, ey_ref=0.0):
        """x0: MPC state; obs: array (n_obs, N+1, 2) of predicted opponent (s, ey) or None."""
        t_start = time.perf_counter()
        x0 = np.asarray(x0, float)
        if x0.shape != (NX,) or not np.all(np.isfinite(x0)):
            raise ValueError(f"bad state {x0}")
        N = self.N
        ob = np.zeros((self.n_obs, N + 1, 2)); on = np.zeros(max(self.n_obs, 1))
        if obs is not None and self.n_obs > 0:
            obs = np.asarray(obs, float)
            if obs.shape != (self.n_obs, N + 1, 2):
                raise ValueError(f"obs shape {obs.shape} != {(self.n_obs, N + 1, 2)}")
            ob, on[:] = obs, 1.0
            on[~np.all(np.isfinite(obs.reshape(self.n_obs, -1)), axis=1)] = 0.0
            ob = np.nan_to_num(ob)
        q = self.c.q_ey if q_ey is None else q_ey
        p = np.concatenate([x0, self.u_prev, ob.ravel(), on, [q, ey_ref]])
        w0 = self._initial_guess(x0)
        args = dict(x0=w0, p=p, lbx=self.lbw, ubx=self.ubw, lbg=self.lbg, ubg=self.ubg)
        if self.lam_g is not None:
            args.update(lam_g0=self.lam_g, lam_x0=self.lam_x)
        t0 = time.perf_counter()
        sol = self.solver(**args)
        t_solve = time.perf_counter() - t0
        stats = self.solver.stats()
        ok = stats["success"] or stats["return_status"] in ("Solved_To_Acceptable_Level", "Maximum_Iterations_Exceeded")
        w = np.array(sol["x"]).ravel()
        if not np.all(np.isfinite(w)) or not ok:
            # fall back: shifted previous plan (always available after first success)
            w = w0; ok = False
        else:
            self.lam_g = np.array(sol["lam_g"]).ravel(); self.lam_x = np.array(sol["lam_x"]).ravel()
        self.w0 = w
        X, U = w[self.iX], w[self.iU]
        u = np.clip(U[0], [self.p.a_min, -self.p.d_max], [self.p.a_max, self.p.d_max])
        self.u_prev = u.copy()
        return u, dict(X=X, U=U, t=t_solve, t_total=time.perf_counter() - t_start, ok=ok, status=stats["return_status"], iters=stats["iter_count"])
