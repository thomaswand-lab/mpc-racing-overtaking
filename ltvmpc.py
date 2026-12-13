"""Sparse LTV-MPC (OSQP). Same cost/constraints as NMPC, convexified around the shifted previous plan.

  dynamics   x_{k+1} = A_k x_k + B_k u_k + c_k,  (A_k, B_k) = Jacobians of RK4 model at (xbar_k, ubar_k)
  friction   v^2 tan(d)/L linearised at (vbar_k, dbar_k)                 (soft)
  opponent   tangent half-space of the ellipse at the radial projection of xbar_k onto its boundary:
             n_k^T [s_k, ey_k] >= n_k^T p_k - eps_k                      (soft, conservative = inner approx.
             of the free space because the ellipse exterior's complement is convex)
Decision vector z = [x_0..x_N, u_0..u_{N-1}, eps_ey(N), eps_lat(N), eps_obs(N*n_obs)].
The sparsity pattern is fixed, so OSQP is set up once and only (q, A-values, l, u) are updated.
"""
import time
import numpy as np
import scipy.sparse as sp
import osqp
from models import kinematic_dt, NX, NU
from track import braking_profile
from params import TOL


class LTVMPC:
    name = "LTV-MPC (OSQP)"

    def __init__(self, track, veh, cfg, n_obs=1, n_iter=1, ey_max=None, eps_abs=1e-4, max_iter=4000, rho=0.1, scaling=10,
                 terminal=True, homotopy=False, terminal_kw=None):
        self.tr, self.p, self.c = track, veh, cfg
        N = cfg.N
        self.N, self.n_obs, self.n_iter = N, n_obs, n_iter
        self.F, self.J = kinematic_dt(track, veh, cfg.dt)
        self.Jmap = self.J.map(N)
        self.ey_max = track.hw - veh.width / 2 - cfg.ey_margin if ey_max is None else ey_max
        # ---- index bookkeeping ----
        self.ix = np.arange(NX * (N + 1)).reshape(N + 1, NX)
        o = NX * (N + 1)
        self.iu = o + np.arange(NU * N).reshape(N, NU); o += NU * N
        self.iey = o + np.arange(N); o += N
        self.ilat = o + np.arange(N); o += N
        self.iob = o + np.arange(N * n_obs).reshape(n_obs, N) if n_obs else np.zeros((0, N), int); o += N * n_obs
        self.iterm = o; o += 1
        self.nz = o
        self.terminal, self.homotopy = terminal, homotopy
        self.vb_np, _, _ = braking_profile(track, veh, **(terminal_kw or {}))
        self._build_cost()
        self._build_constraint_pattern()
        self._solvers = {}
        self.hysteresis = 50.0  # cost bonus for keeping the previous passing side (avoids chattering)
        self.eps_abs, self.max_iter, self.rho, self.scaling = eps_abs, max_iter, rho, scaling
        self.reset()

    def reset(self):
        self.Xbar, self.Ubar = None, None
        self.u_prev = np.zeros(NU)
        self.side_prev = 0

    # ---------- cost: P constant, q depends on u_prev ----------
    def _build_cost(self):
        c, N = self.c, self.N
        rows, cols, vals = [], [], []
        def add(i, j, v):
            rows.append(i); cols.append(j); vals.append(v)
        for k in range(N):
            for d, (r, rr) in enumerate([(c.r_a, c.r_da), (c.r_d, c.r_dd)]):
                i = self.iu[k, d]
                add(i, i, 2 * r)
                add(i, i, 2 * rr)                     # (u_k - u_{k-1})^2 diagonal part
                if k > 0:
                    j = self.iu[k - 1, d]
                    add(j, j, 2 * rr); add(i, j, -2 * rr); add(j, i, -2 * rr)
        for idx in [self.iey, self.ilat, [self.iterm]]:
            for i in idx:
                add(i, i, 2 * c.rho_quad)
        for i in self.iob.ravel():
            add(i, i, 2 * c.rho_obs_quad)
        self.P_base = sp.coo_matrix((vals, (rows, cols)), shape=(self.nz, self.nz)).tocsc()
        self.iey_x = self.ix[1:, 1]  # for optional centreline tracking (diagonal added in q / P)
        q = np.zeros(self.nz)
        q[self.ix[N, 0]] -= c.q_prog
        q[self.ix[0, 0]] += c.q_prog
        q[self.iey] = q[self.ilat] = c.rho_lin
        if self.n_obs:
            q[self.iob.ravel()] = c.rho_obs_lin
        q[self.iterm] = c.rho_lin
        self.q_base = q

    # ---------- constraints with fixed pattern ----------
    def _build_constraint_pattern(self):
        N, ix, iu = self.N, self.ix, self.iu
        R, C = [], []
        r = 0
        rows = {}
        # x0 = xinit
        rows["x0"] = np.arange(r, r + NX)
        for i in range(NX):
            R.append(r + i); C.append(ix[0, i])
        r += NX
        # dynamics: x_{k+1} - A x_k - B u_k = c   (entries: I, dense A, dense B)
        rows["dyn"] = r + np.arange(N * NX).reshape(N, NX)
        self.dyn_slots = []
        for k in range(N):
            for i in range(NX):
                rr = r + k * NX + i
                R.append(rr); C.append(ix[k + 1, i])
                for j in range(NX):
                    R.append(rr); C.append(ix[k, j])
                for j in range(NU):
                    R.append(rr); C.append(iu[k, j])
        r += N * NX
        # input box + rate (rate on k=0 uses u_prev in bounds)
        rows["ubox"] = r + np.arange(N * NU).reshape(N, NU)
        for k in range(N):
            for j in range(NU):
                R.append(r + k * NU + j); C.append(iu[k, j])
        r += N * NU
        rows["rate"] = r + np.arange(N * NU).reshape(N, NU)
        for k in range(N):
            for j in range(NU):
                R.append(r + k * NU + j); C.append(iu[k, j])
                if k > 0:
                    R.append(r + k * NU + j); C.append(iu[k - 1, j])
        r += N * NU
        # speed box (stages 1..N)
        rows["vbox"] = r + np.arange(N)
        for k in range(N):
            R.append(r + k); C.append(ix[k + 1, 3])
        r += N
        # soft track bounds: ey - e <= ey_max ; ey + e >= -ey_max
        rows["ey"] = r + np.arange(2 * N).reshape(N, 2)
        for k in range(N):
            for t in range(2):
                R += [r + 2 * k + t, r + 2 * k + t]; C += [ix[k + 1, 1], self.iey[k]]
        r += 2 * N
        # soft lateral accel: gv*v + gd*d -/+ e  (two rows per stage)
        rows["lat"] = r + np.arange(2 * N).reshape(N, 2)
        for k in range(N):
            for t in range(2):
                R += [r + 2 * k + t] * 3; C += [ix[k, 3], iu[k, 1], self.ilat[k]]
        r += 2 * N
        # opponent half-spaces: ns*s + ney*ey + e >= b
        rows["obs"] = r + np.arange(self.n_obs * N).reshape(self.n_obs, N) if self.n_obs else np.zeros((0, N), int)
        for j in range(self.n_obs):
            for k in range(N):
                R += [r + j * N + k] * 3; C += [ix[k + 1, 0], ix[k + 1, 1], self.iob[j, k]]
        r += self.n_obs * N
        # terminal set: v_N - dvb * s_N - eps_term <= vb(sbar) - dvb * sbar
        rows["term"] = r
        R += [r] * 3; C += [ix[N, 3], ix[N, 0], self.iterm]
        r += 1
        # slack >= 0
        rows["slk"] = r + np.arange(self.nz - self.iey[0])
        for i, col in enumerate(range(self.iey[0], self.nz)):
            R.append(r + i); C.append(col)
        r += self.nz - self.iey[0]
        self.m = r
        self.rows = rows
        R, C = np.array(R), np.array(C)
        key = R * self.nz + C
        if np.unique(key).size != key.size:
            raise RuntimeError("duplicate entries in constraint pattern")
        self.R, self.C = R, C
        # permutation COO -> CSC data order (pattern fixed, so computed once)
        tag = sp.csc_matrix((np.arange(1, R.size + 1, dtype=float), (R, C)), shape=(self.m, self.nz))
        tag.sort_indices()
        self.perm = tag.data.astype(int) - 1

    def _fill(self, x0, Xb, Ub, obs, on, side=0):
        """Values of A (COO order), l, u for linearisation (Xb, Ub)."""
        N, p, c = self.N, self.p, self.c
        V = []
        l = np.zeros(self.m); u = np.zeros(self.m)
        V += [1.0] * NX
        o = x0[0]  # QP works with s relative to the current position (conditioning: s is O(100) m)
        self._o = o
        x0r = x0.copy(); x0r[0] -= o
        l[self.rows["x0"]] = u[self.rows["x0"]] = x0r
        Fk, Ak, Bk = self.Jmap(Xb[:N].T, Ub.T)
        Fk = np.array(Fk).T  # (N, NX)
        Ak = np.array(Ak)
        Bk = np.array(Bk)
        for k in range(N):
            A = Ak[:, k * NX:(k + 1) * NX]; B = Bk[:, k * NU:(k + 1) * NU]
            if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
                raise FloatingPointError("non-finite Jacobian")
            ck = Fk[k] - A @ Xb[k] - B @ Ub[k] + (A[:, 0] - np.eye(NX)[0]) * o
            for i in range(NX):
                V.append(1.0); V += list(-A[i]); V += list(-B[i])
            l[self.rows["dyn"][k]] = u[self.rows["dyn"][k]] = ck
        V += [1.0] * (N * NU)
        l[self.rows["ubox"]] = [p.a_min, -p.d_max]; u[self.rows["ubox"]] = [p.a_max, p.d_max]
        rate = np.array([p.da_max, p.dd_max]) * c.dt
        for k in range(N):
            V += [1.0, 1.0] if k == 0 else [1.0, -1.0, 1.0, -1.0]
        l[self.rows["rate"]] = -rate; u[self.rows["rate"]] = rate
        l[self.rows["rate"][0]] += self.u_prev; u[self.rows["rate"][0]] += self.u_prev
        V += [1.0] * N
        l[self.rows["vbox"]] = 0.0
        u[self.rows["vbox"]] = p.v_max + np.where(np.arange(N) < 4, 0.6, 0.0)  # jerk limit needs a few steps to stop accelerating
        for k in range(N):
            V += [1.0, -1.0, 1.0, 1.0]
        re = self.rows["ey"]
        l[re[:, 0]] = -np.inf; u[re[:, 0]] = self._hi
        l[re[:, 1]] = self._lo; u[re[:, 1]] = np.inf
        rl = self.rows["lat"]
        vb = Xb[:N, 3]; db = Ub[:, 1]
        g = vb ** 2 * np.tan(db) / p.L
        gv = 2 * vb * np.tan(db) / p.L
        gd = vb ** 2 / (np.cos(db) ** 2 * p.L)
        off = g - gv * vb - gd * db
        for k in range(N):
            V += [gv[k], gd[k], -1.0, gv[k], gd[k], 1.0]
        l[rl[:, 0]] = -np.inf; u[rl[:, 0]] = p.alat_max - off
        l[rl[:, 1]] = -p.alat_max - off; u[rl[:, 1]] = np.inf
        ro = self.rows["obs"]
        for j in range(self.n_obs):
            for k in range(N):
                if on[j]:
                    cs, ce = obs[j, k + 1]
                    ds_, de = Xb[k + 1, 0] - cs, Xb[k + 1, 1] - ce
                    if side != 0 and abs(ds_) < c.obs_a:  # force the side of this homotopy class
                        de = side * max(side * de, 0.5 * c.obs_b)
                    h = np.sqrt((ds_ / c.obs_a) ** 2 + (de / c.obs_b) ** 2)
                    if h < 1e-6:  # linearisation point at the centre: push sideways
                        ds_, de, h = 0.0, c.obs_b, 1.0
                    ps, pe = cs + ds_ / h, ce + de / h       # radial projection on the boundary
                    n = np.array([(ps - cs) / c.obs_a ** 2, (pe - ce) / c.obs_b ** 2])
                    n /= max(np.linalg.norm(n), TOL)
                    V += [n[0], n[1], 1.0]
                    l[ro[j, k]] = n @ np.array([ps, pe]) - n[0] * o; u[ro[j, k]] = np.inf
                else:
                    V += [0.0, 0.0, 1.0]
                    l[ro[j, k]] = -np.inf; u[ro[j, k]] = np.inf
        if self.terminal:
            sb = Xb[N, 0]
            dvb = (self.vb_np(sb + 0.5) - self.vb_np(sb - 0.5)) / 1.0
            V += [1.0, -dvb, -1.0]
            l[self.rows["term"]] = -np.inf; u[self.rows["term"]] = self.vb_np(sb) - dvb * (sb - o)
        else:
            V += [0.0, 0.0, -1.0]
            l[self.rows["term"]] = -np.inf; u[self.rows["term"]] = np.inf
        V += [1.0] * len(self.rows["slk"])
        l[self.rows["slk"]] = 0.0; u[self.rows["slk"]] = np.inf
        V = np.array(V)
        if V.size != self.R.size:
            raise RuntimeError("pattern/value size mismatch")
        return V, l, u

    def _rollout(self, x0, U):
        X = np.zeros((self.N + 1, NX)); X[0] = x0
        for k in range(self.N):
            X[k + 1] = np.array(self.F(X[k], U[k])).ravel()
        return X

    def snapshot(self):
        return (None if self.Ubar is None else self.Ubar.copy(), self.u_prev.copy(), self.side_prev)

    def restore(self, snap):
        self.Ubar = None if snap[0] is None else snap[0].copy()
        self.u_prev = snap[1].copy()
        self.side_prev = snap[2]

    def solve(self, x0, obs=None, q_ey=None, ey_ref=0.0, ey_lo=None, ey_hi=None):
        """ey_ref: scalar or (N,) reference for stages 1..N (used for blocking);
        ey_lo/ey_hi: optional per-call (scalar or (N,)) lane restriction, intersected with track bounds."""
        t_start = time.perf_counter()
        x0 = np.asarray(x0, float)
        if x0.shape != (NX,) or not np.all(np.isfinite(x0)):
            raise ValueError(f"bad state {x0}")
        N = self.N
        on = np.zeros(max(self.n_obs, 1), bool)
        ob = np.zeros((self.n_obs, N + 1, 2))
        if obs is not None and self.n_obs:
            obs = np.asarray(obs, float)
            if obs.shape != (self.n_obs, N + 1, 2):
                raise ValueError(f"obs shape {obs.shape}")
            on[:self.n_obs] = np.all(np.isfinite(obs.reshape(self.n_obs, -1)), axis=1)
            ob = np.nan_to_num(obs)
        # linearisation trajectory: shifted previous inputs, rolled out from the measured state
        Ub = np.zeros((N, NU)) if self.Ubar is None else np.vstack([self.Ubar[1:], self.Ubar[-1:]])
        Xb = self._rollout(x0, Ub)
        q = self.q_base.copy()
        P = self.P_base
        qe = self.c.q_ey if q_ey is None else q_ey
        ey_ref = np.broadcast_to(np.asarray(ey_ref, float), (N,))
        if not np.all(np.isfinite(ey_ref)):
            raise ValueError("non-finite ey_ref")
        Pd = np.zeros(self.nz); Pd[self.iey_x] = 2 * qe
        q[self.iey_x] += -2 * qe * ey_ref
        hi = self.ey_max if ey_hi is None else np.minimum(self.ey_max, ey_hi)
        lo = -self.ey_max if ey_lo is None else np.maximum(-self.ey_max, ey_lo)
        self._hi = np.broadcast_to(np.asarray(hi, float), (N,)).copy()
        self._lo = np.broadcast_to(np.asarray(lo, float), (N,)).copy()
        bad = self._lo > self._hi - 0.2  # keep a non-empty (soft) corridor
        mid = 0.5 * (self._lo + self._hi)
        self._lo[bad], self._hi[bad] = mid[bad] - 0.1, mid[bad] + 0.1
        P = (P + sp.diags(Pd)).tocsc()
        for d in range(NU):  # rate penalty on u_0 - u_prev -> linear term
            q[self.iu[0, d]] += -2 * (self.c.r_da, self.c.r_dd)[d] * self.u_prev[d]
        # homotopy classes (lecture section 5, option A): one convex QP per way of passing the opponent
        cands = [0]
        if self.homotopy and self.n_obs and on[:self.n_obs].any():
            near = np.abs(Xb[1:, 0][None] - ob[:, 1:, 0]) < self.c.obs_a + 15.0
            if near.any():
                cands = [0, 1, -1]  # 0: follow previous plan (radial linearisation), +1: pass left, -1: pass right
        t_tot, it, best = 0.0, 0, None
        self.last_res = []
        for cand in cands:
            Xc, Uc = Xb, Ub
            for _ in range(self.n_iter):
                V, l, u = self._fill(x0, Xc, Uc, ob, on, side=cand)
                t0 = time.perf_counter()
                key = cand
                if key not in self._solvers or self._solvers[key][1] != qe:
                    A = sp.csc_matrix((V, (self.R, self.C)), shape=(self.m, self.nz))
                    sol = osqp.OSQP()
                    sol.setup(sp.triu(P).tocsc(), q, A, l, u, verbose=False, eps_abs=self.eps_abs,
                              eps_rel=self.eps_abs, max_iter=self.max_iter, polishing=False, rho=self.rho,
                              scaling=self.scaling, warm_starting=True, adaptive_rho=True)
                    self._solvers[key] = (sol, qe)
                else:
                    self._solvers[key][0].update(q=q, l=l, u=u, Ax=V[self.perm])
                res = self._solvers[key][0].solve()
                self.last_res.append((cand, res.info.status, res.info.iter, round(res.info.obj_val, 1)))
                t_tot += time.perf_counter() - t0
                it += res.info.iter
                z = res.x
                ok = z is not None and np.all(np.isfinite(z)) and int(res.info.status_val) in (1, 2, 7)
                if not ok:
                    break
                Uc = z[self.iu].copy()
                Xc = self._rollout(x0, Uc)
            if ok:
                self.last_slacks = dict(ey=z[self.iey].round(2), lat=z[self.ilat].round(2), ob=z[self.iob].round(2) if self.n_obs else None, term=round(z[self.iterm], 2), a=z[self.iu[:, 0]].round(1), d=z[self.iu[:, 1]].round(3))
                J = float(res.info.obj_val) + (0.0 if cand == self.side_prev else self.hysteresis)
                if best is None or J < best[0]:
                    best = (J, cand, z, Uc, res.info.status)
        ok = best is not None
        if not ok:  # fall back on shifted plan
            Ub = np.zeros((N, NU)) if self.Ubar is None else np.vstack([self.Ubar[1:], self.Ubar[-1:]])
            Xq = self._rollout(x0, Ub)
            status, side = "failed", self.side_prev
        else:
            _, side, z, Ub, status = best
            Xq = z[self.ix].copy(); Xq[:, 0] += self._o
        self.side_prev = side if len(cands) > 1 else 0
        self.Ubar = Ub
        uo = np.clip(Ub[0], [self.p.a_min, -self.p.d_max], [self.p.a_max, self.p.d_max])
        self.u_prev = uo.copy()
        return uo, dict(X=Xq, U=Ub, t=t_tot, t_total=time.perf_counter() - t_start, ok=ok, status=status, iters=it,
                        side=side, n_qp=len(cands))
