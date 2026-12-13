"""Prediction model (kinematic bicycle, Frenet) and simulation plant (dynamic bicycle + Pacejka, Frenet)."""
import numpy as np
import casadi as ca
from params import G, TOL

NX, NU = 4, 2  # MPC state [s, ey, epsi, v], input [a, delta]


def kinematic_ct(track, veh):
    """Continuous-time kinematic bicycle in the Frenet frame, as CasADi expression."""
    x = ca.SX.sym("x", NX)
    u = ca.SX.sym("u", NU)
    s, ey, ep, v = x[0], x[1], x[2], x[3]
    a, d = u[0], u[1]
    beta = ca.atan(veh.lr / veh.L * ca.tan(d))
    k = track.kappa_ca(s)
    sdot = v * ca.cos(ep + beta) / (1 - k * ey)
    xdot = ca.vertcat(sdot, v * ca.sin(ep + beta), v / veh.lr * ca.sin(beta) - k * sdot, a)
    return ca.Function("f_ct", [x, u], [xdot])


def kinematic_dt(track, veh, dt, n_rk=2):
    """RK4 discretisation x(k+1) = f(x(k), u(k)) with ZOH input, plus Jacobians."""
    f = kinematic_ct(track, veh)
    x = ca.SX.sym("x", NX)
    u = ca.SX.sym("u", NU)
    h = dt / n_rk
    xn = x
    for _ in range(n_rk):
        k1 = f(xn, u)
        k2 = f(xn + h / 2 * k1, u)
        k3 = f(xn + h / 2 * k2, u)
        k4 = f(xn + h * k3, u)
        xn = xn + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    F = ca.Function("F", [x, u], [xn])
    J = ca.Function("J", [x, u], [xn, ca.jacobian(xn, x), ca.jacobian(xn, u)])
    return F, J


class DynamicPlant:
    """Higher-fidelity plant: dynamic bicycle with Pacejka lateral tires in Frenet coordinates.
    state z = [s, ey, epsi, vx, vy, r]. The MPCs never see this model (deliberate mismatch)."""

    def __init__(self, track, veh, h=0.005, mu_fn=None, noise_std=None, rng=None):
        self.tr, self.p, self.h = track, veh, h
        self.mu_fn = mu_fn or (lambda s: veh.mu)
        self.noise_std = noise_std  # std of additive noise on (vy, r) per control step
        self.rng = rng or np.random.default_rng(0)
        lf, lr = veh.lf, veh.lr
        self.Fzf = veh.m * G * lr / veh.L
        self.Fzr = veh.m * G * lf / veh.L

    def f(self, z, u):
        p = self.p
        s, ey, ep, vx, vy, r = z
        a, d = u
        vx_c = max(vx, 1.0)
        mu = self.mu_fn(s)
        af = d - np.arctan2(vy + p.lf * r, vx_c)
        ar = -np.arctan2(vy - p.lr * r, vx_c)
        Fyf = mu * self.Fzf * np.sin(p.C * np.arctan(p.B * af))
        Fyr = mu * self.Fzr * np.sin(p.C * np.arctan(p.B * ar))
        # longitudinal force limited by the remaining friction (friction circle, rear-dominated)
        Fx = p.m * a
        Fx_cap = np.sqrt(max((mu * p.m * G) ** 2 - Fyf ** 2 - Fyr ** 2, 0.0))
        Fx = np.clip(Fx, -Fx_cap, Fx_cap)
        k = self.tr.kappa(s)
        den = 1 - k * ey
        if abs(den) < 1e-3:
            den = np.copysign(1e-3, den)
        sdot = (vx * np.cos(ep) - vy * np.sin(ep)) / den
        return np.array([
            sdot,
            vx * np.sin(ep) + vy * np.cos(ep),
            r - k * sdot,
            (Fx - Fyf * np.sin(d)) / p.m + vy * r,
            (Fyr + Fyf * np.cos(d)) / p.m - vx * r,
            (p.lf * Fyf * np.cos(d) - p.lr * Fyr) / p.Iz])

    def step(self, z, u, T):
        u = np.clip(np.asarray(u, float), [self.p.a_min, -self.p.d_max], [self.p.a_max, self.p.d_max])
        if not np.all(np.isfinite(u)):
            raise ValueError("non-finite input to plant")
        n = max(1, int(round(T / self.h)))
        h = T / n
        z = np.array(z, float)
        for _ in range(n):
            k1 = self.f(z, u)
            k2 = self.f(z + h / 2 * k1, u)
            k3 = self.f(z + h / 2 * k2, u)
            k4 = self.f(z + h * k3, u)
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if self.noise_std is not None:
            z[4:6] += self.rng.normal(0.0, self.noise_std)
        z[3] = min(z[3], self.p.v_max * 1.05)
        return z

    @staticmethod
    def to_mpc_state(z):
        """Measured MPC state [s, ey, epsi, |v|] (body heading; slip is the model-mismatch part)."""
        s, ey, ep, vx, vy, _ = z
        return np.array([s, ey, ep, np.hypot(vx, vy)])


def kinematic_plant_step(F, x, u):
    return np.array(F(x, u)).ravel()
