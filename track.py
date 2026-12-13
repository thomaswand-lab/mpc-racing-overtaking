"""Closed race track described by its curvature kappa(s) (Frenet frame)."""
import numpy as np
import casadi as ca


class Track:
    def __init__(self, W=260.0, H=140.0, radii=(30.0, 45.0, 18.0, 55.0),
                 chicane=(0.035, 12.0), half_width=6.0, ds=0.5, smooth_sigma=3.0):
        r_br, r_tr, r_tl, r_bl = radii
        if W <= r_bl + r_br or W <= r_tr + r_tl or H <= r_br + r_tr or H <= r_tl + r_bl:
            raise ValueError("Corner radii too large for box")
        kc, lc = chicane
        # longitudinal span of the S-chicane (+,-,-,+ arcs) -> keeps heading & lateral closure exact
        th = np.cumsum(np.repeat([kc, -kc, -kc, kc], 200) * lc / 200)
        span = np.sum(np.cos(th) * lc / 200)
        top = W - r_tr - r_tl
        if top - span < 20.0:
            raise ValueError("Chicane does not fit on top straight")
        q = np.pi / 2
        segs = [  # (length, curvature), counter-clockwise, start at bottom straight
            (W - r_bl - r_br, 0.0), (q * r_br, 1 / r_br),
            (H - r_br - r_tr, 0.0), (q * r_tr, 1 / r_tr),
            ((top - span) / 2, 0.0), (lc, kc), (lc, -kc), (lc, -kc), (lc, kc), ((top - span) / 2, 0.0),
            (q * r_tl, 1 / r_tl),
            (H - r_tl - r_bl, 0.0), (q * r_bl, 1 / r_bl)]
        L = sum(l for l, _ in segs)
        n = int(np.ceil(L / ds))
        self.ds = L / n
        s = np.arange(n) * self.ds
        edges = np.cumsum([0.0] + [l for l, _ in segs])
        k_raw = np.zeros(n)  # exact cell averages -> integral of kappa is exactly 2*pi
        for i, (_, kk) in enumerate(segs):
            ov = np.clip(np.minimum(s + self.ds, edges[i + 1]) - np.maximum(s, edges[i]), 0.0, None)
            k_raw += kk * ov / self.ds
        # periodic Gaussian smoothing (keeps integral of kappa = 2*pi)
        m = int(4 * smooth_sigma / self.ds)
        ker = np.exp(-0.5 * (np.arange(-m, m + 1) * self.ds / smooth_sigma) ** 2)
        ker /= ker.sum()
        k = np.real(np.fft.ifft(np.fft.fft(k_raw) * np.fft.fft(np.roll(np.pad(ker, (0, n - ker.size)), -m))))
        self.L, self.s, self.k = L, s, k
        psi = np.concatenate([[0.0], np.cumsum(k[:-1] * self.ds)])
        x = np.concatenate([[0.0], np.cumsum(np.cos(psi[:-1]) * self.ds)])
        y = np.concatenate([[0.0], np.cumsum(np.sin(psi[:-1]) * self.ds)])
        # close residual of the smoothing (tiny) by a linear correction
        xe = x[-1] + np.cos(psi[-1]) * self.ds
        ye = y[-1] + np.sin(psi[-1]) * self.ds
        self.closure_err = float(np.hypot(xe, ye))
        x -= xe * s / L
        y -= ye * s / L
        self.x, self.y, self.psi = x, y, psi
        self.hw = half_width
        # CasADi linear interpolant on [0, L] with one wrap point
        sg = np.append(s, L)
        self.k_ca = ca.interpolant("kappa", "linear", [sg], np.append(k, k[0]))

    # ---- numpy helpers ----
    def wrap(self, s):
        return np.mod(s, self.L)

    def kappa(self, s):
        return np.interp(self.wrap(s), np.append(self.s, self.L), np.append(self.k, self.k[0]))

    def kappa_ca(self, s):
        return self.k_ca(ca.fmod(ca.fmod(s, self.L) + self.L, self.L))

    def _interp(self, arr, s, angle=False):
        sg = np.append(self.s, self.L)
        if angle:
            a = np.append(np.unwrap(arr), arr[0] + 2 * np.pi)
            return np.interp(self.wrap(s), sg, a)
        return np.interp(self.wrap(s), sg, np.append(arr, arr[0]))

    def to_xy(self, s, ey):
        s = np.asarray(s, float)
        ey = np.asarray(ey, float)
        x0, y0 = self._interp(self.x, s), self._interp(self.y, s)
        p = self._interp(self.psi, s, angle=True)
        return x0 - ey * np.sin(p), y0 + ey * np.cos(p), p

    def ds_signed(self, s_other, s_ego):
        """Signed arc-length gap other-ego wrapped to [-L/2, L/2)."""
        return (np.asarray(s_other) - s_ego + self.L / 2) % self.L - self.L / 2


if __name__ == "__main__":
    t = Track()
    print(f"L = {t.L:.1f} m, closure error before fix = {t.closure_err:.3e} m, "
          f"int kappa = {t.k.sum() * t.ds / (2 * np.pi):.6f} * 2pi")


def braking_profile(track, veh, brake_frac=0.9, n_pass=3, line_gain=None):
    """Terminal-set speed bound v_brake(s): the highest speed at s from which the car can still
    slow down (with brake_frac*|a_min|) for every upcoming corner (|kappa| v^2 <= alat_max).
    Racing analogue of the 'able to stop' control-invariant terminal set of the lecture."""
    # a racing line through a corner has a larger radius than the centreline; approximate the gain by
    # the usable track width (outside-inside-outside), R_line ~ R + line_gain
    line_gain = 2 * (track.hw - veh.width / 2 - 1.0) if line_gain is None else line_gain
    k = np.maximum(np.abs(track.k), 1e-6)
    v = np.minimum(np.sqrt(veh.alat_max * (1.0 / k + line_gain)), veh.v_max)
    ab = brake_frac * abs(veh.a_min)
    n = v.size
    for _ in range(n_pass):  # periodic backward pass
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            v[i] = min(v[i], np.sqrt(v[j] ** 2 + 2 * ab * track.ds))
    sg = np.append(track.s, track.L)
    vg = np.append(v, v[0])
    f_np = lambda s: np.interp(np.mod(s, track.L), sg, vg)
    f_ca_raw = ca.interpolant("vbrake", "bspline", [sg[::4]], vg[::4])  # smooth (C2) for IPOPT
    f_ca = lambda s: f_ca_raw(ca.fmod(ca.fmod(s, track.L) + track.L, track.L))
    return f_np, f_ca, v
