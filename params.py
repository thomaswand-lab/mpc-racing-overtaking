"""Shared parameters: vehicle, track, MPC. Units SI."""
from dataclasses import dataclass, field
import numpy as np

G = 9.81
TOL = 1e-10


@dataclass
class Vehicle:
    m: float = 800.0          # mass [kg]
    Iz: float = 1100.0        # yaw inertia [kg m^2]
    lf: float = 1.2           # CG -> front axle [m]
    lr: float = 1.4           # CG -> rear axle [m]
    length: float = 4.5       # body length [m]
    width: float = 1.9        # body width [m]
    mu: float = 1.1           # tire-road friction (plant only)
    B: float = 10.0           # Pacejka stiffness
    C: float = 1.4            # Pacejka shape
    # actuator limits (shared by MPC and plant saturation)
    a_min: float = -9.0       # max braking [m/s^2]
    a_max: float = 4.0        # max traction [m/s^2]
    d_max: float = 0.35       # max steering [rad]
    da_max: float = 15.0      # jerk limit [m/s^3]
    dd_max: float = 0.8       # steering rate limit [rad/s]
    v_max: float = 32.0       # top speed [m/s]
    alat_frac: float = 0.75   # MPC lateral accel budget as fraction of mu*g (model-mismatch margin)

    @property
    def L(self):
        return self.lf + self.lr

    @property
    def alat_max(self):
        return self.alat_frac * self.mu * G


@dataclass
class MPCConfig:
    N: int = 25               # horizon steps
    dt: float = 0.1           # MPC sampling time [s] (= control period)
    q_prog: float = 10.0      # weight on terminal progress s_N (maximised)
    q_ey: float = 0.01        # tiny centreline regulariser (removes a flat direction on straights)
    r_a: float = 0.05
    r_d: float = 50.0
    r_da: float = 0.02        # input-rate (jerk) penalties
    r_dd: float = 500.0
    rho_lin: float = 1e3      # slack L1 penalty
    rho_quad: float = 10.0    # slack L2 penalty
    rho_obs_lin: float = 1e4  # opponent-clearance slack is 10x more expensive than running wide
    rho_obs_quad: float = 100.0
    ey_margin: float = 1.0    # extra margin to track edge [m]
    # obstacle ellipse semi-axes (Frenet s, ey) = body + safety margin
    obs_a: float = 7.0
    obs_b: float = 3.0
