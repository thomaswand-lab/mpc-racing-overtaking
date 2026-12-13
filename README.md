# Real-Time Autonomous Racing & Overtaking via NMPC and LTV-MPC

ME C231A / EECS C220B final project (UC Berkeley, Fall 2026). Elouan Bruneau, Stanislas Henon, Thomas Wand.

**Video:** https://youtu.be/VIDEO_ID · **Report:** [`report/report.pdf`](report/report.pdf)

| Naive MPC vs. a defender that exploits the rules | Game-theoretic (IBR) ego vs. the same defender |
|---|---|
| ![](docs/squeezed_naive.gif) | ![](docs/overtake_ibr.gif) |

We compare a **nonlinear MPC** (CasADi + IPOPT) and a **sparse LTV-MPC** (OSQP) for autonomous racing. Both use the same cost, constraints and horizon. They are tested closed-loop on a dynamic bicycle plant with Pacejka tires that neither controller models. We then study **competitive overtaking under rules of engagement**, with a naive ego and an iterated-best-response (game-theoretic) ego.

## Key results

| | Lap [s] | Controller time, mean / p95 [ms] | Steps ≥ 50 Hz |
|---|---|---|---|
| NMPC (IPOPT) | 34.54 | 27.7 / 35.8 | 21 % |
| LTV-MPC (OSQP, 1 QP) | 34.18 | 5.8 / 11.5 | 98 % |

- **Terminal set** `v_N ≤ v_brake(s_N)` (the "able to brake for the next corner" set): every horizon of 1.8 s or less crashes without it and finishes the lap with it.
- **Overtaking, 54 runs:** against a defender that exploits the overtaker's duty to avoid it, the naive ego is pushed off the track in 6/9 runs. The IBR ego cuts incidents from 19/27 to 6/27, has zero contacts, and makes 11 clean passes vs. 6.

![](figs/overtake_outcomes.png)

## Install & run

```bash
pip install -r requirements.txt        # Python ≥ 3.10; ffmpeg needed for videos
python3 exp_solo.py nominal            # NMPC vs LTV, low-mu patch, process noise
python3 exp_solo.py ablation           # terminal set x horizon
python3 exp_solo.py braking            # leading car slams on the brakes
python3 exp_race.py A,B,C              # 54 overtaking runs (~10 min on 2 cores)
python3 make_figs.py && python3 gen_tables.py
python3 render.py                      # MP4 clips into videos/
```

## Code map

| file | what |
|---|---|
| `params.py` | vehicle, MPC weights, horizon, slack penalties |
| `track.py` | track from curvature κ(s), Frenet ↔ xy, terminal-set profile `braking_profile` |
| `models.py` | prediction model *f* (kinematic bicycle, RK4, Jacobians) and plant *f_test* (dynamic bicycle + Pacejka) |
| `nmpc.py` | NMPC: multiple shooting, IPOPT, warm start |
| `ltvmpc.py` | LTV-MPC: fixed-sparsity OSQP, relative *s*, convexified opponent, one QP per passing side |
| `sim.py` | closed loop, rules of engagement A/B/C, naive vs IBR ego, metrics |
| `exp_*.py`, `make_figs.py`, `gen_tables.py`, `render.py` | experiments, figures, tables, videos |

## References

Liniger et al. 2015 (MPCC racing) · Rosolia & Borrelli 2018/2020 (LMPC) · Wang, Spica & Schwager 2019 and Wang et al. 2021 (game-theoretic racing) · Zhu & Borrelli 2024 (DG-SQP, open-loop GNE). Full list in the report.
