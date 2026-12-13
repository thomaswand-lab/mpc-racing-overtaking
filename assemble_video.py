"""Assemble a silent draft cut of the YouTube video (title cards + figures + simulation clips)."""
import subprocess, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.image import imread

os.makedirs("videos/seg", exist_ok=True)
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30"]


def card(path, title, lines=(), img=None):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.text(0.05, 0.90, title, fontsize=40, weight="bold", va="top")
    y = 0.80
    for l in lines:
        fig.text(0.06, y, l, fontsize=26, va="top", color="#333333"); y -= 0.065
    if img is not None:
        im = imread(img)
        h, w = im.shape[:2]
        top = y - 0.02
        aw = 0.9; ah = aw * h / w * 19.2 / 10.8
        if ah > top - 0.03:
            ah = top - 0.03; aw = ah * w / h * 10.8 / 19.2
        ax = fig.add_axes([(1 - aw) / 2, top - ah, aw, ah]); ax.imshow(im); ax.axis("off")
    fig.savefig(path, dpi=100); plt.close(fig)


def still(png, seconds, out):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-t", str(seconds), "-i", png, "-vf",
                    "scale=1920:1080,format=yuv420p", *ENC, out], check=True)


def clip(src, out, start=0.0, dur=None, speed=1.0):
    args = ["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-i", src]
    if dur:
        args += ["-t", str(dur)]
    args += ["-vf", f"setpts=PTS/{speed},scale=1920:1080", "-an", *ENC, out]
    subprocess.run(args, check=True)


segs = []
def add_card(name, sec, *a, **k):
    p = f"videos/seg/{name}.png"; card(p, *a, **k); o = f"videos/seg/{name}.mp4"; still(p, sec, o); segs.append(o)
def add_clip(name, src, **k):
    o = f"videos/seg/{name}.mp4"; clip(src, o, **k); segs.append(o)

add_card("00_title", 7, "Real-Time Autonomous Racing & Overtaking\nvia NMPC and LTV-MPC",
         ["", "", "ME C231A / EECS C220B  -  Final project", "Elouan Bruneau  -  Stanislas Henon  -  Thomas Wand"])
add_card("01_setup", 12, "Setup: model vs. plant",
         ["MPC model f: kinematic bicycle in the Frenet frame (s, e_y, e_psi, v)",
          "Plant f_test: dynamic bicycle + Pacejka tires (the MPC never sees it)",
          "Cost: maximise progress s_N  |  soft track, friction, opponent constraints",
          "Terminal set X_f = { v <= v_brake(s) }: 'able to brake for the next corner'"], img="figs/racing_lines.png")
add_clip("02_ghost", "videos/01_ghost_LTV_vs_NMPC.mp4", speed=1.5)
add_card("03_timing", 10, "Same lap, 5x less computation", [], img="figs/solve_time_cdf.png")
add_card("04_speed", 9, "Speed profiles", [], img="figs/speed_profile.png")
add_clip("05_abl_none", "videos/02_ablation_N12_none.mp4")
add_clip("06_abl_strict", "videos/02_ablation_N12_strict.mp4", dur=12)
add_card("07_abl", 9, "Terminal set: persistent feasibility has a price", [], img="figs/terminal_ablation.png")
add_card("08_rules", 12, "Competitive racing: rules of engagement",
         ["A  unaware defender: drives its own racing line",
          "B  aware defender: knows the overtaker must avoid it -> blocks and squeezes",
          "C  rule enforced: no moving toward the overtaker once overlapped",
          "", "Ego: naive (constant-velocity prediction)  vs.  IBR (iterated best response)"])
add_clip("09_B_naive", "videos/03_race_B_naive_28_2.mp4", start=4)
add_clip("10_B_ibr", "videos/03_race_B_ibr_28_2.mp4", start=6, speed=1.5)
add_clip("11_A_naive", "videos/03_race_A_naive_20_0.mp4", start=3, dur=12)
add_clip("12_A_ibr", "videos/03_race_A_ibr_20_0.mp4", start=3, dur=12)
add_card("13_outcomes", 12, "54 runs: IBR cuts incidents from 19/27 to 6/27", [], img="figs/overtake_outcomes.png")
add_card("14_end", 12, "Takeaways",
         ["1. LTV-MPC matches NMPC lap time at ~5x lower compute (>= 50 Hz)",
          "2. A braking terminal set keeps short horizons feasible - at a lap-time price",
          "3. Cost != metric: progress-max MPC camps behind instead of finishing passes",
          "4. Rules of engagement + what agents know about them decide the race",
          "", "Next: learned terminal cost (LMPC), GNE solver, CARLA"])
with open("videos/seg/list.txt", "w") as f:
    f.writelines(f"file '{os.path.basename(s)}'\n" for s in segs)
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", "videos/seg/list.txt",
                "-c", "copy", "videos/draft_cut_silent.mp4"], check=True)
print("done")
