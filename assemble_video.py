"""Assemble the silent video cut: LaTeX slides (video/slides.tex) + simulation clips, with short fades.

Requires xelatex, pdftoppm (poppler) and ffmpeg. Run render.py first so videos/*.mp4 exist.
"""
import os, glob, subprocess

SEG = "videos/seg"
os.makedirs(SEG, exist_ok=True)
ENC = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", "30", "-an"]
FADE = 0.3


def run(*a):
    subprocess.run(list(a), check=True)


def build_slides():
    for _ in range(2):  # second pass resolves tikz overlay positions
        subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "slides.tex"], cwd="video",
                       check=True, stdout=subprocess.DEVNULL)
    for f in glob.glob(f"{SEG}/slide-*.png"):
        os.remove(f)
    run("pdftoppm", "-scale-to-x", "1920", "-scale-to-y", "1080", "-png", "video/slides.pdf", f"{SEG}/slide")
    pngs = sorted(glob.glob(f"{SEG}/slide-*.png"))
    if not pngs:
        raise RuntimeError("slide rendering produced no images")
    return pngs


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def fades(d):
    return f"fade=t=in:st=0:d={FADE},fade=t=out:st={max(d - FADE, 0):.3f}:d={FADE}"


def still(png, sec, out):
    run("ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-t", str(sec), "-i", png,
        "-vf", f"scale=1920:1080,format=yuv420p,{fades(sec)}", *ENC, out)


def clip(src, out, start=0.0, dur=None, speed=1.0):
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src} missing - run render.py first")
    d = (dur if dur else duration(src) - start) / speed
    a = ["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-i", src]
    if dur:
        a += ["-t", str(dur)]
    run(*a, "-vf", f"setpts=PTS/{speed},scale=1920:1080,{fades(d)}", *ENC, out)


if __name__ == "__main__":
    S = build_slides()  # 15 slides, see video/slides.tex
    plan = [  # (kind, source, seconds or clip kwargs); total ~4:54, paced for the narration script
        ("s", 0, 8),    # title
        ("s", 1, 14),   # three questions
        ("s", 2, 19),   # model vs plant
        ("s", 3, 21),   # CFTOC
        ("s", 4, 20),   # NMPC vs LTV-MPC
        ("s", 5, 7),    # racing lines
        ("c", "videos/01_ghost_LTV_vs_NMPC.mp4", dict(speed=1.5)),
        ("s", 6, 11),   # computation
        ("s", 7, 9),    # cost vs metric
        ("s", 8, 13),   # terminal set
        ("c", "videos/02_ablation_N12_none.mp4", {}),
        ("c", "videos/02_ablation_N12_strict.mp4", dict(dur=12)),
        ("s", 9, 11),   # ablation figure
        ("s", 10, 17),  # rules of engagement
        ("s", 11, 15),  # naive vs IBR
        ("c", "videos/03_race_B_naive_28_2.mp4", dict(start=2)),
        ("c", "videos/03_race_B_ibr_28_2.mp4", dict(start=6, speed=1.5)),
        ("c", "videos/03_race_A_naive_20_0.mp4", dict(start=3, dur=12)),
        ("c", "videos/03_race_A_ibr_20_0.mp4", dict(start=3, dur=12)),
        ("s", 12, 14),  # outcomes
        ("s", 13, 20),  # takeaways
        ("s", 14, 6),   # thank you
    ]
    if len(S) < 15:
        raise RuntimeError(f"expected 15 slides, got {len(S)}")
    segs = []
    for i, (kind, src, arg) in enumerate(plan):
        out = f"{SEG}/{i:02d}.mp4"
        still(S[src], arg, out) if kind == "s" else clip(src, out, **arg)
        segs.append(out)
    with open(f"{SEG}/list.txt", "w") as f:
        f.writelines(f"file '{os.path.basename(s)}'\n" for s in segs)
    run("ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{SEG}/list.txt",
        "-c", "copy", "videos/C231A_video_draft_cut_silent.mp4")
    print(f"done: {duration('videos/C231A_video_draft_cut_silent.mp4'):.1f} s")
