#!/usr/bin/env python3
"""Real datamosh (I-frame removal + P-frame bloom) with plain ffmpeg, no Avidemux.

Based on a classic Avidemux datamosh tutorial.
Same idea as the tutorial (Avidemux 2.5 + Xvid, I-frame interval huge, B-frames 0, delete the I-frame at the cut,
copy/paste P-frames to extend motion), done on a raw MPEG-4 Part 2 elementary stream:
  1. ffmpeg: concat A + B -> mpeg4 (Xvid-like ASP), GOP = whole clip, 0 B-frames, scene-cut I-frames off, one forced I-frame exactly at the cut, raw .m4v
  2. parse VOPs (start code 00 00 01 B6, 2 bits coding type: 0=I 1=P 2=B), drop every I-VOP after the first,
     optionally repeat the P-VOP at given frames N times ("bloom": pixels keep sliding with that motion)
  3. ffmpeg decodes the broken stream (errors ignored) -> ProRes 422 HQ .mov (or mp4) for AE/Premiere

Usage (ffmpeg on PATH, or set FFMPEG=/path/to/ffmpeg):
  python3 datamosh.py --a clipA.mov --b clipB.mov --out mosh.mov [--fps 30] [--w 1080 --h 1920]
        [--q 3] [--bloom 45:12,80:6] [--keep-cut-i] [--preview [DIV]] [--compare before_after.gif]
  --bloom F:N  repeat the P-frame at input frame F (counted in the concatenated clip) N extra times.
  --preview    fast low-res pass (size / DIV, default 3) to an H.264 *_preview.mp4. Same fps and frame numbers
               as the full pass, so --bloom values tuned on the preview carry over unchanged.
  --compare    also write clean | moshed side by side (.gif or .mp4) to judge the mosh at a glance.
  Tips (tutorial): never delete the first I-frame; mosh works best when B has strong motion; re-encode the result.
"""
import argparse, os, shutil, subprocess, sys, tempfile

FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"   # env FFMPEG overrides PATH lookup

PREVIEW_DIV = 3        # --preview with no value: 1080x1920 -> 360x640
COMPARE_MAX_W = 960    # side-by-side width cap (both halves together)
GIF_MAX_FPS = 15


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-2000:])
        raise SystemExit("ffmpeg failed")


def probe_duration(path):
    r = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            h, m, sec = line.split("Duration:")[1].split(",")[0].strip().split(":")
            return int(h) * 3600 + int(m) * 60 + float(sec)
    raise SystemExit("no duration for " + path)


def split_vops(data):
    """Return (header_bytes, [vop_bytes...]) for an MPEG-4 Part 2 elementary stream."""
    marker = b"\x00\x00\x01\xb6"
    idx = []
    i = data.find(marker)
    while i != -1:
        idx.append(i)
        i = data.find(marker, i + 4)
    if not idx:
        raise SystemExit("no VOPs found (not an mpeg4 ASP stream?)")
    header = data[:idx[0]]
    vops = [data[s:e] for s, e in zip(idx, idx[1:] + [len(data)])]
    return header, vops


def vop_type(v):
    return (v[4] >> 6) & 3  # 0 I, 1 P, 2 B, 3 S


def parse_blooms(spec):
    """'45:12,80:6' -> {45: 12, 80: 6}. Frames >= 0, repeats >= 1; bad tokens exit with a clear message."""
    blooms = {}
    for tok in filter(None, (t.strip() for t in spec.split(","))):
        try:
            f, n = (int(x) for x in tok.split(":"))
        except ValueError:
            raise SystemExit(f"--bloom: '{tok}' is not F:N (frame:repeats), e.g. 45:12")
        if f < 0 or n < 1:
            raise SystemExit(f"--bloom: '{tok}' needs frame >= 0 and repeats >= 1")
        blooms[f] = blooms.get(f, 0) + n
    return blooms


def mosh_vops(vops, types, blooms, keep_cut_i=False):
    """Drop every I-VOP after the first and repeat bloomed P-VOPs.

    Returns (out_vops, cut_frames, bad_blooms): cut_frames = input frame numbers of the dropped I-VOPs,
    bad_blooms = {frame: reason} for --bloom frames that were skipped (past the end, or not a P-frame).
    """
    out, cuts = [], []
    for k, v in enumerate(vops):
        if types[k] == 0 and k > 0 and not keep_cut_i:
            cuts.append(k)
            continue
        out.append(v)
        if k in blooms and types[k] == 1:
            out.extend([v] * blooms[k])
    names = {0: "I", 2: "B", 3: "S"}
    bad = {}
    for f in sorted(blooms):
        if f >= len(vops):
            bad[f] = f"past the end ({len(vops)} frames)"
        elif types[f] != 1:
            bad[f] = f"{names.get(types[f], '?')}-frame, not P"
    return out, cuts, bad


def even(x):
    return max(2, int(round(x / 2.0)) * 2)


def preview_size(w, h, div):
    """Output size of a --preview pass: w/div x h/div, rounded to even numbers (H.264 4:2:0 needs that)."""
    if div <= 1:
        raise SystemExit("--preview needs a divisor > 1 (e.g. 2, 3, 4)")
    return even(w / div), even(h / div)


def preview_path(out):
    """mosh.mov -> mosh_preview.mp4 (previews are always H.264, never overwrite the full-quality file)."""
    return os.path.splitext(out)[0] + "_preview.mp4"


def compare_filter(w, h, fps, gif):
    """filter_complex for clean [0:v] | moshed [1:v] side by side, scaled to fit COMPARE_MAX_W."""
    half = min(w, COMPARE_MAX_W // 2)
    cw, ch = even(half), even(h * half / float(w))
    g = (f"[0:v]scale={cw}:{ch},setsar=1[l];[1:v]scale={cw}:{ch},setsar=1[r];"
         f"[l][r]hstack=inputs=2")   # moshed side runs longer with --bloom; the clean side holds its last frame
    if gif:
        g += (f",fps={min(fps, GIF_MAX_FPS):g},split[a][b];[a]palettegen=stats_mode=diff[p];"
              f"[b][p]paletteuse=dither=bayer:bayer_scale=4")
    return g + "[v]"


def write_stream(path, header, vops):
    with open(path, "wb") as fh:
        fh.write(header)
        for v in vops:
            fh.write(v)


def main():
    ap = argparse.ArgumentParser(description="Real datamosh: drop the I-frame at the A/B cut, bloom P-frames.")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--w", type=int, default=1080)
    ap.add_argument("--h", type=int, default=1920)
    ap.add_argument("--q", type=int, default=3, help="mpeg4 qscale 1..31 (higher = blockier mosh)")
    ap.add_argument("--bloom", default="", help="F:N[,F:N] repeat P-frame at frame F N times")
    ap.add_argument("--keep-cut-i", action="store_true", help="keep I-frames (debug: no mosh)")
    ap.add_argument("--preview", nargs="?", type=float, const=PREVIEW_DIV, default=None, metavar="DIV",
                    help=f"fast low-res pass: size / DIV (default {PREVIEW_DIV}), H.264 to <out>_preview.mp4")
    ap.add_argument("--compare", default="", metavar="FILE",
                    help="also write clean | moshed side by side (.gif or .mp4)")
    a = ap.parse_args()

    blooms = parse_blooms(a.bloom)
    w, h, out = a.w, a.h, a.out
    if a.preview is not None:
        w, h = preview_size(a.w, a.h, a.preview)
        out = preview_path(a.out)
    if a.compare and not a.compare.lower().endswith((".gif", ".mp4")):
        raise SystemExit("--compare must end in .gif or .mp4")

    tmp = tempfile.mkdtemp(prefix="mosh_")
    try:
        durA = probe_duration(a.a)
        raw = os.path.join(tmp, "in.m4v")
        vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},fps={a.fps},setsar=1"
        run([FFMPEG, "-v", "error", "-y", "-i", a.a, "-i", a.b, "-filter_complex",
             f"[0:v]{vf}[x];[1:v]{vf}[y];[x][y]concat=n=2:v=1:a=0[v]", "-map", "[v]",
             "-c:v", "mpeg4", "-vtag", "xvid", "-q:v", str(a.q), "-g", "100000", "-bf", "0",
             "-sc_threshold", "1000000000", "-force_key_frames", f"{durA:.4f}", "-mpv_flags", "+strict_gop",
             "-f", "m4v", raw])

        with open(raw, "rb") as fh:
            header, vops = split_vops(fh.read())
        types = [vop_type(v) for v in vops]
        out_vops, cuts, bad = mosh_vops(vops, types, blooms, a.keep_cut_i)
        moshed = os.path.join(tmp, "mosh.m4v")
        write_stream(moshed, header, out_vops)
        print(f"VOPs {len(vops)} (I={types.count(0)} P={types.count(1)} B={types.count(2)}), dropped I={len(cuts)}, "
              f"out frames {len(out_vops)}")
        if cuts:
            print("cut at frame " + ", ".join(map(str, cuts)) + " (bloom the P-frames right after it)")
        for f, why in bad.items():
            print(f"warning: --bloom {f}:{blooms[f]} skipped, frame {f} is {why}", file=sys.stderr)

        if a.preview is not None:
            enc = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p"]
        elif out.lower().endswith(".mov"):
            enc = ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]
        else:
            enc = ["-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p"]
        run([FFMPEG, "-v", "error", "-y", "-err_detect", "ignore_err", "-fflags", "+genpts", "-r", str(a.fps),
             "-i", moshed, *enc, "-r", str(a.fps), out])
        print(("wrote preview " if a.preview is not None else "wrote ") + f"{out} ({w}x{h})")

        if a.compare:
            gif = a.compare.lower().endswith(".gif")
            run([FFMPEG, "-v", "error", "-y", "-err_detect", "ignore_err", "-fflags", "+genpts",
                 "-r", str(a.fps), "-i", raw, "-r", str(a.fps), "-i", moshed,
                 "-filter_complex", compare_filter(w, h, a.fps, gif), "-map", "[v]",
                 *([] if gif else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]),
                 a.compare])
            print("wrote compare", a.compare, "(left clean, right moshed)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
