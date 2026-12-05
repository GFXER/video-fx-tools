import re
import subprocess

import pytest

import datamosh as dm
from conftest import run_tool

M = b"\x00\x00\x01\xb6"


def _vop(kind, payload=b"xx"):
    # VOP header byte: top 2 bits = coding type (0 I, 1 P, 2 B, 3 S)
    return M + bytes([kind << 6]) + payload


def test_split_vops_and_types():
    header = b"\x00\x00\x01\xb0HEADER"
    vops = [_vop(0), _vop(1, b"abc"), _vop(1), _vop(0, b"z"), _vop(2)]
    h, out = dm.split_vops(header + b"".join(vops))
    assert h == header
    assert out == vops
    assert [dm.vop_type(v) for v in out] == [0, 1, 1, 0, 2]


def test_split_vops_rejects_non_mpeg4():
    with pytest.raises(SystemExit):
        dm.split_vops(b"not a video stream")


def test_parse_blooms():
    assert dm.parse_blooms("") == {}
    assert dm.parse_blooms("45:12, 80:6") == {45: 12, 80: 6}
    assert dm.parse_blooms("10:2,10:3") == {10: 5}            # same frame twice adds up
    for bad in ("45", "a:b", "-1:3", "5:0"):
        with pytest.raises(SystemExit):
            dm.parse_blooms(bad)


def test_mosh_vops_drops_cut_and_blooms():
    vops = [_vop(0), _vop(1, b"p1"), _vop(1, b"p2"), _vop(0, b"cut"), _vop(1, b"p4"), _vop(2)]
    types = [dm.vop_type(v) for v in vops]
    out, cuts, bad = dm.mosh_vops(vops, types, {4: 2, 5: 1, 99: 1})
    assert cuts == [3]                                        # first I kept, the cut I dropped
    assert out == [vops[0], vops[1], vops[2], vops[4], vops[4], vops[4], vops[5]]
    assert set(bad) == {5, 99} and "B-frame" in bad[5] and "past the end" in bad[99]
    out, cuts, _ = dm.mosh_vops(vops, types, {}, keep_cut_i=True)
    assert out == vops and cuts == []


def test_preview_size_and_path():
    assert dm.preview_size(1080, 1920, 3) == (360, 640)
    assert dm.preview_size(1920, 1080, 4) == (480, 270)
    w, h = dm.preview_size(1080, 1920, 2.5)
    assert w % 2 == 0 and h % 2 == 0
    with pytest.raises(SystemExit):
        dm.preview_size(1080, 1920, 1)
    assert dm.preview_path("out/mosh.mov") == "out/mosh_preview.mp4"
    assert dm.preview_path("mosh.mp4") == "mosh_preview.mp4"


def test_compare_filter():
    g = dm.compare_filter(1080, 1920, 30, gif=True)
    assert "scale=480:854" in g and "hstack=inputs=2" in g
    assert "fps=15" in g and "palettegen" in g and g.endswith("[v]")
    m = dm.compare_filter(160, 284, 12, gif=False)
    assert "scale=160:284" in m and "palettegen" not in m


def _testclip(ff, path, src):
    subprocess.run([ff, "-v", "error", "-y", "-f", "lavfi", "-i", f"{src}=size=160x284:rate=12:duration=1",
                    "-pix_fmt", "yuv420p", path], check=True)


def _frames(ff, path):
    r = subprocess.run([ff, "-v", "error", "-i", path, "-map", "0:v:0", "-f", "null", "-",
                        "-progress", "pipe:1"], capture_output=True, text=True)
    vals = [l.split("=")[1] for l in r.stdout.splitlines() if l.startswith("frame=")]
    return int(vals[-1]) if vals else 0


def test_end_to_end_mosh(tmp_path, ffmpeg):
    a, b, out = tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "mosh.mp4"
    _testclip(ffmpeg, a, "testsrc2")
    _testclip(ffmpeg, b, "smptebars")
    r = run_tool("datamosh.py", "--a", a, "--b", b, "--out", out, "--fps", 12, "--w", 160, "--h", 284,
                 "--bloom", "14:3", env={"FFMPEG": ffmpeg})
    assert r.returncode == 0, r.stderr
    assert "dropped I=1" in r.stdout                         # the cut I-frame is gone
    assert out.exists() and out.stat().st_size > 0
    # the tool reports VOPs - dropped I + bloom repeats; the final encode must keep every one of them
    m = re.search(r"VOPs (\d+) .*dropped I=(\d+), out frames (\d+)", r.stdout)
    assert m, r.stdout
    vops, dropped, n_out = map(int, m.groups())
    assert n_out == vops - dropped + 3                        # --bloom 14:3 repeats one P-frame 3 times
    assert abs(_frames(ffmpeg, str(out)) - n_out) <= 1


def test_preview_and_compare(tmp_path, ffmpeg):
    a, b, out = tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "mosh.mov"
    cmp_gif = tmp_path / "ab.gif"
    _testclip(ffmpeg, a, "testsrc2")
    _testclip(ffmpeg, b, "smptebars")
    r = run_tool("datamosh.py", "--a", a, "--b", b, "--out", out, "--fps", 12, "--w", 320, "--h", 568,
                 "--preview", "--bloom", "14:2,0:1", "--compare", cmp_gif, env={"FFMPEG": ffmpeg})
    assert r.returncode == 0, r.stderr
    prev = tmp_path / "mosh_preview.mp4"
    assert prev.exists() and not out.exists()                 # preview never writes the full-quality file
    assert "(106x190)" in r.stdout                            # 320x568 / 3, even sizes
    assert re.search(r"cut at frame \d+", r.stdout)
    assert "--bloom 0:1 skipped" in r.stderr                  # frame 0 is the I-frame
    assert cmp_gif.exists() and cmp_gif.stat().st_size > 0
