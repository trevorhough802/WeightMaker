"""4K/60 fps YouTube downloads and VP9/AV1 frame extraction."""

import subprocess
import sys
import threading
from pathlib import Path

import pytest

from weightmaker.video import extract
from weightmaker.video.extract import ExtractSettings, extract_frames, find_ffmpeg, video_info


def _fmt(fid, h, fps, vcodec, ext, tbr, hdr=False):
    return dict(format_id=fid, url=f"https://example.invalid/{fid}", ext=ext, height=h, width=h * 16 // 9,
                fps=fps, vcodec=vcodec, acodec="none", tbr=tbr, vbr=tbr, protocol="https",
                dynamic_range="HDR10" if hdr else "SDR")


# Shaped like a real YouTube 4K60 listing: H.264 stops at 1080p, 4K is VP9/AV1 only.
YT_FORMATS = [
    _fmt("137", 1080, 30, "avc1.640028", "mp4", 4000), _fmt("299", 1080, 60, "avc1.64002a", "mp4", 6000),
    _fmt("303", 1080, 60, "vp9", "webm", 5000), _fmt("308", 1440, 60, "vp9", "webm", 12000),
    _fmt("315", 2160, 60, "vp9", "webm", 25000), _fmt("401", 2160, 60, "av01.0.13M.08", "mp4", 20000),
    _fmt("337", 2160, 60, "vp09.02.51.10", "webm", 30000, hdr=True), _fmt("313", 2160, 30, "vp9", "webm", 18000),
    _fmt("398", 720, 60, "av01.0.05M.08", "mp4", 2000), _fmt("136", 720, 30, "avc1.4d401f", "mp4", 1500),
    dict(format_id="18", url="https://example.invalid/18", ext="mp4", height=360, width=640, fps=30,
         vcodec="avc1.42001E", acodec="mp4a.40.2", tbr=500, protocol="https"),
]


@pytest.mark.parametrize("max_h, want", [
    (2160, ("315", 2160, 60)), (0, ("315", 2160, 60)), (1440, ("308", 1440, 60)),
    (1080, ("303", 1080, 60)), (720, ("398", 720, 60)),
])
def test_format_choice_prefers_resolution_and_fps(max_h, want):
    yt_dlp = pytest.importorskip("yt_dlp")
    from weightmaker.video.download import format_selector, format_sort

    opts = {"format": format_selector(max_h), "format_sort": format_sort(max_h), "quiet": True, "simulate": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.process_ie_result(dict(id="x", title="t", formats=[dict(f) for f in YT_FORMATS],
                                          extractor="youtube", extractor_key="Youtube",
                                          webpage_url="https://example.invalid"), download=False)
    assert (info["format_id"], info["height"], info["fps"]) == want


def _encode(ffmpeg: str, path: Path, codec: list[str]) -> None:
    # Moving box for 2 s at 30 fps, so dedupe keeps every sampled frame.
    subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=2",
                    *codec, "-pix_fmt", "yuv420p", str(path)], check=True)


@pytest.mark.parametrize("name, codec", [
    ("vp9.webm", ["-c:v", "libvpx-vp9", "-b:v", "500k"]),
    ("av1.mp4", ["-c:v", "libsvtav1"]),
])
def test_ffmpeg_fallback_matches_opencv(tmp_path, monkeypatch, name, codec):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("no ffmpeg")
    vid = tmp_path / name
    try:
        _encode(ffmpeg, vid, codec)
    except subprocess.CalledProcessError:
        pytest.skip(f"this ffmpeg can't encode {name}")
    settings = ExtractSettings(every_seconds=0.2, start_seconds=0.4, dedupe_threshold=0)

    a = extract_frames(vid, tmp_path / "cv", settings) if extract.opencv_can_decode(vid) else None
    monkeypatch.setattr(extract, "opencv_can_decode", lambda v: False)  # force the ffmpeg path
    b = extract_frames(vid, tmp_path / "ff", settings)
    ff_names = sorted(p.name for p in (tmp_path / "ff").glob("*.jpg"))
    assert b.saved == len(ff_names) == 8  # frames 12, 18, ..., 54
    assert ff_names[0].endswith("_0000012.jpg") and ff_names[-1].endswith("_0000054.jpg")
    if a is not None:
        assert ff_names == sorted(p.name for p in (tmp_path / "cv").glob("*.jpg"))
    info = video_info(vid)
    assert (info["width"], info["height"]) == (320, 180) and info["fps"] == pytest.approx(30)


def test_missing_decoder_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "opencv_can_decode", lambda v: False)
    monkeypatch.setattr(extract, "find_ffmpeg", lambda: None)
    with pytest.raises(IOError, match="VP9/AV1"):
        extract_frames(tmp_path / "x.webm", tmp_path / "o", ExtractSettings())


@pytest.mark.skipif(sys.platform == "win32", reason="fake ffmpeg is a shebang script")
def test_ffmpeg_stderr_flood_does_not_hang(tmp_path):
    """A damaged stream makes ffmpeg log lots of errors. If nobody reads stderr
    the pipe fills, ffmpeg blocks, and extraction hangs forever."""
    fake = tmp_path / "ffmpeg"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "for i in range(20000):\n"
        "    sys.stderr.write('[vp9] corrupt frame %d, concealing errors\\n' % i)\n"
        "sys.stderr.flush()\n"
        "sys.stdout.buffer.write(bytes(8 * 6 * 3 * 5))\n",
        encoding="utf-8")
    fake.chmod(0o755)
    got: list = []
    t = threading.Thread(target=lambda: got.extend(
        extract._ffmpeg_frames(str(fake), tmp_path / "v.webm", 30.0, 8, 6, 0, 10**12, 1, None)), daemon=True)
    t.start()
    t.join(timeout=20)
    assert not t.is_alive(), "frame reader hung on a full stderr pipe"
    assert [i for i, _ in got] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("raw, fps", [(0, 30.0), (None, 30.0), (float("nan"), 30.0), (-1, 30.0),
                                      (90000.0, 30.0), (59.94, 59.94)])
def test_sane_fps(raw, fps):
    assert extract._sane_fps(raw) == pytest.approx(fps)


@pytest.mark.parametrize("raw, n", [(-1, 0), (float("nan"), 0), (None, 0), (120.0, 120)])
def test_sane_frame_count(raw, n):
    # OpenCV returns -1 for streams of unknown length; that must not become an
    # end frame of -1 (which extracted nothing at all).
    assert extract._sane_count(raw) == n


def test_empty_playlist_gives_clear_error(tmp_path, monkeypatch):
    import types

    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download):
            return {"_type": "playlist", "entries": [None, None]}

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    from weightmaker.video.download import download_video

    with pytest.raises(RuntimeError, match="no downloadable videos"):
        download_video("https://example.invalid/list", tmp_path)
