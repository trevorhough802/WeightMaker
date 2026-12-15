"""4K/60 fps YouTube downloads and VP9/AV1 frame extraction."""

import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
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


# --- Rotated phone videos through the ffmpeg path -------------------------------------------

BANNER_ROTATED = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'phone.mp4':
  Duration: 00:00:02.00, start: 0.000000, bitrate: 34 kb/s
  Stream #0:0[0x1](und): Video: hevc (Main) (hvc1 / 0x31637668), yuv420p(tv), 1920x1080, 30 fps, 30 tbr (default)
    Metadata:
      handler_name    : VideoHandler
    Side data:
      displaymatrix: rotation of -90.00 degrees
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 128 kb/s
"""


@pytest.mark.parametrize("tail, want", [
    (["    Side data:", "      displaymatrix: rotation of -90.00 degrees"], 270),
    (["    Metadata:", "      rotate          : 90"], 90),
    (["      displaymatrix: rotation of 180.00 degrees"], 180),
    (["    Metadata:", "      handler_name    : VideoHandler"], 0),
    # A rotation tag on a later stream must not be applied to this one.
    (["  Stream #0:1: Video: h264", "      displaymatrix: rotation of 90.00 degrees"], 0),
])
def test_stream_rotation(tail, want):
    assert extract._stream_rotation(tail) == want


def test_ffmpeg_probe_swaps_size_for_rotated_video(monkeypatch):
    class R:
        stderr = BANNER_ROTATED

    monkeypatch.setattr(extract.subprocess, "run", lambda *a, **k: R())
    info = extract._ffmpeg_probe("ffmpeg", Path("phone.mp4"))
    assert (info["width"], info["height"]) == (1080, 1920)
    assert info["fps"] == 30.0


@pytest.mark.skipif(find_ffmpeg() is None, reason="ffmpeg not available")
def test_ffmpeg_extract_rotated_video_is_not_scrambled(tmp_path, monkeypatch):
    ffmpeg = find_ffmpeg()
    flat = tmp_path / "flat.mp4"
    rot = tmp_path / "rot.mp4"
    subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10",
                    "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(flat)], check=True)
    r = subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-display_rotation", "90", "-i", str(flat),
                        "-c", "copy", str(rot)])
    if r.returncode:
        pytest.skip("this ffmpeg cannot write a rotation tag")
    monkeypatch.setattr(extract, "opencv_can_decode", lambda v: False)  # force the ffmpeg path
    out = tmp_path / "frames"
    stats = extract_frames(rot, out, ExtractSettings(every_seconds=0.5, dedupe_threshold=0, image_format="png"))
    assert stats.saved >= 1
    first = extract.imread_unicode(sorted(out.glob("*.png"))[0])
    assert first.shape[:2] == (320, 180)
    # Reference: the same frame decoded and rotated by ffmpeg itself.
    raw = subprocess.run([ffmpeg, "-loglevel", "error", "-i", str(rot), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "pipe:1"], capture_output=True, check=True).stdout
    ref = np.frombuffer(raw, np.uint8).reshape(320, 180, 3)
    assert float(np.abs(first.astype(int) - ref.astype(int)).mean()) < 2.0

def _write_test_video(path: Path, frames: int = 20) -> None:
    import cv2
    import numpy as np

    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(frames):
        img = np.zeros((48, 64, 3), np.uint8)
        img[:, (i * 3) % 64:] = (i * 12) % 255  # changes every frame, so dedupe keeps it
        vw.write(img)
    vw.release()


def test_reextract_never_overwrites_existing_frames(tmp_path):
    vid = tmp_path / "clip.avi"
    _write_test_video(vid)
    out = tmp_path / "images"
    settings = ExtractSettings(every_seconds=0.5, dedupe_threshold=0)
    first = extract_frames(vid, out, settings)
    assert first.saved > 0 and first.skipped_existing == 0
    marked = sorted(out.iterdir())[0]
    marked.write_bytes(b"labelled original")
    again = extract_frames(vid, out, settings)
    assert again.saved == 0 and again.skipped_existing == first.saved
    assert marked.read_bytes() == b"labelled original"


@pytest.mark.parametrize("raw, want", [(-9223372036854775808, 0), (0, 0), (float("nan"), 0), (1500, 1500)])
def test_sane_frame_count(raw, want):
    assert extract._sane_count(raw) == want


@pytest.mark.parametrize("raw, want", [(0, 30.0), (float("nan"), 30.0), (1000, 30.0), (59.94, 59.94)])
def test_sane_fps(raw, want):
    assert extract._sane_fps(raw) == want


def test_bogus_opencv_frame_count_still_extracts(tmp_path, monkeypatch):
    import cv2

    vid = tmp_path / "clip.avi"
    _write_test_video(vid)
    real_cap = cv2.VideoCapture

    class Cap:  # wraps the real capture; reports a negative frame count like some WebM files
        def __init__(self, *a):
            self._cap = real_cap(*a)

        def get(self, prop):
            return -9223372036854775808 if prop == cv2.CAP_PROP_FRAME_COUNT else self._cap.get(prop)

        def __getattr__(self, name):
            return getattr(self._cap, name)

    monkeypatch.setattr(extract.cv2, "VideoCapture", Cap)
    stats = extract_frames(vid, tmp_path / "images", ExtractSettings(every_seconds=0.5, dedupe_threshold=0))
    assert stats.saved > 0
    assert video_info(vid)["frames"] == 0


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


@pytest.mark.parametrize("raw, needle, update", [
    ("ERROR: [youtube] abc: Private video. Sign in if you've been granted access", "private", False),
    ("ERROR: [youtube] abc: Video unavailable. This video has been removed by the uploader", "unavailable", False),
    ("ERROR: [youtube] abc: Sign in to confirm your age. This video may be inappropriate", "age-restricted", False),
    ("ERROR: [youtube] abc: Sign in to confirm you’re not a bot", "bot check", True),
    ("ERROR: Unsupported URL: https://example.com/", "video link", False),
    ("ERROR: [youtube] abc: Unable to download API page: <urlopen error [Errno 11001] getaddrinfo failed>",
     "internet", False),
    ("ERROR: unable to download video data: HTTP Error 403: Forbidden", "changed something", True),
    ("ERROR: [Errno 28] No space left on device", "disk is full", False),
    ("\x1b[0;31mERROR:\x1b[0m something brand new", "something brand new", True),
])
def test_download_errors_are_explained(raw, needle, update):
    from weightmaker.video.download import explain_download_error

    message, may_help = explain_download_error(raw)
    assert needle in message
    assert may_help is update
    assert "\x1b" not in message and not message.startswith("ERROR")


def _fake_ytdl(monkeypatch, extract):
    import types

    class DownloadError(Exception):
        pass

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download):
            return extract(self, DownloadError)

        def prepare_filename(self, info):
            return self.opts["outtmpl"].replace("%(id)s", info["id"]).replace("%(ext)s", info["ext"])

    utils = types.SimpleNamespace(DownloadError=DownloadError)
    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL, utils=utils))


def test_download_error_becomes_download_failed(tmp_path, monkeypatch):
    def extract(ydl, DownloadError):
        raise DownloadError("ERROR: [youtube] abc: Private video. Sign in if you've been granted access")

    _fake_ytdl(monkeypatch, extract)
    from weightmaker.video.download import DownloadFailed, download_video

    with pytest.raises(DownloadFailed, match="private") as info:
        download_video("https://example.invalid/v", tmp_path)
    assert info.value.update_may_help is False


def test_download_finds_file_when_reported_path_is_wrong(tmp_path, monkeypatch):
    def extract(ydl, DownloadError):
        (tmp_path / "abc.webm").write_bytes(b"x" * 10)
        (tmp_path / "abc.webm.part").write_bytes(b"x" * 100)
        return {"id": "abc", "ext": "mp4", "title": "t", "requested_downloads": [{"filepath": str(tmp_path / "abc.mp4")}]}

    _fake_ytdl(monkeypatch, extract)
    from weightmaker.video.download import download_video

    assert download_video("https://example.invalid/v", tmp_path).path == tmp_path / "abc.webm"


def test_download_missing_file_is_reported(tmp_path, monkeypatch):
    _fake_ytdl(monkeypatch, lambda ydl, E: {"id": "abc", "ext": "mp4", "title": "t"})
    from weightmaker.video.download import DownloadFailed, download_video

    with pytest.raises(DownloadFailed, match="not found"):
        download_video("https://example.invalid/v", tmp_path)
