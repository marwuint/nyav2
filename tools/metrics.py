#!/usr/bin/env python3
"""Per-frame quality metrics for `tools/bench.py`: backends, availability and pooling.

    tools/metrics.py status
    tools/metrics.py score METRIC REFERENCE.y4m DISTORTED.y4m [--backend NAME] [--frames N]
    tools/metrics.py validate [--frames-dir DIR]

`status` lists every backend and why one is missing. `score` prints one value per frame.
`validate` compares the SSIMULACRA2 and Butteraugli backends against the libjxl reference
tools on distorted frames. Docs/architecture.md summarises that comparison.

Metrics (the key is the name in a bench result):

    ssimulacra2        higher is better, mean of the per-frame scores
    butteraugli_3norm  lower is better, mean of the per-frame 3-norms (`butteraugli_max` too)
    xpsnr              higher is better, (4 Y + U + V) / 6 dB of the pooled XPSNR planes
    xpsnr_source       same pooling, with source activity at the source frame rate
    vmaf               higher is better, mean of the per-frame scores (model vmaf_v0.6.1)
    vmaf_neg           higher is better, mean of the per-frame scores (model vmaf_v0.6.1neg, the
                       "no enhancement gain" model); `vmaf` and `vmaf_neg` share one `vmaf` run
    cvvdp              higher is better, ColorVideoVDP in JOD units (0 to 10) on the GPU through
                       Vship, for the `standard_fhd` display (see CVVDP_DISPLAY)

CVVDP is temporal. One handler sees every picture in order, and the value it returns at picture N
is the score of the sequence from picture 0 to N (Vship's doc/CVVDP.md: "only the last score
should be used"; Vship_ComputeCVVDP: "ideally ... only at the very last frame submitted you take
the score"). So the per-frame list of `cvvdp` is a running score and the clip value is its last
entry, not a mean (`CUMULATIVE`, `pool`). The frame rate comes from the Y4M header of the source.

Every backend gets the YUV samples of the Y4M files at their own bit depth, except `fssimu2`,
which converts them to 8 bit first (see Docs/architecture.md). The colour assumptions are those
of an untagged Y4M: BT.709 matrix, limited range, left-sited chroma, and a decoded picture that
is read as sRGB by the metrics that need a transfer function.

The reference tools live under `AV2_REF_TOOLS` (default `~/git/av2-ref/tools`), one directory
per tool, built as the commands in Docs/architecture.md say.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

TOOLS = Path(os.environ.get("AV2_REF_TOOLS", Path.home() / "git/av2-ref/tools"))
VSHIP_LIBRARY = TOOLS / "vship/libvship.so"
LIBJXL_TOOLS = TOOLS / "libjxl/build/tools"
FSSIMU2 = TOOLS / "fssimu2/zig-out/bin/fssimu2"
VMAF = TOOLS / "vmaf/build/tools/vmaf"

# The pooled values bench.py uses as BD-rate axes: the metric whose backend produces it (empty
# for the two that ffmpeg computes in bench.py) and whether a higher value is better.
AXES = {
    "psnr_y": ("", True),
    "ssim_y_db": ("", True),
    "vmaf": ("vmaf", True),
    "vmaf_neg": ("vmaf_neg", True),
    "cvvdp": ("cvvdp", True),
    "ssimulacra2": ("ssimulacra2", True),
    "butteraugli_3norm": ("butteraugli", False),
    "xpsnr": ("xpsnr", True),
    "xpsnr_source": ("xpsnr_source", True),
}

# Backend to use for a metric when `--backend` does not say. Speed comes first: Vship on the GPU
# is 19 to 40 times faster than libjxl's reference tools and scores slightly lower (see
# Docs/architecture.md), which cancels in a BD-rate as long as both sides use the same backend.
DEFAULT_BACKENDS = {
    "ssimulacra2": "vship-vulkan",
    "butteraugli": "vship-vulkan",
    "cvvdp": "vship-vulkan",
}

# Metrics whose per-frame value is the score of the sequence so far: the clip value is the last.
CUMULATIVE = frozenset({"cvvdp"})

# The most processes that use the GPU at once, on the whole machine: every process that runs a
# GPU backend takes one of this many slots first (`gpu_slot`). Vship hangs when about eleven
# processes share the GPU, so benchmark jobs queue here instead. `AV2_GPU_JOBS` overrides it.
GPU_JOBS = int(os.environ.get("AV2_GPU_JOBS", "4"))
GPU_LOCK_DIRECTORY = Path(
    os.environ.get("XDG_RUNTIME_DIR", tempfile.gettempdir()), f"nyav2-gpu-{os.getuid()}"
)
# One device probe may take this long, and is tried this often, before the backend is skipped.
GPU_PROBE_SECONDS = 60
GPU_PROBE_ATTEMPTS = 3
# Tries at creating a metric handler on the GPU.
GPU_INIT_ATTEMPTS = 4

# The viewing condition of an SDR display, in nits; libjxl's butteraugli uses the same.
BUTTERAUGLI_INTENSITY = 80.0

# CVVDP's display model: Vship's `standard_fhd`, which is also the default of its FFVship front
# end (doc/FFVship.md, `--displayModel`): a 24-inch 1920x1080 monitor, 200 cd/m^2 peak, contrast
# 1000, 250 lux ambient light, seen from 0.6 m (2 x display height). The picture is not resized
# to the display (FFVship's `--resizeToDisplay` is off by default); Vship applies the display's
# pixels per degree to the source size, so 4K clips are judged as larger than the screen.
CVVDP_DISPLAY = "standard_fhd"
CVVDP_RESIZE_TO_DISPLAY = False


# ---- Y4M input -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Y4m:
    path: Path
    width: int
    height: int
    bit_depth: int
    subsampling: tuple[int, int]  # log2 of the chroma reduction in x and y
    header_size: int
    fps: float = 0.0  # 0 when the header has no usable frame rate

    @property
    def chroma_size(self) -> tuple[int, int]:
        sub_x, sub_y = self.subsampling
        return (self.width + (1 << sub_x) - 1) >> sub_x, (self.height + (1 << sub_y) - 1) >> sub_y

    @property
    def bytes_per_sample(self) -> int:
        return 1 if self.bit_depth == 8 else 2

    @property
    def plane_bytes(self) -> tuple[int, int, int]:
        chroma_w, chroma_h = self.chroma_size
        luma = self.width * self.height * self.bytes_per_sample
        chroma = chroma_w * chroma_h * self.bytes_per_sample
        return luma, chroma, chroma

    @property
    def line_bytes(self) -> tuple[int, int, int]:
        chroma_w, _ = self.chroma_size
        return (
            self.width * self.bytes_per_sample,
            chroma_w * self.bytes_per_sample,
            chroma_w * self.bytes_per_sample,
        )

    def frames(self, count: int) -> Iterator[tuple[bytes, bytes, bytes]]:
        """The first `count` pictures as three planes of little-endian samples."""
        sizes = self.plane_bytes
        with open(self.path, "rb") as f:
            f.seek(self.header_size)
            for _ in range(count):
                if not f.readline().startswith(b"FRAME"):
                    raise ValueError(f"{self.path}: fewer than {count} frames")
                planes = tuple(f.read(size) for size in sizes)
                if any(len(p) != s for p, s in zip(planes, sizes)):
                    raise ValueError(f"{self.path}: truncated frame")
                yield planes  # type: ignore[misc]


def read_y4m(path: Path) -> Y4m:
    with open(path, "rb") as f:
        header = f.readline()
    fields = header.decode("ascii").split()
    if fields[0] != "YUV4MPEG2":
        raise ValueError(f"{path} is not a Y4M file")
    width = int(next(f[1:] for f in fields if f[0] == "W"))
    height = int(next(f[1:] for f in fields if f[0] == "H"))
    colour = next((f[1:] for f in fields if f[0] == "C"), "420")
    match = re.fullmatch(r"(420|422|444)(?:p(\d+))?(?:jpeg|mpeg2|paldv)?", colour)
    if not match:
        raise ValueError(f"{path}: unsupported colour space C{colour}")
    sub = {"420": (1, 1), "422": (1, 0), "444": (0, 0)}[match[1]]
    rate = next((f[1:] for f in fields if f[0] == "F"), "0:0")
    numerator, _, denominator = rate.partition(":")
    fps = int(numerator) / int(denominator) if int(denominator or 0) else 0.0
    return Y4m(path, width, height, int(match[2] or 8), sub, len(header), fps)


def check_pair(source: Y4m, decoded: Y4m, frames: int) -> None:
    if (source.width, source.height) != (decoded.width, decoded.height):
        raise ValueError("the two files differ in size")
    if source.bit_depth != decoded.bit_depth or source.subsampling != decoded.subsampling:
        raise ValueError("the two files differ in sample format")
    for y4m in (source, decoded):
        planes = sum(y4m.plane_bytes) + len(b"FRAME\n")
        if (y4m.path.stat().st_size - y4m.header_size) // planes < frames:
            raise ValueError(f"{y4m.path} has fewer than {frames} frames")


# ---- Backends ------------------------------------------------------------------------------


@dataclass
class Result:
    """Per-frame values, keyed by metric name, and the seconds the backend spent on them."""

    frames: dict[str, list[float]]
    seconds: float
    prepare_seconds: float = 0.0  # conversion done before the metric tool starts
    pooled: dict[str, float] | None = None  # the tool's own clip values, where it has them


class Backend:
    metric = ""
    name = ""

    @property
    def groups(self) -> tuple[str, ...]:
        """The metric groups this backend scores; a bench result records its name for each."""
        return (self.metric,)

    def problem(self) -> str | None:
        """Why this backend cannot run here, or None."""
        raise NotImplementedError

    def run(self, source: Path, decoded: Path, frames: int) -> Result:
        raise NotImplementedError


def tool_problem(path: Path, hint: str) -> str | None:
    return None if path.exists() else f"{path} is missing ({hint})"


# Alignment fix shared with the PSNR and SSIM graph in bench.py: ffmpeg pairs pictures by
# timestamp, so both inputs get one frame rate, are cut to `frames` pictures and numbered
# from zero.
def aligned(label: str, frames: int) -> str:
    return f"[{label}]trim=end_frame={frames},setpts=N"


def run_ffmpeg(arguments: list[str]) -> str:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", *arguments],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr[-2000:]}")
    return result.stderr


class XpsnrFfmpeg(Backend):
    metric = "xpsnr"
    name = "ffmpeg"

    def problem(self) -> str | None:
        if not shutil.which("ffmpeg"):
            return "no `ffmpeg` on PATH"
        filters = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, check=False
        ).stdout
        return None if " xpsnr " in filters else "this ffmpeg has no `xpsnr` filter"

    def run(self, source: Path, decoded: Path, frames: int) -> Result:
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as work:
            stats = Path(work) / "xpsnr.log"
            # vf_xpsnr computes activity from its first input ("main"). Keep historical
            # reconstruction weights and the 25 Hz time base on their original axis.
            first, second, rate = self.inputs(source, decoded)
            graph = f"{aligned('0:v', frames)}[a];{aligned('1:v', frames)}[b];[a][b]xpsnr=f={stats}"
            run_ffmpeg(["-r", rate, "-i", str(first), "-r", rate, "-i", str(second)]
                       + ["-filter_complex", graph, "-f", "null", "-"])
            log = stats.read_text()
        rows = re.findall(
            r"n:\s*\d+\s+XPSNR y:\s*(\S+)\s+XPSNR u:\s*(\S+)\s+XPSNR v:\s*(\S+)", log
        )
        average = re.search(
            r"XPSNR average, \d+ frames\s+y:\s*(\S+)\s+u:\s*(\S+)\s+v:\s*(\S+)", log
        )
        if len(rows) != frames or not average:
            raise RuntimeError(f"xpsnr wrote {len(rows)} frames, expected {frames}")
        planes = {p: [float(row[i]) for row in rows] for i, p in enumerate("yuv")}
        # The filter weights a picture's error by its own activity, so the clip value is its
        # average line, not a mean of the per-frame decibels.
        y, u, v = map(float, average.groups())
        clip = {f"{self.metric}_{p}": value for p, value in zip("yuv", (y, u, v))}
        clip[self.metric] = (4 * y + u + v) / 6
        frames_by_plane = {f"{self.metric}_{p}": v for p, v in planes.items()}
        return Result(frames_by_plane, time.monotonic() - start, pooled=clip)

    def inputs(self, source: Path, decoded: Path) -> tuple[Path, Path, str]:
        return decoded, source, "25"


class XpsnrSourceFfmpeg(XpsnrFfmpeg):
    metric = "xpsnr_source"

    def inputs(self, source: Path, decoded: Path) -> tuple[Path, Path, str]:
        return source, decoded, str(read_y4m(source).fps or 25)


class VmafCli(Backend):
    """libvmaf's command line. One run scores every model in `models`, each under its own name."""

    metric = "vmaf"
    name = "libvmaf"
    # Result name to built-in model version.
    models = {"vmaf": "vmaf_v0.6.1"}

    def __init__(self, models: dict[str, str] | None = None) -> None:
        if models is not None:
            self.models = models

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(self.models)

    def binary(self) -> str | None:
        return str(VMAF) if VMAF.exists() else shutil.which("vmaf")

    def problem(self) -> str | None:
        return None if self.binary() else f"no `vmaf` on PATH and {VMAF} is missing"

    def run(self, source: Path, decoded: Path, frames: int) -> Result:
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as work:
            report = Path(work) / "vmaf.json"
            command = [self.binary(), "--reference", str(source), "--distorted", str(decoded)]
            command += ["--frame_cnt", str(frames)]
            for name, version in self.models.items():
                command += ["--model", f"version={version}:name={name}"]
            command += ["--threads", "1", "--json", "--output", str(report), "--quiet"]
            subprocess.run(command, check=True, capture_output=True)
            data = json.loads(report.read_text())["frames"]
        values = {name: [float(frame["metrics"][name]) for frame in data] for name in self.models}
        for name, scores in values.items():
            if len(scores) != frames:
                raise RuntimeError(f"vmaf scored {len(scores)} frames of {name}, expected {frames}")
        return Result(values, time.monotonic() - start)


class VmafNegCli(VmafCli):
    """VMAF-NEG alone, for a run that does not ask for plain VMAF."""

    metric = "vmaf_neg"
    models = {"vmaf_neg": "vmaf_v0.6.1neg"}


def merge_vmaf(backends: list[Backend]) -> list[Backend]:
    """One `vmaf` run for VMAF and VMAF-NEG together, in the place of the first of them."""
    found = [b for b in backends if isinstance(b, VmafCli)]
    if len(found) < 2:
        return backends
    merged = VmafCli({name: v for b in found for name, v in b.models.items()})
    return [merged if b is found[0] else b for b in backends if b not in found[1:]]


# ---- Vship through its C API ---------------------------------------------------------------


class _Colorspace(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int64),
        ("height", ctypes.c_int64),
        ("target_width", ctypes.c_int64),
        ("target_height", ctypes.c_int64),
        ("sample", ctypes.c_int),
        ("range", ctypes.c_int),
        ("subsampling_w", ctypes.c_int),
        ("subsampling_h", ctypes.c_int),
        ("chroma_location", ctypes.c_int),
        ("color_family", ctypes.c_int),
        ("matrix", ctypes.c_int),
        ("transfer", ctypes.c_int),
        ("primaries", ctypes.c_int),
        ("crop_top", ctypes.c_int),
        ("crop_bottom", ctypes.c_int),
        ("crop_left", ctypes.c_int),
        ("crop_right", ctypes.c_int),
    ]


class _InitSsimulacra2(ctypes.Structure):
    _fields_ = [
        ("struct_type", ctypes.c_int),
        ("source", _Colorspace),
        ("distorted", _Colorspace),
        ("gpu_id", ctypes.c_int),
    ]


class _InitButteraugli(ctypes.Structure):
    _fields_ = [
        ("struct_type", ctypes.c_int),
        ("source", _Colorspace),
        ("distorted", _Colorspace),
        ("qnorm", ctypes.c_int),
        ("intensity", ctypes.c_float),
        ("gpu_id", ctypes.c_int),
    ]


class _InitCvvdp(ctypes.Structure):
    _fields_ = [
        ("struct_type", ctypes.c_int),
        ("source", _Colorspace),
        ("distorted", _Colorspace),
        ("fps", ctypes.c_float),
        ("resize_to_display", ctypes.c_bool),
        ("model_key", ctypes.c_char_p),
        ("model_config_json", ctypes.c_char_p),
        ("gpu_id", ctypes.c_int),
    ]


class _ScoreSsimulacra2(ctypes.Structure):
    _fields_ = [("struct_type", ctypes.c_int), ("score", ctypes.c_double)]


class _ScoreButteraugli(ctypes.Structure):
    _fields_ = [
        ("struct_type", ctypes.c_int),
        ("norm_q", ctypes.c_double),
        ("norm3", ctypes.c_double),
        ("norm_inf", ctypes.c_double),
        ("distortion_map", ctypes.c_void_p),
        ("distortion_stride", ctypes.c_int64),
    ]


class _ScoreCvvdp(ctypes.Structure):
    _fields_ = [
        ("struct_type", ctypes.c_int),
        ("score", ctypes.c_double),
        ("distortion_map", ctypes.c_void_p),
        ("distortion_stride", ctypes.c_int64),
    ]


class _DeviceInfo(ctypes.Structure):
    # name, VRAM, integrated, multiprocessor count, warp size, then the Vulkan feature matrix.
    _fields_ = [
        ("name", ctypes.c_char * 256),
        ("vram", ctypes.c_uint64),
        ("integrated", ctypes.c_int),
        ("multiprocessors", ctypes.c_int),
        ("warp_size", ctypes.c_int),
        ("features", ctypes.c_bool * 64),
    ]


VSHIP_INIT_SSIMULACRA2 = 1
VSHIP_INIT_BUTTERAUGLI = 2
VSHIP_INIT_CVVDP = 3
VSHIP_SCORE_SSIMULACRA2 = 4
VSHIP_SCORE_BUTTERAUGLI = 5
VSHIP_SCORE_CVVDP = 6
VSHIP_SAMPLE = {8: 2, 9: 3, 10: 5, 12: 7, 14: 9, 16: 11}
VSHIP_BT709 = 1
VSHIP_SRGB = 13
VSHIP_LIMITED = 0
VSHIP_CHROMA_LEFT = 0


def vship_colorspace(y4m: Y4m) -> _Colorspace:
    """Limited-range BT.709 YUV with left-sited chroma, decoded as sRGB, at the file's depth."""
    if y4m.bit_depth not in VSHIP_SAMPLE:
        raise ValueError(f"vship has no {y4m.bit_depth}-bit sample type")
    return _Colorspace(
        width=y4m.width,
        height=y4m.height,
        target_width=-1,
        target_height=-1,
        sample=VSHIP_SAMPLE[y4m.bit_depth],
        range=VSHIP_LIMITED,
        subsampling_w=y4m.subsampling[0],
        subsampling_h=y4m.subsampling[1],
        chroma_location=VSHIP_CHROMA_LEFT,
        color_family=0,
        matrix=VSHIP_BT709,
        transfer=VSHIP_SRGB,
        primaries=VSHIP_BT709,
    )


@contextlib.contextmanager
def gpu_slot() -> Iterator[int]:
    """Holds one of the machine's `GPU_JOBS` GPU slots; waits while all are taken.

    A slot is an exclusive `flock` on a file, so the kernel frees it when its process ends,
    however it ends. A process that already holds a slot gets it again without waiting.
    """
    if gpu_slot.held is not None:
        yield gpu_slot.held
        return
    GPU_LOCK_DIRECTORY.mkdir(mode=0o700, exist_ok=True)
    files = [open(GPU_LOCK_DIRECTORY / f"slot{i}", "w") for i in range(max(1, GPU_JOBS))]
    try:
        while True:
            for index, file in enumerate(files):
                try:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                gpu_slot.held = index
                try:
                    yield index
                finally:
                    gpu_slot.held = None
                return
            time.sleep(0.05)
    finally:
        for file in files:
            file.close()


gpu_slot.held = None

# What `VshipBackend.run` runs in its child: the backend class, the device ("" to pick one),
# the two files and the picture count; it prints the per-frame values and the seconds.
VSHIP_CHILD = (
    "import json, sys; sys.path.insert(0, sys.argv[1]); import metrics; "
    "backend = getattr(metrics, sys.argv[2])(int(sys.argv[3]) if sys.argv[3] else None); "
    "result = backend.run_files(metrics.Path(sys.argv[4]), metrics.Path(sys.argv[5]), "
    "int(sys.argv[6])); print(json.dumps([result.frames, result.seconds]))"
)


class VshipLibrary:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        self.lib.Vship_InitHandler.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib.Vship_FreeHandler.argtypes = [ctypes.c_void_p]
        self.lib.Vship_ComputeHandler.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]

    def check(self, code: int) -> None:
        if code != 0:
            message = ctypes.create_string_buffer(1024)
            self.lib.Vship_GetDetailedLastError(message, 1024)
            raise RuntimeError(f"vship error {code}: {message.value.decode(errors='replace')}")

    def devices(self) -> list[tuple[int, str, bool]]:
        count = ctypes.c_int()
        self.check(self.lib.Vship_GetDeviceCount(ctypes.byref(count)))
        found = []
        for index in range(count.value):
            info = _DeviceInfo()
            self.check(self.lib.Vship_GetDeviceInfo(ctypes.byref(info), index))
            found.append((index, info.name.decode(), bool(info.integrated)))
        return found

    def pick_device(self) -> int:
        """`VSHIP_GPU` if set, else the first discrete GPU that passes vship's own check."""
        if "VSHIP_GPU" in os.environ:
            return int(os.environ["VSHIP_GPU"])
        for index, _name, integrated in sorted(self.devices(), key=lambda d: d[2]):
            if self.lib.Vship_GPUFullCheck(index) == 0:
                return index
        raise RuntimeError("no GPU passes Vship_GPUFullCheck")

    def compute(
        self,
        handler: ctypes.c_void_p,
        score: ctypes.Structure,
        source: tuple[bytes, bytes, bytes],
        decoded: tuple[bytes, bytes, bytes],
        strides: tuple[int, int, int],
    ) -> None:
        pointers = []
        for planes in (source, decoded):
            array = (ctypes.c_void_p * 3)()
            for i, plane in enumerate(planes):
                array[i] = ctypes.cast(ctypes.c_char_p(plane), ctypes.c_void_p).value
            pointers.append(array)
        stride = (ctypes.c_int64 * 3)(*strides)
        self.check(
            self.lib.Vship_ComputeHandler(
                handler, ctypes.byref(score), pointers[0], pointers[1], stride, stride
            )
        )


class VshipBackend(Backend):
    name = "vship-vulkan"

    fps = 0.0  # of the pictures; `run_files` takes it from the source, for the temporal metrics

    def __init__(self, gpu: int | None = None) -> None:
        self.gpu = gpu

    def problem(self) -> str | None:
        missing = tool_problem(VSHIP_LIBRARY, "make build BACKEND=Vulkan in the vship directory")
        if missing:
            return missing
        if self.gpu is not None:
            return None
        # The probe runs in a child with a time limit: a Vulkan driver that stalls in its
        # setup (seen once) then costs a retry instead of hanging the caller. The
        # device it picks is kept, so scoring does not probe again.
        probe = (
            "import sys; sys.path.insert(0, sys.argv[1]); import metrics; "
            "print(metrics.VshipLibrary(metrics.VSHIP_LIBRARY).pick_device())"
        )
        command = [sys.executable, "-c", probe, str(Path(__file__).resolve().parent)]
        error = "no attempt"
        with gpu_slot():
            for _ in range(GPU_PROBE_ATTEMPTS):
                try:
                    done = subprocess.run(
                        command, capture_output=True, text=True, timeout=GPU_PROBE_SECONDS
                    )
                except subprocess.TimeoutExpired:
                    error = f"the device probe did not return in {GPU_PROBE_SECONDS} s"
                    continue
                if done.returncode == 0 and done.stdout.strip().isdigit():
                    self.gpu = int(done.stdout.strip())
                    return None
                error = (done.stderr.strip().splitlines() or ["the device probe failed"])[-1]
        return f"vship cannot start: {error}"

    def run(self, source: Path, decoded: Path, frames: int) -> Result:
        """Scores the files in a child process, which holds the GPU only while it scores.

        The Vulkan driver keeps a device context of about 150 MB for the life of a process
        that scored once, also after its handlers are freed, and the card refuses a new
        device when about twelve processes hold one. The workers of a batch live for hours,
        so scoring in them would leave one context per worker."""
        command = [
            sys.executable,
            "-c",
            VSHIP_CHILD,
            str(Path(__file__).resolve().parent),
            type(self).__name__,
            "" if self.gpu is None else str(self.gpu),
            str(source),
            str(decoded),
            str(frames),
        ]
        with gpu_slot():
            done = subprocess.run(command, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            error = (done.stderr.strip().splitlines() or ["no message"])[-1]
            raise RuntimeError(f"vship scoring failed: {error}")
        values, seconds = json.loads(done.stdout)
        return Result(values, seconds)

    def run_files(self, source: Path, decoded: Path, frames: int) -> Result:
        """Scores the files in this process, which must hold a GPU slot or be the child of one
        that does."""
        reference, distorted = read_y4m(source), read_y4m(decoded)
        check_pair(reference, distorted, frames)
        self.fps = reference.fps
        return self.run_in_slot(
            VshipLibrary(VSHIP_LIBRARY),
            vship_colorspace(reference),
            vship_colorspace(distorted),
            reference.line_bytes,
            zip(reference.frames(frames), distorted.frames(frames)),
        )

    def run_planes(
        self,
        source: _Colorspace,
        decoded: _Colorspace,
        strides: tuple[int, int, int],
        pairs: Iterator[tuple[tuple[bytes, bytes, bytes], tuple[bytes, bytes, bytes]]],
    ) -> Result:
        """Scores picture pairs given as planes; the seconds include the handler setup but not
        the wait for a GPU slot."""
        library = VshipLibrary(VSHIP_LIBRARY)
        with gpu_slot():
            return self.run_in_slot(library, source, decoded, strides, pairs)

    def run_in_slot(
        self,
        library: VshipLibrary,
        source: _Colorspace,
        decoded: _Colorspace,
        strides: tuple[int, int, int],
        pairs: Iterator[tuple[tuple[bytes, bytes, bytes], tuple[bytes, bytes, bytes]]],
    ) -> Result:
        start = time.monotonic()
        gpu = library.pick_device() if self.gpu is None else self.gpu
        jobs = []
        try:
            for init, score in self.init_structs(source, decoded, gpu):
                handler = ctypes.c_void_p()
                # Creating the device can fail while other processes hold the GPU's memory;
                # it is tried again before the point is given up.
                for attempt in range(GPU_INIT_ATTEMPTS):
                    created = library.lib.Vship_InitHandler(
                        ctypes.byref(handler), ctypes.byref(init)
                    )
                    if created == 0 or attempt == GPU_INIT_ATTEMPTS - 1:
                        break
                    time.sleep(2.0 * (attempt + 1))
                library.check(created)
                jobs.append((handler, score))
            values: dict[str, list[float]] = {}
            for left, right in pairs:
                for handler, score in jobs:
                    library.compute(handler, score, left, right, strides)
                for key, value in self.read([score for _, score in jobs]).items():
                    values.setdefault(key, []).append(value)
        finally:
            for handler, _ in jobs:
                library.lib.Vship_FreeHandler(handler)
        return Result(values, time.monotonic() - start)

    def init_structs(
        self, source: _Colorspace, decoded: _Colorspace, gpu: int
    ) -> list[tuple[ctypes.Structure, ctypes.Structure]]:
        """One (init, score) pair per handler; a picture is scored by each in turn."""
        raise NotImplementedError

    def read(self, scores: list[ctypes.Structure]) -> dict[str, float]:
        raise NotImplementedError


class Ssimulacra2Vship(VshipBackend):
    metric = "ssimulacra2"

    def init_structs(self, source: _Colorspace, decoded: _Colorspace, gpu: int):
        init = _InitSsimulacra2(VSHIP_INIT_SSIMULACRA2, source, decoded, gpu)
        return [(init, _ScoreSsimulacra2(VSHIP_SCORE_SSIMULACRA2, 0.0))]

    def read(self, scores: list[ctypes.Structure]) -> dict[str, float]:
        return {"ssimulacra2": scores[0].score}  # type: ignore[attr-defined]


class ButteraugliVship(VshipBackend):
    """Butteraugli with libjxl's 3-norm, which is the mean of the 3-, 6- and 12-norm.

    Vship returns one p-norm per handler, so three handlers score each picture.
    """

    metric = "butteraugli"
    norms = (3, 6, 12)

    def init_structs(self, source: _Colorspace, decoded: _Colorspace, gpu: int):
        return [
            (
                _InitButteraugli(
                    VSHIP_INIT_BUTTERAUGLI, source, decoded, norm, BUTTERAUGLI_INTENSITY, gpu
                ),
                _ScoreButteraugli(VSHIP_SCORE_BUTTERAUGLI, 0.0, 0.0, 0.0, None, 0),
            )
            for norm in self.norms
        ]

    def read(self, scores: list[ctypes.Structure]) -> dict[str, float]:
        norms = [score.norm_q for score in scores]  # type: ignore[attr-defined]
        return {
            "butteraugli_3norm": sum(norms) / len(norms),
            "butteraugli_max": scores[0].norm_inf,  # type: ignore[attr-defined]
        }


class CvvdpVship(VshipBackend):
    """ColorVideoVDP; the per-frame values are running scores (see `CUMULATIVE`).

    The handler keeps the temporal filter history and the score accumulation, so it must see
    the pictures in order and be the only one for the clip.
    """

    metric = "cvvdp"

    def init_structs(self, source: _Colorspace, decoded: _Colorspace, gpu: int):
        if not 0 < self.fps <= 1000:
            raise ValueError("CVVDP needs the frame rate of the source from its Y4M header")
        init = _InitCvvdp(
            VSHIP_INIT_CVVDP,
            source,
            decoded,
            self.fps,
            CVVDP_RESIZE_TO_DISPLAY,
            CVVDP_DISPLAY.encode(),
            None,
            gpu,
        )
        return [(init, _ScoreCvvdp(VSHIP_SCORE_CVVDP, 0.0, None, 0))]

    def read(self, scores: list[ctypes.Structure]) -> dict[str, float]:
        return {"cvvdp": scores[0].score}  # type: ignore[attr-defined]


# ---- libjxl reference tools, one PNG pair per frame ----------------------------------------

RGB_CONVERSION = (
    "scale=in_range=limited:out_range=full:in_color_matrix=bt709:out_color_matrix=bt709"
    ":flags=accurate_rnd+full_chroma_int"
)


def write_pngs(y4m: Path, frames: int, directory: Path) -> float:
    """16-bit RGB PNGs of the first `frames` pictures; returns the seconds ffmpeg took."""
    start = time.monotonic()
    run_ffmpeg(
        ["-i", str(y4m), "-vf", f"trim=end_frame={frames},{RGB_CONVERSION}", "-pix_fmt", "rgb48be"]
        + ["-start_number", "0", str(directory / "%04d.png")]
    )
    return time.monotonic() - start


class LibjxlBackend(Backend):
    name = "libjxl"
    program = ""

    def problem(self) -> str | None:
        if not shutil.which("ffmpeg"):
            return "no `ffmpeg` on PATH to write the PNG frames"
        return tool_problem(
            LIBJXL_TOOLS / self.program, f"ninja -C build {self.program} in the libjxl directory"
        )

    def command(self, reference: Path, distorted: Path) -> list[str]:
        raise NotImplementedError

    def parse(self, output: str) -> dict[str, float]:
        raise NotImplementedError

    def run(self, source: Path, decoded: Path, frames: int) -> Result:
        reference, distorted = read_y4m(source), read_y4m(decoded)
        check_pair(reference, distorted, frames)
        values: dict[str, list[float]] = {}
        seconds = 0.0
        with tempfile.TemporaryDirectory() as work:
            left, right = Path(work) / "reference", Path(work) / "distorted"
            left.mkdir()
            right.mkdir()
            prepare = write_pngs(source, frames, left) + write_pngs(decoded, frames, right)
            for index in range(frames):
                start = time.monotonic()
                output = subprocess.run(
                    self.command(left / f"{index:04d}.png", right / f"{index:04d}.png"),
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
                seconds += time.monotonic() - start
                for key, value in self.parse(output).items():
                    values.setdefault(key, []).append(value)
        return Result(values, seconds, prepare)


class Ssimulacra2Libjxl(LibjxlBackend):
    metric = "ssimulacra2"
    program = "ssimulacra2"

    def command(self, reference: Path, distorted: Path) -> list[str]:
        return [str(LIBJXL_TOOLS / self.program), str(reference), str(distorted)]

    def parse(self, output: str) -> dict[str, float]:
        return {"ssimulacra2": float(output.split()[-1])}


class ButteraugliLibjxl(LibjxlBackend):
    metric = "butteraugli"
    program = "butteraugli_main"

    def command(self, reference: Path, distorted: Path) -> list[str]:
        return [str(LIBJXL_TOOLS / self.program), str(reference), str(distorted)]
        # `--pnorm 3` would print the 3-norm; the default output carries both.

    def parse(self, output: str) -> dict[str, float]:
        maximum = re.search(r"^\s*([\d.]+)\s*$", output, re.MULTILINE)
        norm = re.search(r"3-norm:\s*([\d.]+)", output)
        if not maximum or not norm:
            raise RuntimeError(f"unexpected butteraugli_main output:\n{output}")
        return {"butteraugli_3norm": float(norm[1]), "butteraugli_max": float(maximum[1])}


class Ssimulacra2Fssimu2(Backend):
    metric = "ssimulacra2"
    name = "fssimu2"

    def problem(self) -> str | None:
        return tool_problem(FSSIMU2, "zig build -Doptimize=ReleaseFast in the fssimu2 directory")

    def run(self, source: Path, decoded: Path, frames: int) -> Result:
        # fssimu2 prints one score per file, so each picture pair is its own pair of files.
        reference, distorted = read_y4m(source), read_y4m(decoded)
        check_pair(reference, distorted, frames)
        values = []
        seconds = 0.0
        with tempfile.TemporaryDirectory() as work:
            left, right = Path(work) / "reference.y4m", Path(work) / "distorted.y4m"
            pairs = zip(reference.frames(frames), distorted.frames(frames))
            for a, b in pairs:
                write_y4m(reference, [a], left)
                write_y4m(distorted, [b], right)
                start = time.monotonic()
                # The JSON goes to standard error.
                output = subprocess.run(
                    [str(FSSIMU2), "--json", str(left), str(right)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stderr
                seconds += time.monotonic() - start
                values.append(float(json.loads(output)["score"]))
        return Result({"ssimulacra2": values}, seconds)


def write_y4m(y4m: Y4m, pictures: list[tuple[bytes, bytes, bytes]], target: Path) -> None:
    """Writes `pictures` to `target` with the header of `y4m`."""
    with open(y4m.path, "rb") as f, open(target, "wb") as out:
        out.write(f.read(y4m.header_size))
        for planes in pictures:
            out.write(b"FRAME\n")
            for plane in planes:
                out.write(plane)


BACKENDS: list[Backend] = [
    Ssimulacra2Libjxl(),
    Ssimulacra2Vship(),
    Ssimulacra2Fssimu2(),
    ButteraugliLibjxl(),
    ButteraugliVship(),
    XpsnrFfmpeg(),
    XpsnrSourceFfmpeg(),
    VmafCli(),
    VmafNegCli(),
    CvvdpVship(),
]
DEFAULT_METRICS = ("ssimulacra2", "butteraugli", "xpsnr", "vmaf", "vmaf_neg", "cvvdp")
METRICS = (*DEFAULT_METRICS, "xpsnr_source")


def pick(metric: str, preferred: dict[str, str]) -> tuple[Backend | None, list[str]]:
    """The backend for `metric`, and a note for each backend that was passed over."""
    candidates = [b for b in BACKENDS if b.metric == metric]
    name = preferred.get(metric, DEFAULT_BACKENDS.get(metric))
    candidates.sort(key=lambda b: b.name != name)
    notes = []
    for backend in candidates:
        problem = backend.problem()
        if problem is None:
            return backend, notes
        notes.append(f"{metric}/{backend.name}: {problem}")
    return None, notes


# ---- Pooling and measurement ---------------------------------------------------------------


def pool(frames: dict[str, list[float]]) -> dict[str, float]:
    """The mean of each metric's per-frame values; the last value of a running score."""
    return {
        key: values[-1] if key in CUMULATIVE else sum(values) / len(values)
        for key, values in frames.items()
    }


@dataclass
class Measurement:
    pooled: dict[str, float]
    frames: dict[str, list[float]]
    seconds: dict[str, float]


def plan(
    metrics: tuple[str, ...], preferred: dict[str, str] | None = None
) -> tuple[list[Backend], list[str]]:
    """The backend of each metric in `metrics` that can run, and why the others cannot."""
    backends: list[Backend] = []
    skipped: list[str] = []
    for metric in metrics:
        backend, notes = pick(metric, preferred or {})
        skipped += notes
        if backend is not None:
            backends.append(backend)
    return merge_vmaf(backends), skipped


def measure(backends: list[Backend], source: Path, decoded: Path, frames: int) -> Measurement:
    """Runs each backend on the first `frames` pictures and pools the values per clip."""
    per_frame: dict[str, list[float]] = {}
    pooled: dict[str, float] = {}
    seconds: dict[str, float] = {}
    for backend in backends:
        result = backend.run(source, decoded, frames)
        per_frame.update(result.frames)
        pooled.update(pool(result.frames))
        pooled.update(result.pooled or {})
        seconds[backend.metric] = result.seconds
    return Measurement(pooled, per_frame, seconds)


# ---- Validation and speed ------------------------------------------------------------------


def rgb_planes(png: Path, width: int, height: int) -> tuple[bytes, bytes, bytes]:
    """The planes (R, G, B) of a PNG as 16-bit samples."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(png), "-pix_fmt", "gbrp16le", "-f", "rawvideo", "-"],
        check=True,
        capture_output=True,
    ).stdout
    size = width * height * 2
    green, blue, red = raw[:size], raw[size : 2 * size], raw[2 * size :]
    return red, green, blue


def rgb_colorspace(width: int, height: int) -> _Colorspace:
    """Full-range 16-bit sRGB, the input libjxl's tools take from a PNG."""
    return _Colorspace(
        width=width,
        height=height,
        target_width=-1,
        target_height=-1,
        sample=VSHIP_SAMPLE[16],
        range=1,
        color_family=1,
        matrix=0,
        transfer=VSHIP_SRGB,
        primaries=VSHIP_BT709,
    )


def first_values(result: Result) -> dict[str, float]:
    return {key: values[0] for key, values in result.frames.items()}


def validation_pairs(directory: Path) -> list[tuple[str, Path, Path]]:
    pairs = []
    for source in sorted(directory.glob("*.src.y4m")):
        stem = source.name.removesuffix(".src.y4m")
        for decoded in sorted(directory.glob(f"{stem}-*.dis.y4m")):
            pairs.append((decoded.name.removesuffix(".dis.y4m"), source, decoded))
    return pairs


def validate(args: argparse.Namespace) -> int:
    """SSIMULACRA2 and Butteraugli of single distorted frames: every backend vs libjxl."""
    library = VshipLibrary(VSHIP_LIBRARY)
    gpus = {index: name for index, name, _ in library.devices()}
    rows = []
    for label, source, decoded in validation_pairs(args.directory):
        info = read_y4m(source)
        row: dict[str, dict[str, float]] = {}
        for backend in (Ssimulacra2Libjxl(), Ssimulacra2Fssimu2(), ButteraugliLibjxl()):
            name = "libjxl-" + backend.metric if backend.name == "libjxl" else backend.name
            row[name] = first_values(backend.run(source, decoded, 1))
        for gpu in gpus:
            for backend in (Ssimulacra2Vship(gpu), ButteraugliVship(gpu)):
                result = backend.run(source, decoded, 1)
                row[f"vship-gpu{gpu}-{backend.metric}"] = first_values(result)
        # The same pictures as 16-bit sRGB from the PNGs libjxl reads, so only the metric differs.
        with tempfile.TemporaryDirectory() as work:
            left, right = Path(work) / "reference", Path(work) / "distorted"
            left.mkdir()
            right.mkdir()
            write_pngs(source, 1, left)
            write_pngs(decoded, 1, right)
            planes = (
                rgb_planes(left / "0000.png", info.width, info.height),
                rgb_planes(right / "0000.png", info.width, info.height),
            )
        colours = rgb_colorspace(info.width, info.height)
        strides = (info.width * 2,) * 3
        for backend in (Ssimulacra2Vship(0), ButteraugliVship(0)):
            result = backend.run_planes(colours, colours, strides, iter([planes]))
            row[f"vship-rgb-{backend.metric}"] = first_values(result)
        rows.append((label, row))
        print(f"validated {label}", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps({"gpus": gpus, "rows": rows}, indent=1) + "\n")
    for gpu, name in gpus.items():
        print(f"vship-gpu{gpu}: {name}")
    print_validation(rows, "ssimulacra2", "ssimulacra2", "libjxl-ssimulacra2")
    print_validation(rows, "butteraugli_3norm", "butteraugli", "libjxl-butteraugli")
    print_validation(rows, "butteraugli_max", "butteraugli", "libjxl-butteraugli")
    return 0


def print_validation(
    rows: list[tuple[str, dict[str, dict[str, float]]]], key: str, metric: str, reference: str
) -> None:
    """A table of `key` by frame: the reference value, then each backend's difference to it."""
    columns = [c for c in rows[0][1] if c != reference and (c.endswith(metric) or c == "fssimu2")]
    columns = [c for c in columns if key in rows[0][1][c]]
    print(f"\n{key}: {reference} value, then backend minus {reference}")
    print("\t".join(["frame", reference, *columns]))
    differences: dict[str, list[float]] = {c: [] for c in columns}
    for label, row in rows:
        cells = [label, f"{row[reference][key]:.3f}"]
        for column in columns:
            difference = row[column][key] - row[reference][key]
            differences[column].append(difference)
            cells.append(f"{difference:+.3f}")
        print("\t".join(cells))
    mean = [sum(map(abs, differences[c])) / len(differences[c]) for c in columns]
    worst = [max(map(abs, differences[c])) for c in columns]
    print("\t".join(["mean abs", "", *(f"{v:.3f}" for v in mean)]))
    print("\t".join(["max abs", "", *(f"{v:.3f}" for v in worst)]))


def speed(args: argparse.Namespace) -> int:
    """Seconds per picture of each backend: the slope between 1 and N pictures, and the offset."""
    print("metric\tbackend\tseconds_per_frame\tstartup_seconds\tprepare_seconds_per_frame")
    available = [b for b in BACKENDS if b.problem() is None]
    for backend in available + [Ssimulacra2Vship(1), ButteraugliVship(1)]:
        one = backend.run(args.reference, args.distorted, 1)
        many = backend.run(args.reference, args.distorted, args.frames)
        per_frame = (many.seconds - one.seconds) / (args.frames - 1)
        prepare = (many.prepare_seconds - one.prepare_seconds) / (args.frames - 1)
        gpu = getattr(backend, "gpu", None)
        name = backend.name if gpu is None else f"{backend.name}-gpu{gpu}"
        startup = one.seconds - per_frame
        print(f"{backend.metric}\t{name}\t{per_frame:.4f}\t{startup:.4f}\t{prepare:.4f}")
    return 0


# ---- Command line --------------------------------------------------------------------------


def status(_args: argparse.Namespace) -> int:
    for backend in BACKENDS:
        problem = backend.problem()
        print(f"{backend.metric:12} {backend.name:14} {'ok' if problem is None else problem}")
    return 0


def score(args: argparse.Namespace) -> int:
    backend, notes = pick(args.metric, {args.metric: args.backend} if args.backend else {})
    if backend is None or (args.backend and backend.name != args.backend):
        raise SystemExit("\n".join(notes) or f"no backend {args.backend} for {args.metric}")
    result = backend.run(args.reference, args.distorted, args.frames)
    print(json.dumps({"backend": backend.name, "seconds": result.seconds, "frames": result.frames}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="list the backends").set_defaults(function=status)
    score_parser = commands.add_parser("score", help="per-frame scores of one pair")
    score_parser.add_argument("metric", choices=METRICS)
    score_parser.add_argument("reference", type=Path)
    score_parser.add_argument("distorted", type=Path)
    score_parser.add_argument("--backend")
    score_parser.add_argument("--frames", type=int, default=1)
    score_parser.set_defaults(function=score)
    validate_parser = commands.add_parser("validate", help="compare backends on distorted frames")
    validate_parser.add_argument("directory", type=Path, help="NAME.src.y4m, NAME-Q.dis.y4m pairs")
    validate_parser.add_argument("--json", type=Path, help="also write every value here")
    validate_parser.set_defaults(function=validate)
    speed_parser = commands.add_parser("speed", help="seconds per frame of each backend")
    speed_parser.add_argument("reference", type=Path)
    speed_parser.add_argument("distorted", type=Path)
    speed_parser.add_argument("--frames", type=int, default=8)
    speed_parser.set_defaults(function=speed)
    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
