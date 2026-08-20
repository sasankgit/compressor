#!/usr/bin/env python3
"""
hardware.py - Detect CPU, iGPU, dGPU and build ffmpeg commands.
              Probes each encoder with a real short encode to avoid
              false positives (e.g. ffmpeg lists hevc_amf but driver
              doesn't actually support it).

Run `python hardware.py --debug` to see exactly why any encoder failed
to probe (raw ffmpeg stderr), instead of it silently disappearing.
"""

import functools
import glob
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


LEVELS = {
    "low":    {"jpg_quality": 90, "webp_quality": 90, "crf": 18, "preset": "slow",   "scale": 1.0},
    "medium": {"jpg_quality": 78, "webp_quality": 80, "crf": 24, "preset": "medium", "scale": 1.0},
    "heavy":  {"jpg_quality": 50, "webp_quality": 52, "crf": 32, "preset": "medium", "scale": 0.70},
}

AMF_QP = {"low": 20, "medium": 27, "heavy": 35}
VAAPI_QP = {"low": 24, "medium": 30, "heavy": 41}

# Minimum-safe probe size. AMD AMF and some NVENC/QSV drivers reject or
# silently fail on very small frames (e.g. 64x64), which was causing
# real, working hardware encoders to be misreported as unavailable.
PROBE_SIZE = "320x240"


@dataclass
class Encoder:
    name: str
    codec_type: str      # "hevc" or "h264"
    hw_type: str         # "cpu", "igpu", "dgpu"
    ffmpeg_codec: str
    extra_args: List[str] = field(default_factory=list)
    priority: int = 0
    adapter_index: Optional[int] = None  # which GPU adapter this targets, if relevant


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


@functools.lru_cache(maxsize=None)
def _ffmpeg_listing(flag: str) -> str:
    if not shutil.which("ffmpeg"):
        return ""
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", flag],
            capture_output=True, text=True, check=False, timeout=15,
        )
    except Exception:
        return ""
    return f"{result.stdout}\n{result.stderr}"


def ffmpeg_has_encoder(name: str) -> bool:
    return name in _ffmpeg_listing("-encoders")


def ffmpeg_has_filter(name: str) -> bool:
    return name in _ffmpeg_listing("-filters")


def ffmpeg_has_hwaccel(name: str) -> bool:
    return name in _ffmpeg_listing("-hwaccels")


def _probe_encoder(codec: str, extra_args: List[str] = None, pre_input_args: List[str] = None,
                    debug: bool = False) -> "tuple[bool, str]":
    """
    Actually try to encode a short real clip with the encoder.
    Returns (success, stderr_output) so callers can see *why* a probe failed
    instead of it just vanishing.
    """
    if not shutil.which("ffmpeg"):
        return False, "ffmpeg not found on PATH"
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "probe.mp4"
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if pre_input_args:
            cmd += pre_input_args
        cmd += ["-f", "lavfi", "-i", f"color=c=black:s={PROBE_SIZE}:d=1"]
        if extra_args:
            cmd += extra_args
        cmd += ["-c:v", codec, "-frames:v", "3", str(dst)]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            ok = result.returncode == 0 and dst.exists() and dst.stat().st_size > 0
            if debug and not ok:
                return False, f"cmd: {' '.join(cmd)}\nstderr: {result.stderr.strip()}"
            return ok, ""
        except Exception as e:
            return False, f"exception: {e}"


class HardwareManager:
    def __init__(self, debug: bool = False):
        self.cpu_cores: int = os.cpu_count() or 4
        self.encoders: List[Encoder] = []
        self.opencl_available: bool = False
        self.debug: bool = debug
        self.debug_log: List[str] = []
        self._detect()

    def _log_fail(self, label: str, reason: str):
        if self.debug and reason:
            self.debug_log.append(f"[FAILED] {label}\n{reason}\n")

    def _detect(self):
        if not shutil.which("ffmpeg"):
            return

        # CPU encoders — probe them too, just to be safe
        if ffmpeg_has_encoder("libx265"):
            ok, err = _probe_encoder("libx265", debug=self.debug)
            if ok:
                self.encoders.append(Encoder("CPU HEVC", "hevc", "cpu", "libx265", priority=10))
            else:
                self._log_fail("libx265", err)
        if ffmpeg_has_encoder("libx264"):
            ok, err = _probe_encoder("libx264", debug=self.debug)
            if ok:
                self.encoders.append(Encoder("CPU H.264", "h264", "cpu", "libx264", priority=11))
            else:
                self._log_fail("libx264", err)

        # AMD AMF — probed per-adapter so hybrid iGPU+dGPU laptops (like yours)
        # get both GPUs detected instead of only whichever the driver defaults to.
        self._detect_amf()

        # Intel QSV
        if ffmpeg_has_encoder("hevc_qsv"):
            ok, err = _probe_encoder("hevc_qsv", debug=self.debug)
            if ok:
                self.encoders.append(Encoder("Intel QSV HEVC", "hevc", "igpu", "hevc_qsv", priority=3))
            else:
                self._log_fail("hevc_qsv", err)
        if ffmpeg_has_encoder("h264_qsv"):
            ok, err = _probe_encoder("h264_qsv", debug=self.debug)
            if ok:
                self.encoders.append(Encoder("Intel QSV H.264", "h264", "igpu", "h264_qsv", priority=4))
            else:
                self._log_fail("h264_qsv", err)

        # NVIDIA NVENC
        if ffmpeg_has_encoder("hevc_nvenc"):
            ok, err = _probe_encoder("hevc_nvenc", debug=self.debug)
            if ok:
                self.encoders.append(Encoder("NVIDIA NVENC HEVC", "hevc", "dgpu", "hevc_nvenc", priority=1))
            else:
                self._log_fail("hevc_nvenc", err)
        if ffmpeg_has_encoder("h264_nvenc"):
            ok, err = _probe_encoder("h264_nvenc", debug=self.debug)
            if ok:
                self.encoders.append(Encoder("NVIDIA NVENC H.264", "h264", "dgpu", "h264_nvenc", priority=2))
            else:
                self._log_fail("h264_nvenc", err)

        # VAAPI (Linux)
        self._detect_vaapi()

        self.opencl_available = ffmpeg_has_filter("scale_opencl")

    def _detect_amf(self):
        has_hevc = ffmpeg_has_encoder("hevc_amf")
        has_h264 = ffmpeg_has_encoder("h264_amf")
        if not has_hevc and not has_h264:
            self._log_fail("amf", "hevc_amf/h264_amf not present in this ffmpeg build "
                                   "(run `ffmpeg -encoders | findstr amf` to confirm)")
            return

        # Try to enumerate D3D11 adapters so we can target each AMD GPU
        # (iGPU and dGPU) individually instead of letting AMF silently pick one.
        adapter_indices = self._list_d3d11_adapters()
        if not adapter_indices:
            adapter_indices = [None]  # fall back to default adapter, no explicit selection

        seen_hw_types = set()
        for idx in adapter_indices:
            pre_args = []
            label_suffix = ""
            if idx is not None:
                pre_args = ["-init_hw_device", f"d3d11va=hw{idx}:{idx}"]
                label_suffix = f" (adapter {idx})"

            if has_hevc:
                extra = ["-filter_hw_device", f"hw{idx}"] if idx is not None else []
                ok, err = _probe_encoder("hevc_amf", extra_args=extra, pre_input_args=pre_args, debug=self.debug)
                if ok:
                    hw_type = self._guess_hw_type(idx, seen_hw_types)
                    self.encoders.append(Encoder(
                        f"AMD AMF HEVC{label_suffix}", "hevc", hw_type, "hevc_amf",
                        extra_args=pre_args, priority=1, adapter_index=idx,
                    ))
                else:
                    self._log_fail(f"hevc_amf{label_suffix}", err)

            if has_h264:
                extra = ["-filter_hw_device", f"hw{idx}"] if idx is not None else []
                ok, err = _probe_encoder("h264_amf", extra_args=extra, pre_input_args=pre_args, debug=self.debug)
                if ok:
                    hw_type = self._guess_hw_type(idx, seen_hw_types)
                    self.encoders.append(Encoder(
                        f"AMD AMF H.264{label_suffix}", "h264", hw_type, "h264_amf",
                        extra_args=pre_args, priority=2, adapter_index=idx,
                    ))
                else:
                    self._log_fail(f"h264_amf{label_suffix}", err)

    def _guess_hw_type(self, idx: Optional[int], seen: set) -> str:
        # First distinct adapter we successfully probe is treated as igpu,
        # subsequent ones as dgpu. Not perfect, but better than lumping
        # everything into "dgpu" when there are two AMD GPUs.
        key = "igpu" if idx in (None, 0) and "igpu" not in seen else "dgpu"
        seen.add(key)
        return key

    def _list_d3d11_adapters(self) -> List[int]:
        """
        Ask ffmpeg to enumerate D3D11 adapters via -init_hw_device d3d11va=list
        equivalent: we just try adapter indices 0 and 1, since Windows hybrid
        graphics laptops virtually always expose exactly two (iGPU + dGPU).
        This avoids depending on any extra Python packages.
        """
        if os.name != "nt":
            return []
        working = []
        for idx in (0, 1, 2):
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    result = subprocess.run(
                        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                         "-init_hw_device", f"d3d11va=hw{idx}:{idx}",
                         "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1",
                         "-frames:v", "1", str(Path(tmp) / "t.mp4")],
                        capture_output=True, text=True, timeout=15,
                    )
                    if result.returncode == 0:
                        working.append(idx)
                except Exception:
                    pass
        return working

    def _detect_vaapi(self):
        if os.name == "nt":
            # VAAPI is Linux-only (needs /dev/dri render nodes); skip on Windows
            # to avoid two guaranteed-failure subprocess calls every run.
            return
        has_hevc = ffmpeg_has_encoder("hevc_vaapi")
        has_h264 = ffmpeg_has_encoder("h264_vaapi")
        if not has_hevc and not has_h264:
            return

        render_nodes = sorted(glob.glob("/dev/dri/renderD*"))
        if not render_nodes:
            # Blind fallback only on Linux-ish systems
            if has_hevc:
                ok, err = _probe_encoder("hevc_vaapi", ["-vaapi_device", "/dev/dri/renderD128"], debug=self.debug)
                if ok:
                    self.encoders.append(Encoder("VAAPI HEVC", "hevc", "igpu", "hevc_vaapi",
                                                extra_args=["-vaapi_device", "/dev/dri/renderD128"], priority=5))
                else:
                    self._log_fail("hevc_vaapi", err)
            if has_h264:
                ok, err = _probe_encoder("h264_vaapi", ["-vaapi_device", "/dev/dri/renderD128"], debug=self.debug)
                if ok:
                    self.encoders.append(Encoder("VAAPI H.264", "h264", "igpu", "h264_vaapi",
                                                extra_args=["-vaapi_device", "/dev/dri/renderD128"], priority=6))
                else:
                    self._log_fail("h264_vaapi", err)
            return

        for node in render_nodes:
            node_name = os.path.basename(node)
            hw_label = "iGPU" if node.endswith("128") else "GPU"
            if has_hevc:
                ok, err = _probe_encoder("hevc_vaapi", ["-vaapi_device", node], debug=self.debug)
                if ok:
                    self.encoders.append(Encoder(
                        f"VAAPI {hw_label} HEVC ({node_name})", "hevc", "igpu", "hevc_vaapi",
                        extra_args=["-vaapi_device", node], priority=3
                    ))
                else:
                    self._log_fail(f"hevc_vaapi ({node_name})", err)
            if has_h264:
                ok, err = _probe_encoder("h264_vaapi", ["-vaapi_device", node], debug=self.debug)
                if ok:
                    self.encoders.append(Encoder(
                        f"VAAPI {hw_label} H.264 ({node_name})", "h264", "igpu", "h264_vaapi",
                        extra_args=["-vaapi_device", node], priority=4
                    ))
                else:
                    self._log_fail(f"h264_vaapi ({node_name})", err)

    def get_encoders(self, want_hevc: bool = True) -> List[Encoder]:
        target = "hevc" if want_hevc else "h264"
        encs = [e for e in self.encoders if e.codec_type == target]
        if not encs:
            encs = [e for e in self.encoders]
        return sorted(encs, key=lambda e: e.priority)

    def get_all_encoders(self) -> List[Encoder]:
        return sorted(self.encoders, key=lambda e: e.priority)

    def get_cpu_encoder(self, want_hevc: bool = True) -> Optional[Encoder]:
        target = "hevc" if want_hevc else "h264"
        for e in self.encoders:
            if e.hw_type == "cpu" and e.codec_type == target:
                return e
        for e in self.encoders:
            if e.hw_type == "cpu":
                return e
        return None

    def describe(self) -> str:
        if not self.encoders:
            return "No working encoders detected (is ffmpeg installed with working drivers?)"
        parts = [f"{e.name} [{e.hw_type}]" for e in self.encoders]
        return f"CPU cores: {self.cpu_cores} | Encoders: {', '.join(parts)}"

    def build_video_cmd(self, encoder: Encoder, src: Path, dst: Path, level: str,
                        allow_convert: bool, use_opencl_scale: bool = False) -> List[str]:
        settings = LEVELS[level]
        scale = settings["scale"]

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]

        if encoder.ffmpeg_codec.endswith("_vaapi"):
            cmd += ["-vaapi_device", encoder.extra_args[1]]
            cmd += ["-hwaccel", "vaapi", "-hwaccel_output_format", "vaapi"]
        elif encoder.ffmpeg_codec.endswith("_qsv"):
            cmd += ["-init_hw_device", "qsv=hw", "-filter_hw_device", "hw"]
        elif encoder.ffmpeg_codec.endswith("_amf") and encoder.extra_args:
            # per-adapter d3d11va device selected during probing
            cmd += encoder.extra_args
            if encoder.adapter_index is not None:
                cmd += ["-filter_hw_device", f"hw{encoder.adapter_index}"]

        cmd += ["-i", str(src)]

        if scale < 1.0:
            sw = f"trunc(iw*{scale}/2)*2"
            sh = f"trunc(ih*{scale}/2)*2"
            if use_opencl_scale and self.opencl_available and encoder.hw_type == "cpu":
                cmd += ["-init_hw_device", "opencl=ocl", "-filter_hw_device", "ocl"]
                cmd += ["-vf", f"format=nv12,hwupload,scale_opencl=w={sw}:h={sh}:format=nv12,hwdownload,format=nv12"]
            elif encoder.ffmpeg_codec.endswith("_vaapi"):
                cmd += ["-vf", f"scale_vaapi=w={sw}:h={sh}:format=nv12"]
            elif encoder.ffmpeg_codec.endswith("_qsv"):
                cmd += ["-vf", f"scale_qsv=w={sw}:h={sh}"]
            else:
                cmd += ["-vf", f"scale={sw}:{sh}"]
        else:
            if encoder.ffmpeg_codec.endswith("_vaapi"):
                cmd += ["-vf", "format=nv12|vaapi,hwupload"]
            elif encoder.ffmpeg_codec.endswith("_qsv"):
                cmd += ["-vf", "format=nv12"]

        cmd += ["-c:v", encoder.ffmpeg_codec]

        if encoder.ffmpeg_codec.endswith("_amf"):
            qp = AMF_QP[level]
            cmd += ["-quality", "quality", "-rc", "cqp",
                   "-qp_i", str(qp), "-qp_p", str(qp), "-qp_b", str(qp)]
        elif encoder.ffmpeg_codec.endswith("_vaapi"):
            qp = VAAPI_QP[level]
            cmd += ["-qp", str(qp), "-quality", "quality"]
        elif encoder.ffmpeg_codec.endswith("_qsv"):
            q = {"low": 23, "medium": 28, "heavy": 38}[level]
            cmd += ["-global_quality", str(q), "-look_ahead", "0"]
        elif encoder.ffmpeg_codec.endswith("_nvenc"):
            cq = {"low": 20, "medium": 26, "heavy": 35}[level]
            cmd += ["-rc", "constqp", "-cq", str(cq)]
        else:
            cmd += ["-crf", str(settings["crf"]), "-preset", settings["preset"]]

        if "hevc" in encoder.ffmpeg_codec:
            cmd += ["-tag:v", "hvc1"]

        cmd += ["-map_metadata", "0", "-map_chapters", "0",
            "-map_metadata:s:v:0", "0:s:v:0",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst)]
        return cmd


if __name__ == "__main__":
    debug = "--debug" in sys.argv
    print("Detecting hardware" + (" (debug mode)" if debug else "") + "...\n")
    hw = HardwareManager(debug=debug)
    print(hw.describe())
    if debug:
        if hw.debug_log:
            print("\n--- Probe failures (why encoders were skipped) ---")
            for entry in hw.debug_log:
                print(entry)
        else:
            print("\nNo probe failures logged.")
        raw = _ffmpeg_listing("-encoders")
        amf_lines = [l for l in raw.splitlines() if "amf" in l.lower()]
        print("\n--- ffmpeg -encoders lines containing 'amf' ---")
        print("\n".join(amf_lines) if amf_lines else "(none found — this ffmpeg build has no AMF support at all)")