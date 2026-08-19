#!/usr/bin/env python3
"""
compression.py - Image/video compression with GPU-fallback, size-guard,
                 and graceful Ctrl+C shutdown.
"""

import signal
import statistics
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PIL import Image, ImageDraw

from hardware import HardwareManager, Encoder, human_size, LEVELS

IMAGE_EXTS = {".jpg", ".jpeg"}
VIDEO_EXTS = {".mp4"}

# Global shutdown flag for Ctrl+C
_shutdown_requested = threading.Event()


def install_sigint_handler():
    """Call once at startup. Sets a flag so workers can exit cleanly."""
    def _handler(signum, frame):
        print("\n[Ctrl+C] Shutdown requested... finishing current files and exiting.")
        _shutdown_requested.set()
    signal.signal(signal.SIGINT, _handler)


def compress_image(src: Path, dst_dir: Path, level: str, allow_convert: bool) -> Path:
    """Compress one image. Always writes a freshly re-encoded JPEG (and WebP,
    if allow_convert), keeping whichever candidate is smaller while retaining
    the source EXIF metadata. The original file is never copied through as a
    substitute for compression."""
    if _shutdown_requested.is_set():
        raise InterruptedError("Shutdown requested")

    settings = LEVELS[level]
    dst_dir.mkdir(parents=True, exist_ok=True)
    orig_size = src.stat().st_size

    img = Image.open(src)
    exif = img.info.get("exif")
    if img.mode != "RGB":
        img = img.convert("RGB")

    candidates = []
    jpg_path = dst_dir / (src.stem + ".jpg")
    jpg_kwargs = {"quality": settings["jpg_quality"], "optimize": True}
    if exif:
        jpg_kwargs["exif"] = exif
    img.save(jpg_path, "JPEG", **jpg_kwargs)
    candidates.append(jpg_path)

    if allow_convert:
        webp_path = dst_dir / (src.stem + ".webp")
        webp_kwargs = {"quality": settings["webp_quality"], "method": 6}
        if exif:
            webp_kwargs["exif"] = exif
        img.save(webp_path, "WEBP", **webp_kwargs)
        candidates.append(webp_path)

    candidates.sort(key=lambda p: p.stat().st_size)
    best = candidates[0]

    # Always keep the smallest generated candidate (JPEG or WebP), even if it
    # ends up larger than the original. We never fall back to copying the
    # source file, since that would silently skip recompression.
    for extra in candidates[1:]:
        extra.unlink()
    return best


def compress_video(src: Path, dst_dir: Path, level: str, allow_convert: bool,
                   encoder: Encoder, hw: HardwareManager) -> Path:
    """Compress one video. Falls back to CPU if the chosen encoder fails."""
    if _shutdown_requested.is_set():
        raise InterruptedError("Shutdown requested")

    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_path = dst_dir / src.name

    use_opencl = hw.opencl_available and encoder.hw_type == "cpu"
    cmd = hw.build_video_cmd(encoder, src, dst_path, level, allow_convert, use_opencl_scale=use_opencl)

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # If GPU failed, try CPU fallback (unless we already are on CPU)
        if encoder.hw_type != "cpu":
            cpu_enc = hw.get_cpu_encoder(allow_convert)
            if cpu_enc and not _shutdown_requested.is_set():
                if dst_path.exists():
                    dst_path.unlink()
                fallback_cmd = hw.build_video_cmd(cpu_enc, src, dst_path, level, allow_convert)
                result2 = subprocess.run(fallback_cmd, capture_output=True, text=True)
                if result2.returncode == 0 and dst_path.exists():
                    return dst_path
                if dst_path.exists():
                    dst_path.unlink()
                raise RuntimeError(f"{encoder.name} failed, CPU fallback also failed: {result2.stderr[-500:]}")
        if dst_path.exists():
            dst_path.unlink()
        raise RuntimeError(f"{encoder.name} failed: {result.stderr[-600:]}")
    return dst_path


def extract_frame(video_path: Path, out_path: Path) -> None:
    import json
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(video_path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    duration = float(json.loads(out.stdout)["format"]["duration"])
    ts = duration / 2
    cmd = ["ffmpeg", "-y", "-ss", str(ts), "-i", str(video_path), "-frames:v", "1", str(out_path)]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


def make_side_by_side(img1_path: Path, img2_path: Path, out_path: Path,
                       label1="ORIGINAL", label2="COMPRESSED") -> None:
    im1 = Image.open(img1_path).convert("RGB")
    im2 = Image.open(img2_path).convert("RGB")
    h = min(im1.height, im2.height, 900)
    im1 = im1.resize((int(im1.width * h / im1.height), h))
    im2 = im2.resize((int(im2.width * h / im2.height), h))

    gap = 8
    band = 34
    canvas = Image.new("RGB", (im1.width + im2.width + gap, h + band), "white")
    canvas.paste(im1, (0, band))
    canvas.paste(im2, (im1.width + gap, band))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), label1, fill="black")
    draw.text((im1.width + gap + 10, 8), label2, fill="black")
    canvas.save(out_path)


def print_stats(orig_size: int, new_size: int, elapsed: float) -> None:
    saved = orig_size - new_size
    pct = (saved / orig_size * 100) if orig_size else 0
    print(f"  Original:   {human_size(orig_size)}")
    print(f"  Compressed: {human_size(new_size)}")
    print(f"  Saved:      {human_size(saved)}  ({pct:.1f}%)")
    print(f"  Time:       {elapsed:.1f}s")


def collect_files(input_dir: Path):
    images, videos = [], []
    for p in sorted(input_dir.rglob("*")):
        if p.suffix.lower() in IMAGE_EXTS:
            images.append(p)
        elif p.suffix.lower() in VIDEO_EXTS:
            videos.append(p)
    return images, videos


def pick_sample(files, n):
    if len(files) <= n:
        return files
    step = len(files) / n
    return [files[int(i * step)] for i in range(n)]


class ParallelBatchCompressor:
    def __init__(self, hw: HardwareManager, max_workers: Optional[int] = None):
        self.hw = hw
        video_encoders = len(hw.get_all_encoders())
        self.image_workers = max_workers or max(1, hw.cpu_cores)
        self.video_workers = max_workers or max(1, video_encoders)
        self._encoder_index = 0
        self._lock = threading.Lock()

    def _next_encoder(self, want_hevc: bool) -> Encoder:
        encoders = self.hw.get_encoders(want_hevc)
        if not encoders:
            raise RuntimeError("No video encoders available")
        hardware_encoders = [enc for enc in encoders if enc.hw_type != "cpu"]
        if hardware_encoders:
            encoders = hardware_encoders
        with self._lock:
            enc = encoders[self._encoder_index % len(encoders)]
            self._encoder_index += 1
            return enc

    def run_batch(self, files: List[Path], input_dir: Path, output_dir: Path,
                  level: str, allow_convert: bool,
                  progress_callback: Optional[Callable[[int, int, str, int, int, float, Optional[str]], None]] = None
                  ) -> Tuple[int, int, int, int]:
        total = len(files)
        if total == 0:
            return 0, 0, 0, 0

        processed = failed = 0
        total_orig = total_new = 0
        results_lock = threading.Lock()

        def task(f: Path) -> Tuple[str, int, int, Optional[str]]:
            if _shutdown_requested.is_set():
                return str(f.relative_to(input_dir)), f.stat().st_size, 0, "Shutdown requested"
            rel = str(f.relative_to(input_dir))
            orig_size = f.stat().st_size
            dst_dir = (output_dir / f.relative_to(input_dir)).parent
            try:
                if f.suffix.lower() in IMAGE_EXTS:
                    out = compress_image(f, dst_dir, level, allow_convert)
                else:
                    enc = self._next_encoder(allow_convert)
                    out = compress_video(f, dst_dir, level, allow_convert, enc, self.hw)
                new_size = out.stat().st_size
                return rel, orig_size, new_size, None
            except Exception as e:
                return rel, orig_size, 0, str(e)

        image_files = [(i, f) for i, f in enumerate(files, 1) if f.suffix.lower() in IMAGE_EXTS]
        video_files = [(i, f) for i, f in enumerate(files, 1) if f.suffix.lower() in VIDEO_EXTS]

        with ThreadPoolExecutor(max_workers=self.image_workers) as image_ex, \
                ThreadPoolExecutor(max_workers=self.video_workers) as video_ex:
            futures = {
                image_ex.submit(task, f): i for i, f in image_files
            }
            futures.update({
                video_ex.submit(task, f): i for i, f in video_files
            })
            for future in as_completed(futures):
                if _shutdown_requested.is_set():
                    # Cancel remaining futures
                    for fut in futures:
                        fut.cancel()
                    break
                idx = futures[future]
                try:
                    rel, orig_size, new_size, err = future.result()
                except Exception as e:
                    rel, orig_size, new_size, err = "?", 0, 0, str(e)

                with results_lock:
                    if err:
                        failed += 1
                        if progress_callback:
                            progress_callback(idx, total, rel, orig_size, 0, 0.0, err)
                    else:
                        processed += 1
                        total_orig += orig_size
                        total_new += new_size
                        pct = (orig_size - new_size) / orig_size * 100 if orig_size else 0
                        if progress_callback:
                            progress_callback(idx, total, rel, orig_size, new_size, pct, None)
        return processed, failed, total_orig, total_new


def estimate_ratio(files, level, allow_convert, is_video, hw: HardwareManager):
    ratios = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for f in files:
            if _shutdown_requested.is_set():
                break
            try:
                orig = f.stat().st_size
                if is_video:
                    encoders = hw.get_encoders(allow_convert)
                    if not encoders:
                        continue
                    out = compress_video(f, tmp_p, level, allow_convert, encoders[0], hw)
                else:
                    out = compress_image(f, tmp_p, level, allow_convert)
                if orig:
                    ratios.append(out.stat().st_size / orig)
                out.unlink()
            except Exception as e:
                print(f"    (skipped {f.name} while sampling: {e})")
    return statistics.mean(ratios) if ratios else None


def estimate_run(input_dir: str, levels, allow_convert: bool, sample_size: int, hw: HardwareManager) -> None:
    input_p = Path(input_dir)
    images, videos = collect_files(input_p)

    if not images and not videos:
        print("No .jpg/.jpeg/.mp4 files found under", input_dir)
        return

    img_total = sum(p.stat().st_size for p in images)
    vid_total = sum(p.stat().st_size for p in videos)
    grand_total = img_total + vid_total

    print(f"Scanning {input_dir} ...")
    print(f"  {len(images)} image(s)  ({human_size(img_total)})")
    print(f"  {len(videos)} video(s)  ({human_size(vid_total)})")
    print(f"  Total: {human_size(grand_total)}\n")
    print(f"Hardware detected: {hw.describe()}\n")

    img_sample = pick_sample(images, sample_size) if images else []
    vid_sample = pick_sample(videos, sample_size) if videos else []
    print(f"Sampling {len(img_sample)} image(s) and {len(vid_sample)} video(s) per level ...\n")

    rows = []
    for level in levels:
        if _shutdown_requested.is_set():
            print("Interrupted.")
            break
        img_ratio = estimate_ratio(img_sample, level, allow_convert, False, hw) if img_sample else None
        vid_ratio = estimate_ratio(vid_sample, level, allow_convert, True, hw) if vid_sample else None

        img_est = img_total * img_ratio if img_ratio is not None else img_total
        vid_est = vid_total * vid_ratio if vid_ratio is not None else vid_total
        total_est = img_est + vid_est
        pct = (grand_total - total_est) / grand_total * 100 if grand_total else 0
        rows.append((level, total_est, pct, img_est, vid_est))

    header = f"{'Level':<8} {'Est. Total':<12} {'Reduction':<11} {'Images est.':<13} {'Videos est.':<12}"
    print(header)
    print("-" * len(header))
    for level, total_est, pct, img_est, vid_est in rows:
        print(f"{level:<8} {human_size(total_est):<12} {pct:>5.1f}%      {human_size(img_est):<13} {human_size(vid_est):<12}")

    print(f"\n(Based on real compression of {len(img_sample)} sample image(s) and "
          f"{len(vid_sample)} sample video(s) per level.)")