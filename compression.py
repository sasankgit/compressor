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
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from PIL import Image, ImageDraw

from hardware import HardwareManager, Encoder, human_size, LEVELS

IMAGE_EXTS = {".jpg", ".jpeg"}
VIDEO_EXTS = {".mp4"}
GPU_VRAM_BYTES = 4 * 1024 * 1024 * 1024
GPU_VRAM_BUDGET = int(GPU_VRAM_BYTES * 0.70)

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
    metadata = {
        key: img.info[key]
        for key in ("exif", "icc_profile", "xmp", "comment", "dpi")
        if key in img.info
    }
    if img.mode != "RGB":
        img = img.convert("RGB")

    return _encode_image(img, src, dst_dir, level, allow_convert, metadata)


def _encode_image(img: Image.Image, src: Path, dst_dir: Path, level: str,
                  allow_convert: bool, metadata: dict) -> Path:
    settings = LEVELS[level]
    candidates = []
    jpg_path = dst_dir / (src.stem + ".jpg")
    jpg_kwargs = {"quality": settings["jpg_quality"], "optimize": True, **metadata}
    img.save(jpg_path, "JPEG", **jpg_kwargs)
    candidates.append(jpg_path)

    if allow_convert:
        webp_path = dst_dir / (src.stem + ".webp")
        webp_kwargs = {"quality": settings["webp_quality"], "method": 6, **metadata}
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


class OpenCLImageBatchProcessor:
    """GPU color/resize stage for decoded RGB image batches.

    JPEG and WebP entropy encoding stay on the CPU because the RX 5500M has
    no Pillow-compatible GPU JPEG encoder. GPU buffers are capped below 4 GB.
    """

    def __init__(self, scale: float, device=None):
        self.scale = scale
        self.context = self.queue = self.program = None
        self.max_bytes = GPU_VRAM_BUDGET
        self.error = None
        try:
            import numpy as np
            import pyopencl as cl  # type: ignore[reportMissingImports]

            if device is None:
                devices = [candidate for platform in cl.get_platforms()
                           for candidate in platform.get_devices(device_type=cl.device_type.GPU)]
                if not devices:
                    raise RuntimeError("No OpenCL GPU device found")
                devices.sort(key=lambda candidate: int(candidate.global_mem_size), reverse=True)
                device = devices[0]
            self.np, self.cl = np, cl
            self.context = cl.Context([device])
            self.queue = cl.CommandQueue(self.context)
            self.max_bytes = min(GPU_VRAM_BUDGET, int(device.global_mem_size * 0.70))
            self.program = cl.Program(self.context, """
                __kernel void resize_rgb(
                    __global const uchar *src, __global uchar *dst,
                    __global const uint *src_offsets, __global const uint *dst_offsets,
                    __global const uint *widths, __global const uint *heights,
                    __global const uint *out_widths, __global const uint *out_heights,
                    const uint count) {
                    uint image = get_global_id(0);
                    uint pixel = get_global_id(1);
                    if (image >= count) return;
                    uint out_w = out_widths[image], out_h = out_heights[image];
                    if (pixel >= out_w * out_h) return;
                    uint x = pixel % out_w, y = pixel / out_w;
                    float sx = (((float)x + 0.5f) * widths[image] / out_w) - 0.5f;
                    float sy = (((float)y + 0.5f) * heights[image] / out_h) - 0.5f;
                    uint x0 = (uint)max(0.0f, floor(sx));
                    uint y0 = (uint)max(0.0f, floor(sy));
                    uint x1 = min(x0 + 1, widths[image] - 1);
                    uint y1 = min(y0 + 1, heights[image] - 1);
                    float fx = clamp(sx - x0, 0.0f, 1.0f);
                    float fy = clamp(sy - y0, 0.0f, 1.0f);
                    uint base = src_offsets[image], out = dst_offsets[image] + pixel * 3;
                    for (uint channel = 0; channel < 3; channel++) {
                        float a = src[base + (y0 * widths[image] + x0) * 3 + channel];
                        float b = src[base + (y0 * widths[image] + x1) * 3 + channel];
                        float c = src[base + (y1 * widths[image] + x0) * 3 + channel];
                        float d = src[base + (y1 * widths[image] + x1) * 3 + channel];
                        dst[out + channel] = (uchar)(a * (1.0f - fx) * (1.0f - fy) +
                            b * fx * (1.0f - fy) + c * (1.0f - fx) * fy + d * fx * fy + 0.5f);
                    }
                }
            """).build()
        except Exception as exc:
            self.error = str(exc)

    @classmethod
    def create_all(cls, scale: float) -> list:
        try:
            import pyopencl as cl  # type: ignore[reportMissingImports]
            devices = [device for platform in cl.get_platforms()
                       for device in platform.get_devices(device_type=cl.device_type.GPU)]
            devices.sort(key=lambda device: int(device.global_mem_size), reverse=True)
            return [cls(scale, device) for device in devices]
        except Exception:
            return []

    @property
    def available(self) -> bool:
        return self.program is not None

    def process(self, decoded_images: list) -> list:
        if not self.available:
            raise RuntimeError(self.error or "OpenCL is unavailable")
        np, cl = self.np, self.cl
        source_offsets, output_offsets = [], []
        widths, heights, out_widths, out_heights = [], [], [], []
        source_parts = []
        source_total = output_total = 0
        for image in decoded_images:
            rgb = np.ascontiguousarray(image, dtype=np.uint8)
            height, width = rgb.shape[:2]
            out_width = max(2, int(width * self.scale) // 2 * 2)
            out_height = max(2, int(height * self.scale) // 2 * 2)
            source_offsets.append(source_total)
            output_offsets.append(output_total)
            widths.append(width)
            heights.append(height)
            out_widths.append(out_width)
            out_heights.append(out_height)
            source_parts.append(rgb.reshape(-1))
            source_total += rgb.size
            output_total += out_width * out_height * 3

        source_host = np.concatenate(source_parts)
        output_host = np.empty(output_total, dtype=np.uint8)
        flags = cl.mem_flags
        source_buffer = cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=source_host)
        output_buffer = cl.Buffer(self.context, flags.WRITE_ONLY, output_host.nbytes)
        metadata = [np.asarray(values, dtype=np.uint32) for values in
                    (source_offsets, output_offsets, widths, heights, out_widths, out_heights)]
        metadata_buffers = [cl.Buffer(self.context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=values)
                            for values in metadata]
        event = self.program.resize_rgb(
            self.queue, (len(decoded_images), max(out_widths) * max(out_heights)), None,
            source_buffer, output_buffer, *metadata_buffers, np.uint32(len(decoded_images)))
        event.wait()
        cl.enqueue_copy(self.queue, output_host, output_buffer).wait()
        return [Image.fromarray(output_host[offset:offset + width * height * 3]
                                .reshape((height, width, 3)), "RGB")
                for offset, width, height in zip(output_offsets, out_widths, out_heights)]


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
            def report_future(future, idx):
                nonlocal processed, failed, total_orig, total_new
                try:
                    rel, orig_size, new_size, err = future.result()
                except Exception as exc:
                    rel, orig_size, new_size, err = "?", 0, 0, str(exc)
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

            def encode_gpu_result(index, f, image, metadata):
                rel = str(f.relative_to(input_dir))
                try:
                    if _shutdown_requested.is_set():
                        return rel, f.stat().st_size, 0, "Shutdown requested"
                    dst_dir = (output_dir / f.relative_to(input_dir)).parent
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    out = _encode_image(image, f, dst_dir, level, allow_convert, metadata)
                    return rel, f.stat().st_size, out.stat().st_size, None
                except Exception as exc:
                    return rel, f.stat().st_size, 0, str(exc)

            image_futures = {}
            gpu_processors = [processor for processor in
                              OpenCLImageBatchProcessor.create_all(LEVELS[level]["scale"])
                              if processor.available]
            gpu_pending = {}

            def flush_completed_images():
                if not image_futures:
                    return
                done, _ = wait(list(image_futures), timeout=0)
                for future in done:
                    report_future(future, image_futures.pop(future))

            def drain_gpu_once():
                if not gpu_pending:
                    return
                done, _ = wait(list(gpu_pending), return_when=FIRST_COMPLETED)
                for gpu_future in done:
                    batch = gpu_pending.pop(gpu_future)
                    try:
                        gpu_images = gpu_future.result()
                        for item, gpu_image in zip(batch, gpu_images):
                            index, f, _decoded, metadata, _estimated = item
                            image_futures[image_ex.submit(
                                encode_gpu_result, index, f, gpu_image, metadata
                            )] = index
                    except Exception:
                        for index, f, _decoded, _metadata, _estimated in batch:
                            image_futures[image_ex.submit(task, f)] = index
                    finally:
                        for _index, _f, decoded, _metadata, _estimated in batch:
                            decoded.close()
                flush_completed_images()

            with ThreadPoolExecutor(max_workers=max(1, len(gpu_processors))) as gpu_ex:
                batch = []
                batch_bytes = 0
                processor_index = 0

                def submit_gpu_batch():
                    nonlocal batch, batch_bytes, processor_index
                    if not batch:
                        return
                    processor = gpu_processors[processor_index % len(gpu_processors)]
                    processor_index += 1
                    gpu_pending[gpu_ex.submit(processor.process, [item[2] for item in batch])] = batch
                    batch = []
                    batch_bytes = 0

                if gpu_processors:
                    for index, f in image_files:
                        try:
                            with Image.open(f) as opened:
                                metadata = {key: opened.info[key]
                                            for key in ("exif", "icc_profile", "xmp", "comment", "dpi")
                                            if key in opened.info}
                                decoded = opened.convert("RGB")
                            decoded_bytes = decoded.width * decoded.height * 3
                            output_width = max(2, int(decoded.width * LEVELS[level]["scale"]) // 2 * 2)
                            output_height = max(2, int(decoded.height * LEVELS[level]["scale"]) // 2 * 2)
                            estimated = decoded_bytes + output_width * output_height * 3
                            processor = gpu_processors[processor_index % len(gpu_processors)]
                            if batch and batch_bytes + estimated > processor.max_bytes:
                                submit_gpu_batch()
                            if estimated > processor.max_bytes:
                                decoded.close()
                                image_futures[image_ex.submit(task, f)] = index
                                continue
                            batch.append((index, f, decoded, metadata, estimated))
                            batch_bytes += estimated
                            if len(gpu_pending) >= len(gpu_processors):
                                drain_gpu_once()
                        except Exception:
                            image_futures[image_ex.submit(task, f)] = index
                    submit_gpu_batch()
                    while gpu_pending:
                        drain_gpu_once()
                else:
                    image_futures.update({
                        image_ex.submit(task, f): i for i, f in image_files
                    })

                for future in as_completed(image_futures):
                    report_future(future, image_futures[future])

            if not _shutdown_requested.is_set():
                video_futures = {video_ex.submit(task, f): i for i, f in video_files}
                for future in as_completed(video_futures):
                    if _shutdown_requested.is_set():
                        for pending in video_futures:
                            pending.cancel()
                        break
                    report_future(future, video_futures[future])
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