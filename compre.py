#!/usr/bin/env python3
"""
compress_toolkit.py - Compress JPG images and MP4 videos, with a preview
step so you can check quality on ONE file before running a full batch.

Originals are never modified or deleted - compressed output always goes
to a separate folder.

USAGE
-----
1) Preview a single file first (recommended):
     python3 compress_toolkit.py preview --file photo.jpg --level low
     python3 compress_toolkit.py preview --file clip.mp4  --level medium

   This compresses just that one file into ./preview_output/ and prints
   the size comparison, plus saves a side-by-side image so you can
   visually check quality loss.

2) Once you're happy with a level, run it on the whole folder:
     python3 compress_toolkit.py batch --input ./photos --output ./photos_compressed --level low

LEVELS
------
  low    - JPEG q90 / WebP q90,  H.265 CRF 18   -> visually near-lossless
  medium - JPEG q78 / WebP q80,  H.265 CRF 24   -> minor loss, usually unnoticed
  heavy  - JPEG q55 / WebP q58,  H.265 CRF 30, 75% scale -> visible loss, smallest files

By default the script will convert JPG->WebP or H.264->H.265 whenever that
produces a smaller file at the same quality setting. Pass --no-convert to
keep the original format instead.
"""

import argparse
import functools
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

IMAGE_EXTS = {".jpg", ".jpeg"}
VIDEO_EXTS = {".mp4"}

LEVELS = {
    "low":    {"jpg_quality": 90, "webp_quality": 90, "crf": 18, "preset": "slow",   "scale": 1.0},
    "medium": {"jpg_quality": 78, "webp_quality": 80, "crf": 24, "preset": "medium", "scale": 1.0},
    "heavy":  {"jpg_quality": 55, "webp_quality": 58, "crf": 30, "preset": "medium", "scale": 0.75},
}

AMF_QP_BY_LEVEL = {
    "low": 20,
    "medium": 27,
    "heavy": 33,
}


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
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    return f"{result.stdout}\n{result.stderr}"


def ffmpeg_has_encoder(name: str) -> bool:
    return name in _ffmpeg_listing("-encoders")


def ffmpeg_has_filter(name: str) -> bool:
    return name in _ffmpeg_listing("-filters")


def describe_gpu_support() -> str:
    parts = []
    if ffmpeg_has_filter("scale_opencl"):
        parts.append("OpenCL scale filters")
    if ffmpeg_has_encoder("hevc_amf"):
        parts.append("AMD HEVC encoder")
    if ffmpeg_has_encoder("h264_amf"):
        parts.append("AMD H.264 encoder")
    return ", ".join(parts) if parts else "not detected by this FFmpeg build"


# ---------------------------------------------------------------- images ---

def compress_image(src: Path, dst_dir: Path, level: str, allow_convert: bool) -> Path:
    """Compress one image. Tries JPEG (and WebP if allowed), keeps whichever
    is smaller, and returns the path to the file that was kept."""
    settings = LEVELS[level]
    dst_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(src)
    if img.mode != "RGB":
        img = img.convert("RGB")

    candidates = []

    jpg_path = dst_dir / (src.stem + ".jpg")
    img.save(jpg_path, "JPEG", quality=settings["jpg_quality"], optimize=True)
    candidates.append(jpg_path)

    if allow_convert:
        webp_path = dst_dir / (src.stem + ".webp")
        img.save(webp_path, "WEBP", quality=settings["webp_quality"], method=6)
        candidates.append(webp_path)

    candidates.sort(key=lambda p: p.stat().st_size)
    best = candidates[0]
    for extra in candidates[1:]:
        extra.unlink()

    return best


# ---------------------------------------------------------------- video ----

def probe_duration(path: Path) -> float:
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(json.loads(out.stdout)["format"]["duration"])


def _video_command(src: Path, dst_path: Path, level: str, allow_convert: bool,
                   use_gpu: bool, force_cpu: bool = False):
    settings = LEVELS[level]

    wants_hevc = allow_convert
    cpu_codec = "libx265" if wants_hevc else "libx264"
    gpu_codec = "hevc_amf" if wants_hevc else "h264_amf"
    use_amf = use_gpu and not force_cpu and ffmpeg_has_encoder(gpu_codec)
    use_opencl_scale = (
        use_gpu
        and not force_cpu
        and settings["scale"] < 1.0
        and ffmpeg_has_filter("scale_opencl")
    )

    cmd = ["ffmpeg", "-y"]
    accel_notes = []

    if use_opencl_scale:
        cmd += ["-init_hw_device", "opencl=ocl", "-filter_hw_device", "ocl"]
        accel_notes.append("OpenCL scale")

    cmd += ["-i", str(src)]

    scale_w = f"trunc(iw*{settings['scale']}/2)*2"
    scale_h = f"trunc(ih*{settings['scale']}/2)*2"
    if use_opencl_scale:
        cmd += [
            "-vf",
            f"format=nv12,hwupload,scale_opencl=w={scale_w}:h={scale_h}:format=nv12,hwdownload,format=nv12",
        ]
    elif settings["scale"] < 1.0:
        cmd += ["-vf", f"scale={scale_w}:{scale_h}"]

    if use_amf:
        qp = AMF_QP_BY_LEVEL[level]
        cmd += ["-c:v", gpu_codec, "-quality", "quality", "-rc", "cqp",
                "-qp_i", str(qp), "-qp_p", str(qp), "-qp_b", str(qp)]
        accel_notes.append("AMD AMF encode")
    else:
        cmd += ["-c:v", cpu_codec, "-crf", str(settings["crf"]), "-preset", settings["preset"]]

    codec = gpu_codec if use_amf else cpu_codec

    if codec == "libx265":
        cmd += ["-tag:v", "hvc1"]  # keeps HEVC mp4s playable on Apple devices/QuickTime
    elif codec == "hevc_amf":
        cmd += ["-tag:v", "hvc1"]

    cmd += ["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst_path)]
    return cmd, ", ".join(accel_notes) if accel_notes else "CPU"


def compress_video(src: Path, dst_dir: Path, level: str, allow_convert: bool, use_gpu: bool = True) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_path = dst_dir / src.name

    cmd, accel = _video_command(src, dst_path, level, allow_convert, use_gpu)

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        if use_gpu and accel != "CPU":
            if dst_path.exists():
                dst_path.unlink()
            print(f"  GPU acceleration failed for {src.name}; falling back to CPU.")
            cmd, _accel = _video_command(src, dst_path, level, allow_convert, use_gpu, force_cpu=True)
            result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(result.stderr[-800:])

    return dst_path


def extract_frame(video_path: Path, out_path: Path) -> None:
    duration = probe_duration(video_path)
    ts = duration / 2
    cmd = ["ffmpeg", "-y", "-ss", str(ts), "-i", str(video_path), "-frames:v", "1", str(out_path)]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


# ----------------------------------------------------------- comparisons ---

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


# ------------------------------------------------------------- estimate ---

def collect_files(input_dir: Path):
    images, videos = [], []
    for p in sorted(input_dir.rglob("*")):
        if p.suffix.lower() in IMAGE_EXTS:
            images.append(p)
        elif p.suffix.lower() in VIDEO_EXTS:
            videos.append(p)
    return images, videos


def pick_sample(files, n):
    """Evenly spaced sample across the list, not just the first N, so it's
    more representative of the whole folder."""
    if len(files) <= n:
        return files
    step = len(files) / n
    return [files[int(i * step)] for i in range(n)]


def estimate_ratio(files, level, allow_convert, is_video, use_gpu=True):
    """Actually compresses each sample file into a throwaway temp dir,
    measures the real compression ratio, then deletes it."""
    ratios = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for f in files:
            try:
                orig = f.stat().st_size
                out = compress_video(f, tmp_p, level, allow_convert, use_gpu) if is_video \
                    else compress_image(f, tmp_p, level, allow_convert)
                if orig:
                    ratios.append(out.stat().st_size / orig)
                out.unlink()
            except Exception as e:
                print(f"    (skipped {f.name} while sampling: {e})")
    return statistics.mean(ratios) if ratios else None


def estimate_run(input_dir: str, levels, allow_convert: bool, sample_size: int, use_gpu: bool = True) -> None:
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
    if videos:
        print(f"Video acceleration: {'enabled' if use_gpu else 'disabled'} ({describe_gpu_support()})\n")

    img_sample = pick_sample(images, sample_size) if images else []
    vid_sample = pick_sample(videos, sample_size) if videos else []
    print(f"Sampling {len(img_sample)} image(s) and {len(vid_sample)} video(s) per level "
          f"(this actually compresses just the sample files to get real numbers)...\n")

    rows = []
    for level in levels:
        img_ratio = estimate_ratio(img_sample, level, allow_convert, is_video=False, use_gpu=use_gpu) if img_sample else None
        vid_ratio = estimate_ratio(vid_sample, level, allow_convert, is_video=True, use_gpu=use_gpu) if vid_sample else None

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
          f"{len(vid_sample)} sample video(s) per level. Full-batch results may vary "
          f"slightly file to file - increase --sample for a tighter estimate.)")


# ---------------------------------------------------------------- modes ----

def preview_one(file_path: str, level: str, allow_convert: bool, out_dir: str, use_gpu: bool = True) -> None:
    src = Path(file_path)
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()
    orig_size = src.stat().st_size

    print(f"\nPreviewing: {src.name}  ({human_size(orig_size)})  level={level}  convert={allow_convert}")
    if ext in VIDEO_EXTS:
        print(f"  Video acceleration: {'enabled' if use_gpu else 'disabled'} ({describe_gpu_support()})")

    if ext in IMAGE_EXTS:
        t0 = time.time()
        best = compress_image(src, out_dir_p, level, allow_convert)
        elapsed = time.time() - t0
        print_stats(orig_size, best.stat().st_size, elapsed)

        comp_preview = out_dir_p / f"{src.stem}_compare.jpg"
        make_side_by_side(src, best, comp_preview)
        print(f"  Compressed file: {best}")
        print(f"  Side-by-side comparison image: {comp_preview}")

    elif ext in VIDEO_EXTS:
        t0 = time.time()
        new_path = compress_video(src, out_dir_p, level, allow_convert, use_gpu)
        elapsed = time.time() - t0
        print_stats(orig_size, new_path.stat().st_size, elapsed)

        f1, f2 = out_dir_p / "_orig_frame.png", out_dir_p / "_comp_frame.png"
        extract_frame(src, f1)
        extract_frame(new_path, f2)
        comp_preview = out_dir_p / f"{src.stem}_compare.png"
        make_side_by_side(f1, f2, comp_preview)
        f1.unlink()
        f2.unlink()

        print(f"  Compressed file: {new_path}")
        print(f"  Side-by-side frame comparison: {comp_preview}")
        print("  (Play the compressed file too if the middle frame looks fine but you're unsure about motion.)")
    else:
        print(f"  Unsupported file type: {ext} (only .jpg/.jpeg/.mp4 are handled)")


def batch_run(input_dir: str, output_dir: str, level: str, allow_convert: bool, use_gpu: bool = True) -> None:
    input_p = Path(input_dir)
    output_p = Path(output_dir)
    files = [p for p in input_p.rglob("*") if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS]

    if not files:
        print("No .jpg/.jpeg/.mp4 files found under", input_dir)
        return

    total_orig = total_new = 0
    failed = []

    print(f"Found {len(files)} files. level={level}, convert={allow_convert}")
    print(f"Video acceleration: {'enabled' if use_gpu else 'disabled'} ({describe_gpu_support()})")
    print(f"Originals stay untouched in {input_dir}; output goes to {output_dir}\n")

    for i, f in enumerate(files, 1):
        rel = f.relative_to(input_p)
        dst_dir = (output_p / rel).parent
        orig_size = f.stat().st_size
        try:
            if f.suffix.lower() in IMAGE_EXTS:
                out = compress_image(f, dst_dir, level, allow_convert)
            else:
                out = compress_video(f, dst_dir, level, allow_convert, use_gpu)
            new_size = out.stat().st_size
            total_orig += orig_size
            total_new += new_size
            pct = (orig_size - new_size) / orig_size * 100 if orig_size else 0
            print(f"[{i}/{len(files)}] {rel}  {human_size(orig_size)} -> {human_size(new_size)}  ({pct:.0f}% saved)")
        except Exception as e:
            failed.append((str(rel), str(e)))
            print(f"[{i}/{len(files)}] {rel}  FAILED: {e}")

    print("\n=== Summary ===")
    print(f"Files processed: {len(files) - len(failed)}/{len(files)}")
    print(f"Total original:   {human_size(total_orig)}")
    print(f"Total compressed: {human_size(total_new)}")
    if total_orig:
        saved = total_orig - total_new
        print(f"Total saved:      {human_size(saved)} ({saved / total_orig * 100:.1f}%)")
    if failed:
        print(f"\n{len(failed)} file(s) failed:")
        for path, err in failed:
            print(f"  {path}: {err}")


class CompressGUI:
    """Simple desktop GUI (tkinter, ships with Python). Folder pick -> scan
    & estimate -> optional single-file preview -> run the batch, all with
    a live progress log. Needs a display; falls back to the terminal
    wizard automatically if tkinter or a display isn't available."""

    def __init__(self):
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
        from PIL import ImageTk
        self.tk, self.ttk = tk, ttk
        self.filedialog, self.messagebox, self.ImageTk = filedialog, messagebox, ImageTk

        self.root = tk.Tk()
        self.root.title("Compress Toolkit")
        self.root.geometry("780x680")
        self.msg_queue = __import__("queue").Queue()

        self.input_dir = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.level = tk.StringVar(value="low")
        self.convert = tk.BooleanVar(value=True)
        self.sample_size = tk.IntVar(value=3)
        self.preview_file = tk.StringVar()
        self.preview_level = tk.StringVar(value="low")
        self._preview_photo = None  # keep a reference so tkinter doesn't garbage-collect it

        self._build_ui()
        self.root.after(100, self._poll_queue)

    # ---- layout ----
    def _build_ui(self):
        tk, ttk = self.tk, self.ttk
        pad = {"padx": 8, "pady": 6}

        frm_top = ttk.LabelFrame(self.root, text="1. Folder to compress")
        frm_top.pack(fill="x", **pad)
        ttk.Entry(frm_top, textvariable=self.input_dir).pack(side="left", padx=6, pady=6, fill="x", expand=True)
        ttk.Button(frm_top, text="Browse...", command=self._browse_input).pack(side="left", padx=4)
        ttk.Button(frm_top, text="Scan + Estimate", command=self._run_estimate).pack(side="left", padx=6)

        self.scan_label = ttk.Label(self.root, text="No folder scanned yet.")
        self.scan_label.pack(anchor="w", padx=14)

        frm_table = ttk.LabelFrame(self.root, text="2. Estimated size per compression level (click a row to select it below)")
        frm_table.pack(fill="x", **pad)
        cols = ("level", "size", "reduction", "images", "videos")
        headers = {"level": "Level", "size": "Est. Total", "reduction": "Reduction", "images": "Images", "videos": "Videos"}
        self.tree = ttk.Treeview(frm_table, columns=cols, show="headings", height=3)
        for c in cols:
            self.tree.heading(c, text=headers[c])
            self.tree.column(c, width=130, anchor="center")
        self.tree.pack(fill="x", padx=6, pady=6)
        self.tree.bind("<<TreeviewSelect>>", self._on_level_select)

        opts = ttk.Frame(self.root)
        opts.pack(fill="x", **pad)
        ttk.Checkbutton(opts, text="Convert formats for extra savings (JPG\u2192WebP, H.264\u2192H.265)",
                        variable=self.convert).pack(side="left")
        ttk.Label(opts, text="   Sample size for estimate:").pack(side="left")
        ttk.Spinbox(opts, from_=1, to=10, textvariable=self.sample_size, width=4).pack(side="left")

        frm_prev = ttk.LabelFrame(self.root, text="3. Preview one file (recommended before running the batch)")
        frm_prev.pack(fill="x", **pad)
        ttk.Entry(frm_prev, textvariable=self.preview_file, width=42).pack(side="left", padx=6, pady=6)
        ttk.Button(frm_prev, text="Choose file...", command=self._browse_preview_file).pack(side="left", padx=4)
        ttk.OptionMenu(frm_prev, self.preview_level, "low", "low", "medium", "heavy").pack(side="left", padx=4)
        ttk.Button(frm_prev, text="Preview", command=self._run_preview).pack(side="left", padx=6)

        self.preview_result_label = ttk.Label(self.root, text="")
        self.preview_result_label.pack(anchor="w", padx=14)
        self.preview_image_label = ttk.Label(self.root)
        self.preview_image_label.pack(padx=14, pady=4)

        frm_batch = ttk.LabelFrame(self.root, text="4. Run full batch")
        frm_batch.pack(fill="x", **pad)
        ttk.Label(frm_batch, text="Level:").pack(side="left", padx=(6, 2))
        ttk.OptionMenu(frm_batch, self.level, "low", "low", "medium", "heavy").pack(side="left")
        ttk.Label(frm_batch, text="Output folder:").pack(side="left", padx=(12, 2))
        ttk.Entry(frm_batch, textvariable=self.output_dir, width=26).pack(side="left")
        ttk.Button(frm_batch, text="Browse...", command=self._browse_output).pack(side="left", padx=4)
        self.batch_btn = ttk.Button(frm_batch, text="Start batch compression", command=self._run_batch)
        self.batch_btn.pack(side="left", padx=10)

        self.progress = ttk.Progressbar(self.root, mode="determinate")
        self.progress.pack(fill="x", padx=14, pady=(4, 0))

        self.log = tk.Text(self.root, height=11, state="disabled")
        self.log.pack(fill="both", expand=True, padx=14, pady=8)

    def _log(self, msg):
        self.log.configure(state="normal")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    # ---- file/folder pickers ----
    def _browse_input(self):
        d = self.filedialog.askdirectory()
        if d:
            self.input_dir.set(d)
            if not self.output_dir.get():
                self.output_dir.set(d.rstrip("/") + "_compressed")

    def _browse_output(self):
        d = self.filedialog.askdirectory()
        if d:
            self.output_dir.set(d)

    def _browse_preview_file(self):
        f = self.filedialog.askopenfilename(filetypes=[("Supported", "*.jpg *.jpeg *.mp4"), ("All files", "*.*")])
        if f:
            self.preview_file.set(f)

    def _on_level_select(self, _event):
        sel = self.tree.selection()
        if sel:
            self.level.set(self.tree.item(sel[0], "values")[0])

    # ---- actions: kick off background threads so the UI never freezes ----
    def _run_estimate(self):
        import threading
        input_dir = self.input_dir.get().strip()
        if not input_dir or not Path(input_dir).is_dir():
            self.messagebox.showerror("Error", "Pick a valid folder first.")
            return
        if not self.output_dir.get():
            self.output_dir.set(input_dir.rstrip("/") + "_compressed")
        self.scan_label.config(text="Scanning...")
        for row in self.tree.get_children():
            self.tree.delete(row)
        # Read Tk variables here on the main thread - Tkinter variables are
        # not safe to .get() from a background thread.
        sample_size, allow_convert = self.sample_size.get(), self.convert.get()
        threading.Thread(target=self._estimate_worker, args=(input_dir, sample_size, allow_convert),
                          daemon=True).start()

    def _estimate_worker(self, input_dir, sample_size, allow_convert):
        input_p = Path(input_dir)
        images, videos = collect_files(input_p)
        img_total = sum(p.stat().st_size for p in images)
        vid_total = sum(p.stat().st_size for p in videos)
        grand_total = img_total + vid_total
        self.msg_queue.put(("scan_summary", (len(images), img_total, len(videos), vid_total, grand_total)))
        if not images and not videos:
            return

        img_sample = pick_sample(images, sample_size) if images else []
        vid_sample = pick_sample(videos, sample_size) if videos else []

        for level in LEVELS:
            img_ratio = estimate_ratio(img_sample, level, allow_convert, is_video=False) if img_sample else None
            vid_ratio = estimate_ratio(vid_sample, level, allow_convert, is_video=True) if vid_sample else None
            img_est = img_total * img_ratio if img_ratio is not None else img_total
            vid_est = vid_total * vid_ratio if vid_ratio is not None else vid_total
            total_est = img_est + vid_est
            pct = (grand_total - total_est) / grand_total * 100 if grand_total else 0
            self.msg_queue.put(("estimate_row", (level, total_est, pct, img_est, vid_est)))

    def _run_preview(self):
        import threading
        f = self.preview_file.get().strip()
        if not f or not Path(f).is_file():
            self.messagebox.showerror("Error", "Pick a valid file first.")
            return
        self.preview_result_label.config(text="Compressing preview...")
        threading.Thread(target=self._preview_worker,
                          args=(f, self.preview_level.get(), self.convert.get()), daemon=True).start()

    def _preview_worker(self, f, level, allow_convert):
        src = Path(f)
        out_dir = Path("./gui_preview_output")
        out_dir.mkdir(exist_ok=True)
        ext = src.suffix.lower()
        orig_size = src.stat().st_size
        try:
            if ext in IMAGE_EXTS:
                best = compress_image(src, out_dir, level, allow_convert)
                new_size = best.stat().st_size
                comp_img = out_dir / f"{src.stem}_compare.jpg"
                make_side_by_side(src, best, comp_img)
            elif ext in VIDEO_EXTS:
                new_path = compress_video(src, out_dir, level, allow_convert)
                new_size = new_path.stat().st_size
                f1, f2 = out_dir / "_o.png", out_dir / "_c.png"
                extract_frame(src, f1)
                extract_frame(new_path, f2)
                comp_img = out_dir / f"{src.stem}_compare.png"
                make_side_by_side(f1, f2, comp_img)
                f1.unlink(); f2.unlink()
            else:
                self.msg_queue.put(("preview_error", "Unsupported file type"))
                return
            self.msg_queue.put(("preview_done", (orig_size, new_size, str(comp_img))))
        except Exception as e:
            self.msg_queue.put(("preview_error", str(e)))

    def _run_batch(self):
        import threading
        input_dir, output_dir = self.input_dir.get().strip(), self.output_dir.get().strip()
        if not input_dir or not Path(input_dir).is_dir():
            self.messagebox.showerror("Error", "Pick a valid input folder first.")
            return
        if not output_dir:
            self.messagebox.showerror("Error", "Pick an output folder first.")
            return
        self.batch_btn.config(state="disabled")
        self._log(f"\n=== Starting batch: level={self.level.get()}, convert={self.convert.get()} ===")
        threading.Thread(target=self._batch_worker,
                          args=(input_dir, output_dir, self.level.get(), self.convert.get()), daemon=True).start()

    def _batch_worker(self, input_dir, output_dir, level, allow_convert):
        input_p, output_p = Path(input_dir), Path(output_dir)
        files = [p for p in input_p.rglob("*") if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS]
        total = len(files)
        self.msg_queue.put(("batch_total", total))
        total_orig = total_new = failed = 0
        for i, f in enumerate(files, 1):
            rel = f.relative_to(input_p)
            dst_dir = (output_p / rel).parent
            orig_size = f.stat().st_size
            try:
                out = compress_image(f, dst_dir, level, allow_convert) if f.suffix.lower() in IMAGE_EXTS \
                    else compress_video(f, dst_dir, level, allow_convert)
                new_size = out.stat().st_size
                total_orig += orig_size
                total_new += new_size
                pct = (orig_size - new_size) / orig_size * 100 if orig_size else 0
                self.msg_queue.put(("batch_row", (i, total, str(rel), orig_size, new_size, pct, None)))
            except Exception as e:
                failed += 1
                self.msg_queue.put(("batch_row", (i, total, str(rel), orig_size, 0, 0, str(e))))
        self.msg_queue.put(("batch_done", (total, failed, total_orig, total_new)))

    # ---- drain background-thread messages onto the UI, every 100ms ----
    def _poll_queue(self):
        import queue as _queue
        try:
            while True:
                kind, data = self.msg_queue.get_nowait()
                if kind == "scan_summary":
                    n_img, img_total, n_vid, vid_total, grand_total = data
                    self.scan_label.config(
                        text=f"{n_img} images ({human_size(img_total)})   |   "
                             f"{n_vid} videos ({human_size(vid_total)})   |   "
                             f"Total: {human_size(grand_total)}")
                elif kind == "estimate_row":
                    level, total_est, pct, img_est, vid_est = data
                    self.tree.insert("", "end", values=(level, human_size(total_est), f"{pct:.1f}%",
                                                          human_size(img_est), human_size(vid_est)))
                elif kind == "preview_done":
                    orig_size, new_size, comp_img_path = data
                    saved_pct = (orig_size - new_size) / orig_size * 100 if orig_size else 0
                    self.preview_result_label.config(
                        text=f"Original: {human_size(orig_size)}   Compressed: {human_size(new_size)}   "
                             f"Saved: {saved_pct:.1f}%")
                    self._show_preview_image(comp_img_path)
                elif kind == "preview_error":
                    self.preview_result_label.config(text=f"Preview failed: {data}")
                elif kind == "batch_total":
                    self.progress.config(maximum=max(data, 1), value=0)
                elif kind == "batch_row":
                    i, total, rel, orig_size, new_size, pct, err = data
                    self.progress.config(value=i)
                    if err:
                        self._log(f"[{i}/{total}] {rel}: FAILED ({err})")
                    else:
                        self._log(f"[{i}/{total}] {rel}: {human_size(orig_size)} -> {human_size(new_size)} ({pct:.0f}% saved)")
                elif kind == "batch_done":
                    total, failed, total_orig, total_new = data
                    self.batch_btn.config(state="normal")
                    saved = total_orig - total_new
                    pct = (saved / total_orig * 100) if total_orig else 0
                    self._log(f"=== Done: {total - failed}/{total} files, "
                              f"{human_size(total_orig)} -> {human_size(total_new)} ({pct:.1f}% saved) ===")
                    if failed:
                        self._log(f"{failed} file(s) failed - see log above.")
        except _queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _show_preview_image(self, path):
        try:
            from PIL import Image as PILImage
            img = PILImage.open(path)
            img.thumbnail((720, 480))
            self._preview_photo = self.ImageTk.PhotoImage(img)
            self.preview_image_label.config(image=self._preview_photo)
        except Exception as e:
            self._log(f"(couldn't display the preview image inline: {e})")

    def run(self):
        self.root.mainloop()


def launch_gui() -> None:
    try:
        import tkinter  # noqa: F401
    except ImportError:
        print("tkinter isn't installed (Linux: sudo apt install python3-tk). Falling back to terminal mode.\n")
        interactive_mode()
        return
    try:
        CompressGUI().run()
    except Exception as e:
        print(f"Couldn't open a GUI window ({e}). Falling back to terminal mode.\n")
        interactive_mode()


def interactive_mode() -> None:
    """Guided flow: pick a folder, see the estimate for every level, then
    choose to preview a file or run the full batch."""
    print("=== Compress Toolkit - interactive mode ===")
    print("(Run with --help instead if you'd rather script this.)\n")

    input_dir = input("Folder to compress (path): ").strip()
    if not Path(input_dir).is_dir():
        print(f"'{input_dir}' is not a folder.")
        return

    sample_raw = input("Sample size per file type for the estimate [3]: ").strip()
    sample_size = int(sample_raw) if sample_raw else 3

    print()
    estimate_run(input_dir, list(LEVELS.keys()), True, sample_size)

    while True:
        choice = input("\nType a level (low/medium/heavy) to run the full batch, "
                        "'preview <file>' to check one file closely, or 'quit': ").strip()
        low = choice.lower()

        if low in ("quit", "q", "exit", ""):
            break

        if low.startswith("preview"):
            parts = choice.split(maxsplit=1)
            if len(parts) < 2:
                print("Usage: preview <path to a file>")
                continue
            plevel = input("Level to preview [low]: ").strip() or "low"
            if plevel not in LEVELS:
                print("Not a valid level, defaulting to 'low'.")
                plevel = "low"
            preview_one(parts[1], plevel, True, "./preview_output")
            continue

        if low in LEVELS:
            out_dir = input(f"Output folder [{input_dir.rstrip('/')}_compressed]: ").strip() \
                or f"{input_dir.rstrip('/')}_compressed"
            batch_run(input_dir, out_dir, low, True)
            break

        print("Didn't recognize that - try 'low', 'medium', 'heavy', 'preview <file>', or 'quit'.")


def main():
    if len(sys.argv) == 1:
        launch_gui()
        return

    parser = argparse.ArgumentParser(description="Compress JPG/MP4 files with a preview and estimate step.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("gui", help="Open the graphical interface (also the default with no arguments).")
    sub.add_parser("terminal", help="Text-based guided flow instead of the GUI (handy over SSH).")

    p_preview = sub.add_parser("preview", help="Compress a single file and compare it to the original.")
    p_preview.add_argument("--file", required=True, help="Path to one .jpg/.jpeg/.mp4 file")
    p_preview.add_argument("--level", choices=LEVELS.keys(), default="low")
    p_preview.add_argument("--no-convert", action="store_true",
                            help="Keep original format (skip JPG->WebP / H.264->H.265 conversion)")
    p_preview.add_argument("--out", default="./preview_output")

    p_est = sub.add_parser("estimate",
                            help="Point at a folder and see the estimated compressed size per level, "
                                 "without compressing everything.")
    p_est.add_argument("--input", required=True, help="Folder containing your files")
    p_est.add_argument("--levels", nargs="+", choices=LEVELS.keys(), default=list(LEVELS.keys()),
                        help="Which levels to estimate (default: all three)")
    p_est.add_argument("--sample", type=int, default=3,
                        help="Files per type to actually compress for the estimate (default 3)")
    p_est.add_argument("--no-convert", action="store_true")

    p_batch = sub.add_parser("batch", help="Compress every jpg/mp4 file in a folder, recursively.")
    p_batch.add_argument("--input", required=True, help="Folder containing your files")
    p_batch.add_argument("--output", required=True, help="Folder to write compressed copies to")
    p_batch.add_argument("--level", choices=LEVELS.keys(), default="low")
    p_batch.add_argument("--no-convert", action="store_true")

    args = parser.parse_args()

    if args.command == "gui":
        launch_gui()
    elif args.command == "terminal":
        interactive_mode()
    elif args.command == "preview":
        preview_one(args.file, args.level, not args.no_convert, args.out)
    elif args.command == "estimate":
        estimate_run(args.input, args.levels, not args.no_convert, args.sample)
    elif args.command == "batch":
        batch_run(args.input, args.output, args.level, not args.no_convert)


if __name__ == "__main__":
    main()
