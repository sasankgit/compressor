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
import json
import subprocess
import sys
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


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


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


def compress_video(src: Path, dst_dir: Path, level: str, allow_convert: bool) -> Path:
    settings = LEVELS[level]
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_path = dst_dir / src.name

    codec = "libx265" if allow_convert else "libx264"
    cmd = ["ffmpeg", "-y", "-i", str(src), "-c:v", codec, "-crf", str(settings["crf"]),
           "-preset", settings["preset"]]

    if codec == "libx265":
        cmd += ["-tag:v", "hvc1"]  # keeps HEVC mp4s playable on Apple devices/QuickTime

    if settings["scale"] < 1.0:
        cmd += ["-vf", f"scale=trunc(iw*{settings['scale']}/2)*2:trunc(ih*{settings['scale']}/2)*2"]

    cmd += ["-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(dst_path)]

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


# ---------------------------------------------------------------- modes ----

def preview_one(file_path: str, level: str, allow_convert: bool, out_dir: str) -> None:
    src = Path(file_path)
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()
    orig_size = src.stat().st_size

    print(f"\nPreviewing: {src.name}  ({human_size(orig_size)})  level={level}  convert={allow_convert}")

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
        new_path = compress_video(src, out_dir_p, level, allow_convert)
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


def batch_run(input_dir: str, output_dir: str, level: str, allow_convert: bool) -> None:
    input_p = Path(input_dir)
    output_p = Path(output_dir)
    files = [p for p in input_p.rglob("*") if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS]

    if not files:
        print("No .jpg/.jpeg/.mp4 files found under", input_dir)
        return

    total_orig = total_new = 0
    failed = []

    print(f"Found {len(files)} files. level={level}, convert={allow_convert}")
    print(f"Originals stay untouched in {input_dir}; output goes to {output_dir}\n")

    for i, f in enumerate(files, 1):
        rel = f.relative_to(input_p)
        dst_dir = (output_p / rel).parent
        orig_size = f.stat().st_size
        try:
            if f.suffix.lower() in IMAGE_EXTS:
                out = compress_image(f, dst_dir, level, allow_convert)
            else:
                out = compress_video(f, dst_dir, level, allow_convert)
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


def main():
    parser = argparse.ArgumentParser(description="Compress JPG/MP4 files with a preview step.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_preview = sub.add_parser("preview", help="Compress a single file and compare it to the original.")
    p_preview.add_argument("--file", required=True, help="Path to one .jpg/.jpeg/.mp4 file")
    p_preview.add_argument("--level", choices=LEVELS.keys(), default="low")
    p_preview.add_argument("--no-convert", action="store_true",
                            help="Keep original format (skip JPG->WebP / H.264->H.265 conversion)")
    p_preview.add_argument("--out", default="./preview_output")

    p_batch = sub.add_parser("batch", help="Compress every jpg/mp4 file in a folder, recursively.")
    p_batch.add_argument("--input", required=True, help="Folder containing your files")
    p_batch.add_argument("--output", required=True, help="Folder to write compressed copies to")
    p_batch.add_argument("--level", choices=LEVELS.keys(), default="low")
    p_batch.add_argument("--no-convert", action="store_true")

    args = parser.parse_args()

    if args.command == "preview":
        preview_one(args.file, args.level, not args.no_convert, args.out)
    elif args.command == "batch":
        batch_run(args.input, args.output, args.level, not args.no_convert)


if __name__ == "__main__":
    main()