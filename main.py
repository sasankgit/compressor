#!/usr/bin/env python3
"""
main.py - Entry point with Ctrl+C handling, GPU-fallback, and image size-guard.

USAGE
-----
GUI (default):
    python3 main.py
    python3 main.py gui

Terminal wizard:
    python3 main.py terminal

Preview one file:
    python3 main.py preview --file photo.jpg --level low
    python3 main.py preview --file clip.mp4 --level medium

Estimate folder sizes:
    python3 main.py estimate --input ./photos --sample 3

Batch compress folder:
    python3 main.py batch --input ./photos --output ./photos_compressed --level low
"""

import argparse
import sys
import time
from pathlib import Path

from hardware import HardwareManager, human_size, LEVELS
from compression import (compress_image, compress_video, collect_files, extract_frame,
                         make_side_by_side, print_stats, estimate_run,
                         ParallelBatchCompressor, IMAGE_EXTS, VIDEO_EXTS,
                         install_sigint_handler, _shutdown_requested)


def preview_one(file_path: str, level: str, allow_convert: bool, out_dir: str, hw: HardwareManager) -> None:
    src = Path(file_path)
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()
    orig_size = src.stat().st_size

    print(f"\nPreviewing: {src.name}  ({human_size(orig_size)})  level={level}  convert={allow_convert}")
    print(f"Hardware: {hw.describe()}")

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
        encoders = hw.get_encoders(allow_convert)
        if not encoders:
            print("No video encoders available.")
            return
        enc = encoders[0]
        print(f"  Using encoder: {enc.name}")

        t0 = time.time()
        new_path = compress_video(src, out_dir_p, level, allow_convert, enc, hw)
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
    else:
        print(f"  Unsupported file type: {ext}")


def batch_run(input_dir: str, output_dir: str, level: str, allow_convert: bool, hw: HardwareManager) -> None:
    input_p = Path(input_dir)
    output_p = Path(output_dir)
    files = [p for p in input_p.rglob("*") if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS]

    if not files:
        print("No .jpg/.jpeg/.mp4 files found under", input_dir)
        return

    print(f"Found {len(files)} files. level={level}, convert={allow_convert}")
    print(f"Hardware: {hw.describe()}")
    print(f"Originals stay untouched in {input_dir}; output goes to {output_dir}\n")
    print("Press Ctrl+C at any time to gracefully stop.\n")

    compressor = ParallelBatchCompressor(hw)

    def progress_cb(idx, total, rel, orig, new, pct, err):
        if err:
            print(f"[{idx}/{total}] {rel}  FAILED: {err}", flush=True)
        else:
            print(f"[{idx}/{total}] {rel}  {human_size(orig)} -> {human_size(new)}  ({pct:.0f}% saved)", flush=True)

    t0 = time.time()
    processed, failed, total_orig, total_new = compressor.run_batch(
        files, input_p, output_p, level, allow_convert, progress_callback=progress_cb
    )
    elapsed = time.time() - t0

    if _shutdown_requested.is_set():
        print("\n=== INTERRUPTED ===")
    else:
        print("\n=== Summary ===")
    print(f"Files processed: {processed}/{len(files)}  ({failed} failed)")
    print(f"Total original:   {human_size(total_orig)}")
    print(f"Total compressed: {human_size(total_new)}")
    if total_orig:
        saved = total_orig - total_new
        print(f"Total saved:      {human_size(saved)} ({saved / total_orig * 100:.1f}%)")
    print(f"Elapsed time:     {elapsed:.1f}s")


def interactive_mode(hw: HardwareManager) -> None:
    print("=== Compress Toolkit - interactive mode ===")
    print(f"Detected: {hw.describe()}\n")

    input_dir = input("Folder to compress (path): ").strip()
    if not Path(input_dir).is_dir():
        print(f"'{input_dir}' is not a folder.")
        return

    sample_raw = input("Sample size per file type for the estimate [3]: ").strip()
    sample_size = int(sample_raw) if sample_raw else 3

    print()
    estimate_run(input_dir, list(LEVELS.keys()), True, sample_size, hw)

    while True:
        if _shutdown_requested.is_set():
            print("\nExiting.")
            break
        choice = input("\nType a level (low/medium/heavy) to run batch, "
                        "'preview <file>' to check one, or 'quit': ").strip()
        low = choice.lower()

        if low in ("quit", "q", "exit", ""):
            break

        if low.startswith("preview"):
            parts = choice.split(maxsplit=1)
            if len(parts) < 2:
                print("Usage: preview <path>")
                continue
            plevel = input("Level to preview [low]: ").strip() or "low"
            if plevel not in LEVELS:
                print("Invalid level, defaulting to 'low'.")
                plevel = "low"
            preview_one(parts[1], plevel, True, "./preview_output", hw)
            continue

        if low in LEVELS:
            out_dir = input(f"Output folder [{input_dir.rstrip('/')}_compressed]: ").strip() \
                or f"{input_dir.rstrip('/')}_compressed"
            batch_run(input_dir, out_dir, low, True, hw)
            break

        print("Unrecognized. Try 'low', 'medium', 'heavy', 'preview <file>', or 'quit'.")


def launch_gui(hw: HardwareManager):
    try:
        import tkinter  # noqa: F401
    except ImportError:
        print("tkinter isn't installed (Linux: sudo apt install python3-tk). Falling back to terminal mode.\n")
        interactive_mode(hw)
        return
    try:
        from gui import CompressGUI
        CompressGUI(hw).run()
    except Exception as e:
        print(f"Couldn't open GUI window ({e}). Falling back to terminal mode.\n")
        interactive_mode(hw)


def main():
    install_sigint_handler()
    hw = HardwareManager()

    if len(sys.argv) == 1:
        launch_gui(hw)
        return

    parser = argparse.ArgumentParser(description="Compress JPG/MP4 using all CPU/GPU resources.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("gui", help="Open graphical interface.")
    sub.add_parser("terminal", help="Text-based guided flow.")

    p_preview = sub.add_parser("preview", help="Compress a single file.")
    p_preview.add_argument("--file", required=True)
    p_preview.add_argument("--level", choices=LEVELS.keys(), default="low")
    p_preview.add_argument("--no-convert", action="store_true")
    p_preview.add_argument("--out", default="./preview_output")

    p_est = sub.add_parser("estimate", help="Estimate compressed sizes.")
    p_est.add_argument("--input", required=True)
    p_est.add_argument("--levels", nargs="+", choices=LEVELS.keys(), default=list(LEVELS.keys()))
    p_est.add_argument("--sample", type=int, default=3)
    p_est.add_argument("--no-convert", action="store_true")

    p_batch = sub.add_parser("batch", help="Compress entire folder recursively.")
    p_batch.add_argument("--input", required=True)
    p_batch.add_argument("--output", required=True)
    p_batch.add_argument("--level", choices=LEVELS.keys(), default="low")
    p_batch.add_argument("--no-convert", action="store_true")

    args = parser.parse_args()

    if args.command == "gui":
        launch_gui(hw)
    elif args.command == "terminal":
        interactive_mode(hw)
    elif args.command == "preview":
        preview_one(args.file, args.level, not args.no_convert, args.out, hw)
    elif args.command == "estimate":
        estimate_run(args.input, args.levels, not args.no_convert, args.sample, hw)
    elif args.command == "batch":
        batch_run(args.input, args.output, args.level, not args.no_convert, hw)


if __name__ == "__main__":
    main()