#!/usr/bin/env python3
"""
gui.py - Tkinter GUI with Ctrl+C handling and GPU-fallback logging.
"""

import queue
import threading
from pathlib import Path

from hardware import HardwareManager, human_size
from compression import (ParallelBatchCompressor, compress_image, compress_video,
                         collect_files, extract_frame, make_side_by_side,
                         install_sigint_handler, _shutdown_requested)


class CompressGUI:
    def __init__(self, hw: HardwareManager):
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
        from PIL import ImageTk
        self.tk, self.ttk = tk, ttk
        self.filedialog, self.messagebox, self.ImageTk = filedialog, messagebox, ImageTk

        self.hw = hw
        self.root = tk.Tk()
        self.root.title("Compress Toolkit")
        self.root.geometry("820x720")
        self.msg_queue = queue.Queue()

        self.input_dir = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.level = tk.StringVar(value="low")
        self.convert = tk.BooleanVar(value=True)
        self.sample_size = tk.IntVar(value=3)
        self.preview_file = tk.StringVar()
        self.preview_level = tk.StringVar(value="low")
        self._preview_photo = None

        self._build_ui()
        self.root.after(100, self._poll_queue)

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

        hw_info = ttk.Label(self.root, text=f"Hardware: {self.hw.describe()}", foreground="gray")
        hw_info.pack(anchor="w", padx=14)

        frm_table = ttk.LabelFrame(self.root, text="2. Estimated size per level (click row to select)")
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
        ttk.Checkbutton(opts, text="Convert formats (JPG\u2192WebP, H.264\u2192H.265)",
                        variable=self.convert).pack(side="left")
        ttk.Label(opts, text="   Sample size:").pack(side="left")
        ttk.Spinbox(opts, from_=1, to=10, textvariable=self.sample_size, width=4).pack(side="left")

        frm_prev = ttk.LabelFrame(self.root, text="3. Preview one file")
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

    def _run_estimate(self):
        input_dir = self.input_dir.get().strip()
        if not input_dir or not Path(input_dir).is_dir():
            self.messagebox.showerror("Error", "Pick a valid folder first.")
            return
        if not self.output_dir.get():
            self.output_dir.set(input_dir.rstrip("/") + "_compressed")
        self.scan_label.config(text="Scanning...")
        for row in self.tree.get_children():
            self.tree.delete(row)
        sample_size, allow_convert = self.sample_size.get(), self.convert.get()
        threading.Thread(target=self._estimate_worker, args=(input_dir, sample_size, allow_convert),
                         daemon=True).start()

    def _estimate_worker(self, input_dir, sample_size, allow_convert):
        from compression import collect_files, pick_sample, estimate_ratio, human_size
        from hardware import LEVELS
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
            if _shutdown_requested.is_set():
                break
            img_ratio = estimate_ratio(img_sample, level, allow_convert, False, self.hw) if img_sample else None
            vid_ratio = estimate_ratio(vid_sample, level, allow_convert, True, self.hw) if vid_sample else None
            img_est = img_total * img_ratio if img_ratio is not None else img_total
            vid_est = vid_total * vid_ratio if vid_ratio is not None else vid_total
            total_est = img_est + vid_est
            pct = (grand_total - total_est) / grand_total * 100 if grand_total else 0
            self.msg_queue.put(("estimate_row", (level, total_est, pct, img_est, vid_est)))

    def _run_preview(self):
        f = self.preview_file.get().strip()
        if not f or not Path(f).is_file():
            self.messagebox.showerror("Error", "Pick a valid file first.")
            return
        self.preview_result_label.config(text="Compressing preview...")
        threading.Thread(target=self._preview_worker,
                         args=(f, self.preview_level.get(), self.convert.get()), daemon=True).start()

    def _preview_worker(self, f, level, allow_convert):
        from compression import IMAGE_EXTS, VIDEO_EXTS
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
                enc = self.hw.get_encoders(allow_convert)[0]
                new_path = compress_video(src, out_dir, level, allow_convert, enc, self.hw)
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
        input_dir = self.input_dir.get().strip()
        output_dir = self.output_dir.get().strip()
        if not input_dir or not Path(input_dir).is_dir():
            self.messagebox.showerror("Error", "Pick a valid input folder first.")
            return
        if not output_dir:
            self.messagebox.showerror("Error", "Pick an output folder first.")
            return
        self.batch_btn.config(state="disabled")
        self._log(f"\n=== Starting batch: level={self.level.get()}, convert={self.convert.get()} ===")
        self._log(f"Using hardware: {self.hw.describe()}")
        threading.Thread(target=self._batch_worker,
                         args=(input_dir, output_dir, self.level.get(), self.convert.get()), daemon=True).start()

    def _batch_worker(self, input_dir, output_dir, level, allow_convert):
        from compression import collect_files
        input_p, output_p = Path(input_dir), Path(output_dir)
        files = [p for p in input_p.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".mp4"}]
        total = len(files)
        self.msg_queue.put(("batch_total", total))

        compressor = ParallelBatchCompressor(self.hw)

        def cb(idx, tot, rel, orig, new, pct, err):
            self.msg_queue.put(("batch_row", (idx, tot, rel, orig, new, pct, err)))

        try:
            processed, failed, total_orig, total_new = compressor.run_batch(
                files, input_p, output_p, level, allow_convert, progress_callback=cb
            )
            self.msg_queue.put(("batch_done", (total, failed, total_orig, total_new)))
        except Exception as exc:
            self.msg_queue.put(("batch_error", str(exc)))

    def _poll_queue(self):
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
                elif kind == "batch_error":
                    self.batch_btn.config(state="normal")
                    self._log(f"=== Batch failed: {data} ===")
                elif kind == "batch_done":
                    total, failed, total_orig, total_new = data
                    self.batch_btn.config(state="normal")
                    saved = total_orig - total_new
                    pct = (saved / total_orig * 100) if total_orig else 0
                    self._log(f"=== Done: {total - failed}/{total} files, "
                              f"{human_size(total_orig)} -> {human_size(total_new)} ({pct:.1f}% saved) ===")
                    if failed:
                        self._log(f"{failed} file(s) failed - see log above.")
        except queue.Empty:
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
            self._log(f"(couldn't display preview image: {e})")

    def run(self):
        self.root.mainloop()