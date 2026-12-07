"""Desktop push-to-sign demo: python -m asl_translate.desktop."""
import argparse
import os
import queue
import threading
import time
from pathlib import Path

import cv2
from PIL import Image

from asl_translate.demo_inference import MODELS, translate_baseline, translate_deep

MIN_SECONDS = 0.5
MAX_SECONDS = 30
CAPTURE_FPS = 15


class Demo:
    """A Tk window whose camera and inference work run off the UI thread."""

    def __init__(self, root, camera=0, device="auto"):
        import tkinter as tk
        from tkinter import ttk

        from PIL import ImageTk

        self.image_tk = ImageTk
        self.root, self.camera, self.device = root, camera, device
        self.events = queue.Queue()
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.frames = []
        self.recording = False
        self.started = 0.0
        self.last_frame = 0.0
        self.latest = None
        self.processing = False
        self.camera_ready = False
        root.title("ASL translation demo")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.preview = ttk.Label(root, text="Opening camera…", anchor="center")
        self.preview.pack(padx=10, pady=10)
        controls = ttk.Frame(root)
        controls.pack(fill="x", padx=10)
        ttk.Label(controls, text="Model:").pack(side="left")
        self.model = tk.StringVar(value="Baseline")
        self.selector = ttk.Combobox(controls, textvariable=self.model, values=list(MODELS),
                                     state="readonly", width=20)
        self.selector.pack(side="left", padx=8)
        self.button = ttk.Button(controls, text="Start recording", command=self.toggle,
                                 state="disabled")
        self.button.pack(side="left")
        self.status = tk.StringVar(value="Opening camera…")
        ttk.Label(root, textvariable=self.status, wraplength=650).pack(fill="x", padx=10, pady=8)
        ttk.Label(root, text="Translation:").pack(anchor="w", padx=10)
        self.output = tk.StringVar(value="")
        ttk.Label(root, textvariable=self.output, wraplength=650, font=("TkDefaultFont", 16)).pack(
            anchor="w", padx=10, pady=(0, 12))
        threading.Thread(target=self.camera_loop, daemon=True).start()
        root.after(30, self.update)

    def camera_loop(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.camera)
            if not cap.isOpened():
                self.events.put(("error", "Could not open the camera. Check camera permissions and device."))
                return
            self.events.put(("camera", "Camera ready"))
            while not self.closed.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.events.put(("error", "Camera stopped delivering frames."))
                    return
                if frame.shape[1] > 960:
                    frame = cv2.resize(frame, (960, round(frame.shape[0] * 960 / frame.shape[1])))
                now = time.monotonic()
                with self.lock:
                    self.latest = frame
                    if self.recording and now - self.last_frame >= 1 / CAPTURE_FPS:
                        self.frames.append((now - self.started, frame.copy()))
                        self.last_frame = now
                        if now - self.started >= MAX_SECONDS:
                            self.recording = False
                            self.events.put(("limit", "Maximum recording length reached."))
        except Exception as exc:  # noqa: BLE001 - show camera failures in the window
            self.events.put(("error", f"Camera error: {exc}"))
        finally:
            if cap is not None:
                cap.release()

    def toggle(self):
        if self.processing:
            return
        with self.lock:
            active = self.recording
            if not active:
                self.frames = []
                self.started = time.monotonic()
                self.last_frame = 0.0
                self.recording = True
        if active:
            self.stop_recording()
        else:
            self.output.set("")
            self.selector.configure(state="disabled")
            self.button.configure(text="Stop recording")
            self.status.set("Recording… Press stop when you finish signing.")

    def stop_recording(self):
        with self.lock:
            self.recording = False
            frames, self.frames = self.frames, []
        self.button.configure(text="Start recording")
        if len(frames) < 2 or frames[-1][0] - frames[0][0] < MIN_SECONDS:
            self.status.set("Recording too short. Please try again.")
            self.selector.configure(state="readonly")
            return
        self.processing = True
        self.button.configure(state="disabled")
        self.status.set(f"Processing {self.model.get()}…")
        threading.Thread(target=self.translate, args=(frames, self.model.get())).start()

    def translate(self, frames, model):
        progress = lambda message: self.events.put(("progress", message))
        try:
            if model == "Baseline":
                text, times = translate_baseline(frames, self.device, progress)
            else:
                text, times = translate_deep(frames, model, self.device, self.closed, progress)
            self.events.put(("result", (text, times)))
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - keep the UI usable after failure
            self.events.put(("translation_error", str(exc)))

    def update(self):
        if self.closed.is_set():
            return
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "camera":
                    self.camera_ready = True
                    self.button.configure(state="normal")
                    self.status.set(value)
                elif kind == "limit":
                    self.stop_recording()
                elif kind == "progress":
                    self.status.set(value)
                elif kind == "error":
                    self.camera_ready = False
                    with self.lock:
                        self.recording = False
                        self.frames = []
                    self.selector.configure(state="readonly")
                    self.button.configure(state="disabled")
                    self.status.set(value)
                elif kind in ("result", "translation_error"):
                    self.processing = False
                    self.button.configure(state="normal" if self.camera_ready else "disabled")
                    self.selector.configure(state="readonly")
                    if kind == "result":
                        text, times = value
                        self.output.set(text or "(No words generated)")
                        note = " DEEP output is experimental." if self.model.get().startswith("DEEP") else ""
                        self.status.set("Finished. " + ", ".join(
                            f"{stage}: {seconds:.1f}s" for stage, seconds in times.items()) + note)
                    else:
                        self.status.set(f"Translation failed: {value}")
        except queue.Empty:
            pass
        with self.lock:
            frame = self.latest
        if frame is not None:
            rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image.thumbnail((800, 500))
            self.image = self.image_tk.PhotoImage(image=image)
            self.preview.configure(image=self.image, text="")
        self.root.after(30, self.update)

    def close(self):
        self.closed.set()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()
    # A locally provisioned Tcl/Tk can be used with Python builds that omit Tkinter.
    tk_lib = Path(__file__).resolve().parents[2] / ".venv/asl-tk-python/lib"
    if (tk_lib / "tcl9.0/init.tcl").is_file():
        os.environ.setdefault("TCL_LIBRARY", str(tk_lib / "tcl9.0"))
        os.environ.setdefault("TK_LIBRARY", str(tk_lib / "tk9.0"))
    try:
        import tkinter as tk
    except ImportError as exc:
        raise SystemExit("Tkinter is not installed for this Python. See the README setup instructions.") from exc
    root = tk.Tk()
    Demo(root, args.camera, args.device)
    root.mainloop()


if __name__ == "__main__":
    main()
