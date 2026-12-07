"""Desktop push-to-sign demo: python -m asl_translate.desktop."""
import argparse
import math
import os
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from asl_translate.cameras import camera_devices, camera_index, camera_inventory
from asl_translate.demo_inference import MODELS, translate_baseline, translate_deep
from asl_translate.features import LEFT_HAND, RIGHT_HAND
from asl_translate.pose import MediaPipeEstimator

MIN_SECONDS = 0.5
MAX_SECONDS = 30
CAPTURE_FPS = 15
CAMERA_READ_RETRIES = 10


def read_video(path, cancel):
    """Decode a short video into the timestamped frames used by the demo."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open this video file.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not determine the video's frame rate.")
        frames, index, next_sample = [], 0, 0.0
        while not cancel.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            timestamp = index / fps
            index += 1
            if timestamp >= MAX_SECONDS:
                raise ValueError(f"Video exceeds the {MAX_SECONDS}-second limit.")
            if timestamp + 1e-6 < next_sample:
                continue
            if frame.shape[1] > 960:
                frame = cv2.resize(frame, (960, round(frame.shape[0] * 960 / frame.shape[1])))
            frames.append((timestamp, frame))
            next_sample = (math.floor(timestamp * CAPTURE_FPS + 1e-6) + 1) / CAPTURE_FPS
        if cancel.is_set():
            raise RuntimeError("Video processing cancelled.")
        if len(frames) < 2 or (index - 1) / fps < MIN_SECONDS:
            raise ValueError("Video is too short. Please choose a clip at least 0.5 seconds long.")
        return frames
    finally:
        cap.release()

# Upper body and 21-point MediaPipe hands. Face landmarks are drawn as points.
BODY_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
              (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]


def draw_landmarks(frame, landmarks):
    """Draw the live MediaPipe estimate on its corresponding unmirrored BGR frame."""
    image = frame.copy()
    height, width = image.shape[:2]

    def draw(points, edges, color, radius):
        pixels = []
        for point in points:
            if np.isfinite(point[:2]).all() and 0 <= point[0] <= 1 and 0 <= point[1] <= 1:
                pixels.append((round(point[0] * (width - 1)), round(point[1] * (height - 1))))
            else:
                pixels.append(None)
        for a, b in edges:
            if pixels[a] is not None and pixels[b] is not None:
                cv2.line(image, pixels[a], pixels[b], color, 2, cv2.LINE_AA)
        for point in pixels:
            if point is not None:
                cv2.circle(image, point, radius, color, -1, cv2.LINE_AA)

    draw(landmarks[:33], BODY_EDGES, (255, 190, 0), 3)
    draw(landmarks[33:511], [], (0, 220, 255), 1)
    draw(landmarks[LEFT_HAND], HAND_EDGES, (0, 255, 0), 2)
    draw(landmarks[RIGHT_HAND], HAND_EDGES, (255, 100, 255), 2)
    return image


class Demo:
    """A Tk window whose camera and inference work run off the UI thread."""

    def __init__(self, root, camera=None, device="auto"):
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
        self.camera_name = f"Camera {camera}" if camera is not None else "Default camera"
        self.camera_choices = {}
        self.camera_changed = threading.Event()
        self.overlay_enabled = False
        self.overlay_frames = queue.Queue(maxsize=1)
        self.latest_overlay = None
        self.attention = None
        self.recorded_features = None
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
        self.video_button = ttk.Button(controls, text="Choose video…", command=self.choose_video)
        self.video_button.pack(side="left", padx=8)
        self.show_details = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text="Show pipeline", variable=self.show_details,
                        command=self.toggle_details).pack(side="left", padx=8)
        cameras = ttk.Frame(root)
        cameras.pack(fill="x", padx=10, pady=(6, 0))
        ttk.Label(cameras, text="Camera:").pack(side="left")
        self.camera_choice = tk.StringVar()
        self.camera_selector = ttk.Combobox(cameras, textvariable=self.camera_choice, width=32,
                                             state="readonly", postcommand=self.refresh_cameras)
        self.camera_selector.pack(side="left", padx=6)
        self.camera_button = ttk.Button(cameras, text="Switch / retry camera", command=self.switch_camera)
        self.camera_button.pack(side="left")
        self.status = tk.StringVar(value="Opening camera…")
        ttk.Label(root, textvariable=self.status, wraplength=650).pack(fill="x", padx=10, pady=8)
        ttk.Label(root, text="Translation:").pack(anchor="w", padx=10)
        self.output = tk.StringVar(value="")
        ttk.Label(root, textvariable=self.output, wraplength=650, font=("TkDefaultFont", 16)).pack(
            anchor="w", padx=10, pady=(0, 12))
        self.details_panel = ttk.Frame(root)
        ttk.Label(self.details_panel, wraplength=700, text=(
            "Live MediaPipe estimate: face yellow, body blue, hands green/pink. "
            "The baseline uses body and hands; DEEP uses separate pose and image-crop features. "
            "Enable this view before recording to review the actual detections afterward."
        )).pack(anchor="w")
        self.review_button = ttk.Button(self.details_panel, text="Review recorded features",
                                        command=self.review_features, state="disabled")
        self.review_button.pack(anchor="w", pady=(5, 0))
        self.word = tk.StringVar()
        self.word_selector = ttk.Combobox(self.details_panel, textvariable=self.word,
                                           state="disabled", width=25)
        self.word_selector.pack(anchor="w", pady=(5, 0))
        self.word_selector.bind("<<ComboboxSelected>>", self.show_attention)
        self.attention_label = tk.StringVar(value="Baseline attention is available after translation.")
        ttk.Label(self.details_panel, textvariable=self.attention_label, wraplength=700).pack(anchor="w")
        self.refresh_cameras(initial=True)
        threading.Thread(target=self.camera_loop, daemon=True).start()
        threading.Thread(target=self.overlay_loop, daemon=True).start()
        root.after(30, self.update)

    def camera_controls(self, enabled):
        self.camera_selector.configure(state="readonly" if enabled else "disabled")
        self.camera_button.configure(state="normal" if enabled else "disabled")

    def refresh_cameras(self, initial=False):
        """Refresh names without opening or interrupting any camera."""
        previous = self.camera_choices.get(self.camera_choice.get())
        try:
            if initial and self.camera is None:
                devices, preferred = camera_inventory()
            else:
                devices, preferred = camera_devices(), None
        except (OSError, ValueError, AttributeError):
            devices, preferred = [], None
        # Numeric fallback keeps the existing non-macOS CLI usable when names are unavailable.
        if not devices:
            devices = [(index, f"Camera {index}") for index in range(10)]
        choices = {}
        for identifier, name in devices:
            label, number = name, 2
            while label in choices:
                label, number = f"{name} ({number})", number + 1
            choices[label] = identifier
        self.camera_choices = choices
        self.camera_selector.configure(values=list(choices))
        if initial and self.camera is None:
            wanted = preferred if any(identifier == preferred for identifier, _ in devices) else devices[0][0]
        else:
            wanted = previous if previous is not None else (devices[self.camera][0]
                                                            if initial and isinstance(self.camera, int)
                                                            and 0 <= self.camera < len(devices) else None)
        label = next((name for name, identifier in choices.items() if identifier == wanted), "")
        self.camera_choice.set(label)
        if initial and label:
            self.camera, self.camera_name = wanted, label

    def switch_camera(self):
        """Ask the camera worker to release its device and open the selected one."""
        if self.recording or self.processing:
            return
        label = self.camera_choice.get()
        if label not in self.camera_choices:
            self.status.set("Select an available camera, then retry.")
            return
        self.camera = self.camera_choices[label]
        self.camera_name = label
        self.camera_ready = False
        self.button.configure(state="disabled")
        self.status.set(f"Opening {label}…")
        with self.lock:
            self.latest = self.latest_overlay = None
        self.preview.configure(image="", text="Opening camera…")
        self.camera_changed.set()

    def toggle_details(self):
        self.overlay_enabled = self.show_details.get()
        if self.overlay_enabled:
            self.details_panel.pack(fill="x", padx=10, pady=(0, 10))
        else:
            self.details_panel.pack_forget()
            with self.lock:
                self.latest_overlay = None

    def overlay_loop(self):
        """Run the separate preview estimator without blocking camera or Tk."""
        landmarker = None
        try:
            while not self.closed.is_set():
                try:
                    frame, timestamp = self.overlay_frames.get(timeout=0.2)
                except queue.Empty:
                    continue
                if not self.overlay_enabled:
                    continue
                if landmarker is None:
                    import mediapipe as mp
                    landmarker = MediaPipeEstimator._make_landmarker()
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                landmarks = MediaPipeEstimator.to_array(
                    landmarker.detect_for_video(image, timestamp))
                rendered = draw_landmarks(frame, landmarks)
                with self.lock:
                    if self.overlay_enabled:
                        self.latest_overlay = rendered
        except Exception as exc:  # noqa: BLE001 - report preview failures in the window
            self.events.put(("overlay_error", str(exc)))
        finally:
            if landmarker is not None:
                landmarker.close()

    def show_attention(self, _event=None):
        if self.attention is None:
            return
        explanation, timestamps = self.attention
        index = self.word_selector.current()
        if 0 <= index < len(explanation.words) and len(timestamps):
            frame = int(np.argmax(explanation.attention[index]))
            self.attention_label.set(f"Attention peak: ~{timestamps[frame]:.2f}s. "
                                     "Approximate model focus, not a sign-to-word alignment.")

    def review_features(self):
        """Replay the extracted landmarks on the frames used by preprocessing."""
        import tkinter as tk
        from tkinter import ttk

        if not self.recorded_features:
            return
        frames, caption = self.recorded_features
        window = tk.Toplevel(self.root)
        window.title("Recorded feature review")
        ttk.Label(window, text=caption, wraplength=640).pack(padx=8, pady=8)
        display = ttk.Label(window)
        display.pack(padx=8, pady=8)
        crop_labels = []
        if len(frames[0]) == 4:
            crops = ttk.Frame(window)
            crops.pack(padx=8, pady=4)
            for title in ("Face crop", "Hand crop 1", "Hand crop 2"):
                panel = ttk.Frame(crops)
                panel.pack(side="left", padx=6)
                ttk.Label(panel, text=title).pack()
                label = ttk.Label(panel, anchor="center", width=20)
                label.pack()
                crop_labels.append(label)
            ttk.Label(window, text="Crops shown in original orientation; black can indicate a missing hand.",
                      wraplength=640).pack(padx=8)
        position = tk.StringVar()
        ttk.Label(window, textvariable=position).pack(pady=(0, 8))

        def show(index):
            if not window.winfo_exists():
                return
            timestamp, frame, landmarks = frames[index][:3]
            image = cv2.cvtColor(cv2.flip(draw_landmarks(frame, landmarks), 1), cv2.COLOR_BGR2RGB)
            display.image = self.image_tk.PhotoImage(image=Image.fromarray(image))
            display.configure(image=display.image)
            if crop_labels:
                for label, crop in zip(crop_labels, frames[index][3]):
                    if crop is None:
                        label.configure(image="", text="Unavailable")
                    else:
                        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                        label.image = self.image_tk.PhotoImage(image=Image.fromarray(rgb))
                        label.configure(image=label.image, text="")
            position.set(f"{timestamp:.2f}s / {frames[-1][0]:.2f}s")
            next_index = (index + 1) % len(frames)
            delay = 67 if next_index == 0 else max(1, round((frames[next_index][0] - timestamp) * 1000))
            window.after(delay, show, next_index)

        show(0)

    def camera_loop(self):
        """Own one camera at a time and tolerate brief interruptions in its frame stream."""
        while not self.closed.is_set():
            self.camera_changed.clear()
            selected = self.camera
            name = getattr(self, "camera_name", f"Camera {selected}")
            cap = None
            try:
                index = camera_index(selected)
                cap = cv2.VideoCapture(index)
                if not cap.isOpened():
                    raise RuntimeError(f"Could not open {name}")
                failures, ready = 0, False
                while not self.closed.is_set() and not self.camera_changed.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        failures += 1
                        if failures >= CAMERA_READ_RETRIES:
                            raise RuntimeError(f"{name} stopped delivering frames")
                        self.camera_changed.wait(0.15)
                        continue
                    failures = 0
                    if not ready:
                        ready = True
                        self.events.put(("camera", selected))
                    if frame.shape[1] > 960:
                        frame = cv2.resize(frame, (960, round(frame.shape[0] * 960 / frame.shape[1])))
                    now = time.monotonic()
                    if self.overlay_enabled:
                        try:
                            self.overlay_frames.put_nowait((frame.copy(), int(now * 1000)))
                        except queue.Full:
                            pass
                    with self.lock:
                        self.latest = frame
                        if self.recording and now - self.last_frame >= 1 / CAPTURE_FPS:
                            self.frames.append((now - self.started, frame.copy()))
                            self.last_frame = now
                            if now - self.started >= MAX_SECONDS:
                                self.recording = False
                                self.events.put(("limit", "Maximum recording length reached."))
            except Exception as exc:  # noqa: BLE001 - report camera errors and allow retry
                message = f"{exc}. Another app may be using it; retry or choose a different camera."
                self.events.put(("error", (selected, message)))
            finally:
                if cap is not None:
                    cap.release()
            while not self.closed.is_set() and not self.camera_changed.wait(0.2):
                pass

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
            self.attention = None
            self.recorded_features = None
            self.review_button.configure(state="disabled")
            self.word_selector.configure(values=[], state="disabled")
            self.word.set("")
            self.attention_label.set("Baseline attention is available after translation.")
            self.selector.configure(state="disabled")
            self.video_button.configure(state="disabled")
            self.camera_controls(False)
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
            self.camera_controls(True)
            self.video_button.configure(state="normal")
            self.button.configure(state="normal" if self.camera_ready else "disabled")
            return
        self.processing = True
        self.button.configure(state="disabled")
        self.status.set(f"Processing {self.model.get()}…")
        threading.Thread(target=self.translate,
                         args=(frames, self.model.get(), self.show_details.get())).start()

    def choose_video(self):
        """Select a video and translate it without needing a camera."""
        from tkinter import filedialog

        if self.processing or self.recording:
            return
        path = filedialog.askopenfilename(
            title="Choose a video to translate",
            filetypes=[("Video files", "*.mp4 *.mov *.m4v *.avi *.mkv"), ("All files", "*")])
        if not path:
            return
        self.processing = True
        self.output.set("")
        self.attention = self.recorded_features = None
        self.review_button.configure(state="disabled")
        self.word_selector.configure(values=[], state="disabled")
        self.word.set("")
        self.attention_label.set("Baseline attention is available after translation.")
        self.selector.configure(state="disabled")
        self.button.configure(state="disabled")
        self.video_button.configure(state="disabled")
        self.camera_controls(False)
        self.status.set(f"Reading {Path(path).name}…")
        threading.Thread(target=self.translate_video,
                         args=(path, self.model.get(), self.show_details.get()), daemon=True).start()

    def translate_video(self, path, model, collect_features):
        try:
            frames = read_video(path, self.closed)
            self.translate(frames, model, collect_features)
        except Exception as exc:  # noqa: BLE001 - show file errors in the window
            self.events.put(("translation_error", str(exc)))

    def translate(self, frames, model, collect_features=False):
        progress = lambda message: self.events.put(("progress", message))
        details = lambda explanation, timestamps: self.events.put(("attention", (explanation, timestamps)))
        features = (lambda review, caption: self.events.put(("features", (review, caption)))) \
            if collect_features else None
        try:
            if model == "Baseline":
                text, times = translate_baseline(frames, self.device, progress, details, features)
            else:
                text, times = translate_deep(frames, model, self.device, self.closed, progress, features)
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
                    if value != self.camera:
                        continue
                    self.camera_ready = True
                    if not self.processing:
                        self.button.configure(state="normal")
                        self.status.set(f"{self.camera_name} ready")
                elif kind == "limit":
                    self.stop_recording()
                elif kind == "progress":
                    self.status.set(value)
                elif kind == "attention":
                    self.attention = value
                    explanation, _ = value
                    self.word_selector.configure(values=explanation.words,
                                                 state="readonly" if explanation.words else "disabled")
                    if explanation.words:
                        self.word_selector.current(0)
                        self.show_attention()
                elif kind == "features":
                    self.recorded_features = value
                    self.review_button.configure(state="normal")
                elif kind == "overlay_error":
                    self.show_details.set(False)
                    self.toggle_details()
                    self.status.set(f"Landmark preview failed: {value}")
                elif kind == "error":
                    index, message = value
                    if index != self.camera:
                        continue
                    self.camera_ready = False
                    with self.lock:
                        active = self.recording
                        self.latest = self.latest_overlay = None
                    self.preview.configure(image="", text="Camera unavailable")
                    if active:
                        self.status.set(message + " Stop recording to translate captured frames.")
                    else:
                        self.button.configure(state="disabled")
                        if not getattr(self, "processing", False):
                            self.status.set(message)
                elif kind in ("result", "translation_error"):
                    self.processing = False
                    self.button.configure(state="normal" if self.camera_ready else "disabled")
                    self.video_button.configure(state="normal")
                    self.selector.configure(state="readonly")
                    self.camera_controls(True)
                    if kind == "result":
                        text, times = value
                        self.output.set(text or "(No words generated)")
                        if self.model.get().startswith("DEEP"):
                            self.attention_label.set("Word attention is not available for DEEP.")
                        note = " DEEP output is experimental." if self.model.get().startswith("DEEP") else ""
                        self.status.set("Finished. " + ", ".join(
                            f"{stage}: {seconds:.1f}s" for stage, seconds in times.items()) + note)
                    else:
                        self.status.set(f"Translation failed: {value}")
        except queue.Empty:
            pass
        with self.lock:
            frame = self.latest_overlay if self.overlay_enabled and self.latest_overlay is not None else self.latest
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
    parser.add_argument("--camera", type=int, default=None, help="camera index (default: macOS default)")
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
