"""Live lip reading from the webcam. No audio is used.

    python live.py                     webcam
    python live.py --video clip.mp4    run a file through the same pipeline

Keys: SPACE start/stop a sentence by hand, +/- sensitivity, c clear, q quit
"""
import argparse
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

from lipread.mouth import FaceTracker, TalkDetector, crop_mouths

FPS = 25            # rate the model was trained at
PRE_ROLL = 0.5      # seconds kept from before the lips started moving
POST_ROLL = 0.3
MIN_SECONDS = 1.0   # shorter movements are ignored (smiles, swallowing)
MAX_SECONDS = 10.0  # a longer sentence is cut here so memory and delay stay bounded
MIN_FPS = 20        # below this the lips move too far between frames
MIN_EYE_DIST = 45   # pixels between the eyes; smaller means the mouth is blurry
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Reader(threading.Thread):
    """Runs the model off the camera thread so the picture never freezes."""

    def __init__(self, device, beam):
        super().__init__(daemon=True)
        self.device, self.beam = device, beam
        self.jobs = queue.Queue()
        self.lines = deque(maxlen=50)
        self.partial = ""
        self.error = None
        self.ready = threading.Event()

    def run(self):
        try:
            from lipread.model import LipReader
            model = LipReader(self.device, self.beam)
            print(f"Model ready on {model.device}", flush=True)
            self.ready.set()
            while True:
                frames, final = self.jobs.get()
                start = time.time()
                text = model(crop_mouths(*resample(frames)))
                if final:
                    self.partial = ""
                    if text:
                        self.lines.append(text)
                    secs = frames[-1][0] - frames[0][0]
                    print(f"> {text}   [{secs:.1f}s clip, read in {time.time() - start:.1f}s]", flush=True)
                else:
                    self.partial = text
                self.jobs.task_done()
        except Exception as e:  # shown by the main thread, which then exits
            self.error = e
            self.ready.set()

    def idle(self):
        return self.ready.is_set() and self.jobs.unfinished_tasks == 0


def resample(frames):
    """Cameras rarely run at exactly 25 fps, so pick the nearest frame for each 1/25 s step."""
    times = np.array([f[0] for f in frames])
    grid = np.arange(times[0], times[-1] + 1e-6, 1 / FPS)
    right = np.clip(np.searchsorted(times, grid), 1, len(times) - 1)
    idx = np.where(grid - times[right - 1] <= times[right] - grid, right - 1, right)
    return [frames[i][1] for i in idx], [frames[i][2] for i in idx]


class Sentences:
    """Collects frames and hands complete sentences to the reader."""

    def __init__(self, reader, detector):
        self.reader, self.detector = reader, detector
        self.frames = deque()
        self.start = None
        self.manual = False
        self.last_partial = 0.0

    def add(self, t, gray, face):
        talking = self.detector.update(t, face[2] if face else None) or self.manual
        if face is not None:
            self.frames.append((t, gray, face[0], self.detector.level))

        if self.start is None:
            while self.frames and t - self.frames[0][0] > PRE_ROLL:
                self.frames.popleft()
            if talking:
                self.start = self.last_partial = t
        elif not talking:
            self.finish(self.detector.last_motion + POST_ROLL)
        elif self.frames and t - self.frames[0][0] > MAX_SECONDS:
            self.split(t)
        elif t - self.last_partial > 1.0 and t - self.start > 1.5 and self.reader.idle():
            self.last_partial = t
            self.send(list(self.frames), final=False)

    def split(self, t):
        """Cut non-stop speech where the lips were stillest, and keep the rest for the next piece."""
        recent = [f for f in self.frames if f[0] > t - 4]
        # The level looks back over a window, so the pause itself is half a window earlier.
        cut = min(recent, key=lambda f: f[3])[0] - self.detector.window / 2 if recent else t
        rest = [f for f in self.frames if f[0] > cut]
        self.finish(cut)
        self.frames.extend(rest)
        self.start = self.last_partial = t

    def finish(self, end):
        clip = [f for f in self.frames if f[0] <= end]
        self.start = None
        self.frames.clear()
        self.send(clip, final=True)

    def send(self, clip, final):
        if len(clip) >= 10 and clip[-1][0] - clip[0][0] >= MIN_SECONDS:
            self.reader.jobs.put((clip, final))
        elif final:
            self.reader.partial = ""

    def toggle(self, t):
        self.manual = not self.manual
        if not self.manual and self.start is not None:
            self.detector.talking = False
            self.detector.shapes.clear()
            self.finish(t)


def wrap(text, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and cv2.getTextSize(trial, FONT, 0.7, 2)[0][0] > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line] if line else lines


def picture_problem(face, times):
    """The most common reasons for bad results, in words the user can act on."""
    if len(times) > 15 and (len(times) - 1) / (times[-1] - times[0]) < MIN_FPS:
        return "Camera is slow: add more light"
    if face is not None and np.linalg.norm(face[0][1] - face[0][0]) < MIN_EYE_DIST:
        return "Move closer to the camera"
    return None


def draw(frame, face, sentences, reader, problem=None):
    if face is not None:
        color = (80, 220, 80) if sentences.start is not None else (200, 200, 200)
        cv2.polylines(frame, [face[1].astype(np.int32)], True, color, 2)
    view = cv2.flip(frame, 1)
    h, w = view.shape[:2]

    if not reader.ready.is_set():
        status = "Loading model..."
    elif face is None:
        status = "No face found"
    elif sentences.start is not None:
        status = "Reading (SPACE to stop)" if sentences.manual else "Reading"
    elif not reader.idle():
        status = "Working..."
    else:
        status = "Ready: start talking"
    if problem and face is not None:
        status = problem
    cv2.rectangle(view, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(view, status, (10, 24), FONT, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    # Lip movement meter; the tick is the level that counts as talking.
    det, x0, x1 = sentences.detector, w - 170, w - 10
    scale = (x1 - x0) / (det.threshold * 4)
    cv2.rectangle(view, (x0, 12), (x1, 22), (70, 70, 70), -1)
    cv2.rectangle(view, (x0, 12), (min(x1, x0 + int(det.level * scale)), 22), (80, 220, 80), -1)
    tick = x0 + int(det.threshold * scale)
    cv2.line(view, (tick, 8), (tick, 26), (255, 255, 255), 2)

    rows = [(r, (255, 255, 255)) for line in list(reader.lines)[-2:] for r in wrap(line, w - 20)]
    rows += [(r, (120, 220, 255)) for r in wrap(reader.partial, w - 20)]
    rows = rows[-5:]
    if rows:
        top = h - 28 * len(rows) - 12
        view[top:] = view[top:] // 4
        for i, (row, color) in enumerate(rows):
            cv2.putText(view, row, (10, top + 28 * (i + 1) - 4), FONT, 0.7, color, 2, cv2.LINE_AA)
    return view


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", help="read a video file instead of the camera")
    p.add_argument("--no-window", action="store_true", help="only print text")
    p.add_argument("--device", choices=["cuda", "cpu"], help="default: GPU if there is one")
    p.add_argument("--beam", type=int, default=5, help="guesses kept while reading; higher is slower")
    p.add_argument("--threshold", type=float, default=0.022, help="lip movement that counts as talking")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.video or f'camera {args.camera}'}. Is another app using it?")
    if not args.video:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

    reader = Reader(args.device, args.beam)
    reader.start()
    if args.video:
        reader.ready.wait()
    tracker = FaceTracker()
    sentences = Sentences(reader, TalkDetector(args.threshold))
    file_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    began, n, t = time.monotonic(), 0, 0.0
    times = deque(maxlen=60)

    try:
        while reader.error is None:
            ok, frame = cap.read()
            if not ok:
                break
            t = n / file_fps if args.video else time.monotonic() - began
            n += 1
            times.append(t)
            face = tracker(frame, t)
            sentences.add(t, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), face)
            if args.no_window:
                continue
            cv2.imshow("Lip reading", draw(frame, face, sentences, reader, picture_problem(face, times)))
            delay = max(1, int((began + t - time.monotonic()) * 1000)) if args.video else 1
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                return
            if key == ord(" "):
                sentences.toggle(t)
            elif key == ord("c"):
                reader.lines.clear()
            elif key in (ord("+"), ord("=")):
                sentences.detector.threshold /= 1.15
            elif key == ord("-"):
                sentences.detector.threshold *= 1.15
        if sentences.start is not None:
            sentences.finish(t)
        while args.video and reader.error is None and not reader.idle():
            time.sleep(0.05)
    except KeyboardInterrupt:
        return
    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()
    if reader.error is not None:
        raise SystemExit(f"Lip reading stopped: {reader.error!r}")
    if not args.video:
        raise SystemExit("The camera stopped sending frames.")


if __name__ == "__main__":
    main()
