"""Find the mouth in a frame, crop it the way the model was trained, and detect talking."""
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = Path(__file__).parent
MODEL = HERE.parent / "weights" / "face_landmarker.task"

# Face mesh points averaged into the four anchors used for alignment.
RIGHT_EYE = [33, 133, 159, 145]   # the person's right eye: left side of an unmirrored image
LEFT_EYE = [263, 362, 386, 374]
NOSE = [98, 97, 2, 326, 327]
LIPS = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91]
MOUTH = LIPS + [78, 81, 13, 311, 308, 402, 14, 178]

# Face size in the crop, relative to the training data. Measured on 28 sentences from
# 6 speakers: 0.72 -> 33.2% word errors, 0.8 -> 30.2, 0.89 -> 29.4, 1.0 -> 32.2, 1.12 -> 33.2.
FACE_SCALE = 0.89


def _reference():
    face = np.load(HERE / "mean_face.npy")
    anchors = np.stack([face[36:42].mean(0), face[42:48].mean(0), face[31:36].mean(0), face[48:68].mean(0)])
    return anchors * FACE_SCALE


def _fit(src, dst):
    """Least-squares rotation, scale and shift that maps src points onto dst."""
    a = np.zeros((2 * len(src), 4))
    a[0::2] = np.c_[src[:, 0], -src[:, 1], np.ones(len(src)), np.zeros(len(src))]
    a[1::2] = np.c_[src[:, 1], src[:, 0], np.zeros(len(src)), np.ones(len(src))]
    c, s, tx, ty = np.linalg.lstsq(a, dst.reshape(-1), rcond=None)[0]
    return np.array([[c, -s, tx], [s, c, ty]])


class FaceTracker:
    def __init__(self):
        self.detector = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
            )
        )
        self.last_ms = -1

    def __call__(self, frame_bgr, t):
        """Return (4 anchor points, lip outline, mouth shape) or None if there is no face."""
        self.last_ms = max(self.last_ms + 1, int(t * 1000))  # MediaPipe needs increasing times
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.last_ms)
        if not res.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float64)
        anchors = np.stack([pts[i].mean(0) for i in (RIGHT_EYE, LEFT_EYE, NOSE, MOUTH)])
        # Openness and width relative to eye distance, so camera distance does not matter.
        scale = np.linalg.norm(anchors[1] - anchors[0]) + 1e-6
        shape = np.array([
            np.linalg.norm(pts[13] - pts[14]),
            np.linalg.norm(pts[0] - pts[17]),
            np.linalg.norm(pts[61] - pts[291]),
        ]) / scale
        return anchors, pts[LIPS], shape


def crop_mouths(grays, anchors, size=96, smooth=6):
    """Align each frame to the mean face and cut a size x size mouth patch. Returns (T, size, size)."""
    ref = _reference()
    anchors = np.asarray(anchors)
    n, half, out = len(grays), size // 2, []
    for i, gray in enumerate(grays):
        m = min(smooth, i, n - 1 - i)
        pts = anchors[i - m:i + m + 1].mean(0)
        pts += anchors[i].mean(0) - pts.mean(0)
        tf = _fit(pts, ref)
        cx, cy = tf[:, :2] @ pts[3] + tf[:, 2]
        tf[:, 2] += half - cx, half - cy
        out.append(cv2.warpAffine(gray, tf, (size, size)))
    return np.stack(out)


class TalkDetector:
    """Decides when a sentence starts and ends from how much the lips move."""

    def __init__(self, threshold=0.022, end_silence=0.9, window=0.4):
        self.threshold, self.end_silence, self.window = threshold, end_silence, window
        self.shapes = deque()
        self.level = 0.0
        self.talking = False
        self.last_motion = 0.0

    def update(self, t, shape):
        if shape is not None:
            self.shapes.append((t, shape))
        while self.shapes and t - self.shapes[0][0] > self.window:
            self.shapes.popleft()
        self.level = 0.0
        if len(self.shapes) >= 4:
            self.level = float(np.std([s for _, s in self.shapes], axis=0).max())
        if self.level > self.threshold:
            self.last_motion = t
            self.talking = True
        elif self.talking and t - self.last_motion > self.end_silence:
            self.talking = False
        return self.talking
