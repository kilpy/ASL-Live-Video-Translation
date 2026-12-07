"""Small OpenCV-backed subset of decord used by SHuBERT's preprocessing scripts."""
import cv2
import numpy as np


class Array:
    def __init__(self, value):
        self.value = value

    def asnumpy(self):
        return self.value


class VideoReader:
    def __init__(self, path, width=None, height=None, **kwargs):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise OSError(f"Could not open video: {path}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.length = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width, self.height = width, height

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.capture.read()
        if not ok:
            raise IndexError(f"Could not read frame {index}")
        if self.width and self.height:
            frame = cv2.resize(frame, (self.width, self.height))
        return Array(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def seek(self, index):
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)

    def get_avg_fps(self):
        return self.fps

    def get_batch(self, indices):
        return Array(np.stack([self[index].asnumpy() for index in indices]))


def cpu(index=0):
    return index


def gpu(index=0):
    return index
