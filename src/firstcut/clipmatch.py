"""Compare a short visual brief to actual frames, locally."""

import cv2
import numpy as np
from PIL import Image, ImageOps

from .models import fetch

REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
FILES = {
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
}
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def weights():
    return fetch("clip", f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{REVISION}", FILES)


class Matcher:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = weights()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.text, self.vision = (
            ort.InferenceSession(
                folder / f"{kind}_model_quantized.onnx", options, providers=["CPUExecutionProvider"]
            )
            for kind in ("text", "vision")
        )
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=77)
        self.prompts = {}
        self.samples = {}

    def prompt(self, subject):
        if subject not in self.prompts:
            ids = self.tokenizer.encode("a photo of " + subject).ids
            vector = self.text.run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0][0]
            self.prompts[subject] = vector / np.linalg.norm(vector)
        return self.prompts[subject]

    def picture(self, photo):
        crop = ImageOps.fit(photo, (224, 224), method=Image.Resampling.BICUBIC)
        pixels = (np.asarray(crop, dtype=np.float32) / 255 - MEAN) / STD
        vector = self.vision.run(None, {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0][0]
        return vector / np.linalg.norm(vector)

    def frames(self, path, seconds):
        key = path, seconds
        if key not in self.samples:
            self.samples[key] = self._sample(path, seconds)
        return self.samples[key]

    def _sample(self, path, seconds):
        if not seconds:
            with Image.open(path) as photo:
                return self.picture(ImageOps.exif_transpose(photo).convert("RGB"))[None]
        clip = cv2.VideoCapture(str(path))
        try:
            samples = []
            for fraction in (0.18, 0.5, 0.82):
                clip.set(cv2.CAP_PROP_POS_MSEC, fraction * seconds * 1000)
                ok, frame = clip.read()
                if not ok:
                    raise ValueError("Cannot read cutaway frames")
                samples.append(self.picture(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
            return np.stack(samples)
        finally:
            clip.release()

    def excerpt(self, path, duration, seconds, subject):
        clip = cv2.VideoCapture(str(path))
        try:
            best = None
            for start in np.linspace(0, duration - seconds - 0.25, min(7, int(duration // seconds))):
                scores, changes = [], []
                previous = None
                for fraction in (0.05, 0.28, 0.5, 0.72, 0.95):
                    clip.set(cv2.CAP_PROP_POS_MSEC, (start + seconds * fraction) * 1000)
                    ok, frame = clip.read()
                    if not ok:
                        break
                    # A runner can leave the portrait crop while the wide shot still looks relevant.
                    h, w = frame.shape[:2]
                    margin = max(0, (w - round(h * 9 / 16)) // 2)
                    center = cv2.resize(frame[:, margin : w - margin], (54, 96), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY)
                    if gray.std() < 12:
                        break
                    if previous is not None:
                        delta = cv2.absdiff(gray, previous)
                        moving = np.count_nonzero(delta > 16) / delta.size
                        if moving < 0.04 or delta.mean() >= 65:
                            break
                        changes.append(moving)
                    previous = gray
                    if fraction in (0.05, 0.5, 0.95):
                        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        scores.append(float(self.picture(image) @ self.prompt(subject)))
                if len(scores) == 3:
                    rank = (sum(scores) / 3 + min(scores)) / 2 + 0.05 * min(0.25, min(changes))
                    if best is None or rank > best[0]:
                        best = rank, start
            if best is None:
                raise ValueError("No continuous moving excerpt")
            return round(float(best[1]), 3)
        finally:
            clip.release()
