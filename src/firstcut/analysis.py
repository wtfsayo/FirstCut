"""Keep noun indices in source word space; sample the largest face twice per second."""

import re
from statistics import median

import cv2


def groups(words):
    from textblob.en import parser

    labels = [re.sub(r"[^\w'’-]", "", w[2]) or "." for w in words]
    tags = [tag for _, tag in parser.find_tags(labels)]
    start = 0
    for i, tag in enumerate(tags):
        noun = tag.startswith("NN")
        if not noun and not tag.startswith("JJ") and tag != "CD":
            start = i + 1
            continue
        boundary = words[i][2].endswith(tuple(".,:;?!")) or i + 1 == len(words)
        if noun and (boundary or not tags[i + 1].startswith("NN")):
            yield list(range(max(start, i - 3), i + 1))
            start = i + 1
        elif boundary:
            start = i + 1


def faces(folder):
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    track, maximum = [], 0.0
    for i, path in enumerate(sorted(folder.glob("face*.jpg"))):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Cannot read face sample: {path.name}")
        boxes = detector.detectMultiScale(cv2.equalizeHist(gray), 1.1, 5, minSize=(26, 26))
        if len(boxes):
            x, _, width, height = max(boxes, key=lambda b: b[2])
            track.append([(i + 0.5) / 2, float((x + width / 2) / gray.shape[1])])
            maximum = max(maximum, float(height / gray.shape[0]))
    return {"focus": median(x for _, x in track) if track else 0.5, "track": track, "maxFaceHeight": maximum}
