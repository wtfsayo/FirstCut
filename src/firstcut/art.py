import math
from functools import lru_cache

import cv2
import font_caladea
import font_roboto
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

INK = "#19191b"
RED = "#a24340"
BLUE = "#3255a4"
PAPER = "#efeee1"
SERIF = font_caladea.Caladea
ITALIC = font_caladea.CaladeaItalic
SANS = font_roboto.RobotoBold
MARKER = font_roboto.RobotoBoldItalic


@lru_cache(maxsize=160)
def font(face, size):
    return ImageFont.truetype(face, size)


def text(draw, words, box, size, color=INK, face=SERIF, left=False):
    if not words:
        return
    x, y, width, height = box
    while size >= 8:
        f = font(face, int(size))
        lines = []
        line = ""
        for word in words.split():
            more = (line + " " + word).strip()
            if line and f.getlength(more) > width:
                lines.append(line)
                line = word
            else:
                line = more
        lines.append(line)
        leading = int(size * 1.18)
        if len(lines) * leading <= height and max(map(f.getlength, lines)) <= width:
            break
        size = int(size * 0.94)
    else:
        raise ValueError(f"Shorten this graphic: {words}")
    top = y + (height - (len(lines) - 1) * leading) / 2
    for n, line in enumerate(lines):
        draw.text(
            (x if left else x + width / 2, top + n * leading),
            line,
            font=f,
            fill=color,
            anchor="lm" if left else "mm",
        )


def cover(rgb, size, focus, zoom=1):
    w, h = size
    ih, iw = rgb.shape[:2]
    scale = max(w / iw, h / ih) * zoom
    dx = min(0, max(w - iw * scale, w / 2 - iw * focus * scale))
    dy = (h - ih * scale) * 0.36
    matrix = np.array([[scale, 0, dx], [0, scale, dy]], dtype=np.float32)
    return Image.fromarray(cv2.warpAffine(rgb, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE))


def reveal(t, at):
    return 1 - (1 - min(1, max(0, (t - at) / 0.24))) ** 3


def card(draw, box, radius, fill):
    x, y, w, h = box
    draw.rounded_rectangle((x, y, x + w, y + h), radius, fill)


class Canvas:
    def __init__(self, width, height):
        self.size = width, height
        self.portrait = height > width
        if self.portrait:
            self.inset = (0.055, 0.57, 0.89, 0.33)
            self.panel = (0.07, 0.08, 0.86, 0.42)
        else:
            self.inset = (0.695, 0.12, 0.27, 0.76)
            self.panel = (0.055, 0.12, 0.585, 0.76)
        self.inset = tuple(round(p * s) for p, s in zip(self.inset, self.size * 2))
        x, y, w, h = self.inset
        self.mask = Image.new("L", (w, h))
        card(ImageDraw.Draw(self.mask), (0, 0, w - 1, h - 1), int(min(w, h) * 0.105), 255)
        glow = Image.new("L", self.size)
        glow.paste(105, (x, y), self.mask)
        self.paper = Image.new("RGB", self.size, "#fffefa")
        self.paper.paste(
            "#799ce3", (0, 0, width, height), glow.filter(ImageFilter.GaussianBlur(width * 0.019))
        )
        self.wash = Image.linear_gradient("L").resize((width, round(height * 0.48)))
        self.wash = self.wash.point(lambda v: int(v * 0.88))
        self.top_wash = self.wash.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        self.cache_key = None
        self.caption_key = None

    def panel_art(self, shot, stages, inset):
        mode, title = shot["template"], shot.get("title", "")
        canvas = self.paper.copy() if inset else Image.new("RGB", self.size, PAPER)
        d = ImageDraw.Draw(canvas)
        panel = self.panel if inset else (0.105, 0.13, 0.79, 0.74)
        x, y, w, h = (p * s for p, s in zip(panel, self.size * 2))
        u = min(w, h)
        pen = max(2, round(u * 0.006))
        items = shot.get("items", [])
        if mode == "chapter":
            number = str(shot["number"]).zfill(2)
            if self.portrait:
                text(d, number, (x, y, w, 0.46 * h), u * 0.36, RED, ITALIC)
                box = (x, y + 0.5 * h, w, 0.37 * h)
            else:
                text(d, number, (x, y + 0.10 * h, 0.34 * w, 0.64 * h), u * 0.58, RED, ITALIC)
                box = (x + 0.4 * w, y + 0.12 * h, 0.6 * w, 0.6 * h)
            text(d, title, box, u * 0.152, left=True)
            d.line((x, y + h * 0.91, x + w * stages[0], y + h * 0.91), fill=BLUE, width=pen)
        elif mode == "takeaway":
            d.text((x, y + 0.17 * h), "“", fill=BLUE, font=font(SERIF, int(u * 0.36)), anchor="lm")
            text(d, title, (x, y + 0.24 * h, w, h * 0.65), u * 0.132, BLUE, SERIF, True)
        elif mode == "split":
            if not items:
                text(d, title, (x, y + 0.15 * h, w, 0.65 * h), u * 0.16, RED)
            else:
                top = 0.36 if title else 0.08
                if title:
                    text(d, title, (x, y + 0.025 * h, w, 0.24 * h), u * 0.125, left=True)
                    d.line(
                        (x, y + 0.31 * h, x + w * 0.96, y + 0.31 * h), fill="#d2d2cc", width=max(1, pen // 2)
                    )
                row = (0.98 - top) * h / max(len(items), 2)
                for i, ((_, label), p) in enumerate(zip(items, stages[1:])):
                    if p == 0:
                        continue
                    cy = y + h * top + row * (i + 0.5) + (1 - p) * u * 0.026
                    r = min(0.055 * u, row * 0.32)
                    d.ellipse((x, cy - r, x + 2 * r, cy + r), RED)
                    text(d, str(i + 1), (x, cy - r, 2 * r, 2 * r), r * 1.1, "white", SANS)
                    text(
                        d,
                        label,
                        (x + 2.7 * r, cy - row * 0.43, w - 2.8 * r, row * 0.86),
                        u * 0.082,
                        BLUE,
                        SERIF,
                        True,
                    )
        elif mode == "compare":
            if title:
                text(d, title, (x, y, w, 0.28 * h), 0.135 * u)
            top = y + h * (0.36 if title else 0.13)
            for i, ((_, label), p) in enumerate(zip(items, stages[1:])):
                if not p:
                    continue
                color = [RED, BLUE][i]
                if self.portrait:
                    bx, by, bw, bh = x + 0.04 * w, top + i * 0.32 * h, 0.92 * w, 0.235 * h
                else:
                    bx, by, bw, bh = x + i * 0.535 * w, top + 0.06 * h, 0.465 * w, 0.34 * h
                by += (1 - p) * u * 0.04
                card(d, (bx + pen, by + pen * 1.7, bw, bh), u * 0.036, INK)
                card(d, (bx, by, bw, bh), u * 0.036, color)
                text(d, label, (bx + 0.06 * bw, by + 0.08 * bh, 0.88 * bw, 0.84 * bh), u * 0.095, "white")
            if not self.portrait and stages[-1]:
                text(d, "or", (x + w * 0.465, top + 0.06 * h, w * 0.07, 0.34 * h), u * 0.056, INK, ITALIC)
        elif mode == "board":
            if title:
                text(d, title, (x, y, w, 0.19 * h), u * 0.107)
            top = y + h * (0.25 if title else 0.05)
            area = h * (0.72 if title else 0.9)
            n = len(items)
            for i, ((_, label), p) in enumerate(zip(items, stages[1:])):
                if not p:
                    continue
                cx = x + w * (0.5 if self.portrait else (i + 0.5) / n)
                cy = top + area * ((i + 0.5) / n if self.portrait else (0.63 - 0.28 * i / (n - 1)))
                rx = w * (0.395 if self.portrait else 0.405 / n)
                ry = area * (0.36 / n if self.portrait else 0.20)
                color = BLUE if i == n - 1 else RED
                if i:
                    if self.portrait:
                        a, b = (cx, cy - area / n + ry + pen), (cx, cy - ry - pen)
                    else:
                        a, b = (
                            (cx - w / n + rx, cy + 0.28 * area / (n - 1) - 0.35 * ry),
                            (cx - rx, cy + 0.34 * ry),
                        )
                    angle = math.atan2(b[1] - a[1], b[0] - a[0])
                    d.line((a, b), fill=INK, width=pen)
                    for delta in (-0.59, 0.59):
                        d.line(
                            (
                                b,
                                (
                                    b[0] - u * 0.027 * math.cos(angle + delta),
                                    b[1] - u * 0.027 * math.sin(angle + delta),
                                ),
                            ),
                            fill=INK,
                            width=pen,
                        )
                d.arc((cx - rx, cy - ry, cx + rx, cy + ry), -94, -94 + 360 * p, fill=color, width=pen)
                text(
                    d, label, (cx - rx * 0.83, cy - ry * 0.68, rx * 1.66, ry * 1.36), u * 0.077, color, MARKER
                )
        return canvas

    def frame(self, rgb, shot, t, focus, caption):
        mode = shot["template"]
        width, height = self.size
        age = t - shot["at"]
        if mode in ("camera", "headline", "push"):
            zoom = 1 + min(0.08, max(0, age) * 0.01) if mode == "push" else 1
            image = cover(rgb, self.size, focus, zoom)
            if (
                mode == "headline"
                or shot.get("label")
                or (not self.portrait and "year_at" in shot and 0 <= t - shot["year_at"] < 2.4)
            ):
                d = ImageDraw.Draw(image)
                if shot.get("label"):
                    if self.portrait:
                        image.paste("black", (0, 0, width, self.wash.height), self.top_wash)
                        box = (0.065 * width, 0.07 * height, 0.8 * width, 0.08 * height)
                    else:
                        image.paste("black", (0, height - self.wash.height, width, height), self.wash)
                        box = (0.055 * width, 0.79 * height, 0.88 * width, 0.12 * height)
                    text(d, shot["label"], box, 0.046 * min(width, height), "white", SERIF, True)
                else:
                    image.paste("black", (0, height - self.wash.height, width, height), self.wash)
                    if mode == "headline":
                        y = height * (0.53 if self.portrait else 0.63)
                        text(
                            d,
                            shot["title"],
                            (0.055 * width, y, 0.86 * width, height * (0.166 if self.portrait else 0.30)),
                            0.117 * min(width, height),
                            "#ffda74",
                            ITALIC,
                        )
                    else:
                        text(
                            d,
                            shot["year"],
                            (0.055 * width, 0.69 * height, 0.35 * width, 0.21 * height),
                            0.15 * height,
                            "#ffda74",
                            SERIF,
                            True,
                        )
        else:
            inset = self.portrait or mode in ("split", "board")
            stages = (
                reveal(t, shot["at"]) if mode == "chapter" else 1,
                *(reveal(t + 1 / 30, a) for a, _ in shot.get("items", [])),
            )
            key = shot["at"], stages
            if self.cache_key != key:
                self.art = self.panel_art(shot, stages, inset)
                self.cache_key = key
            image = self.art.copy() if inset or caption else self.art
            if inset:
                x, y, w, h = self.inset
                image.paste(cover(rgb, (w, h), focus), (x, y), self.mask)
        if caption:
            if self.caption_key != caption:
                lines = caption.splitlines()
                size = round(width * 0.060)
                widest = max(font(SANS, size).getlength(line) for line in lines)
                if widest > width * 0.77:
                    size = max(1, int(size * width * 0.77 / widest))
                f = font(SANS, size)
                leading = round(width * 0.082)
                self.caption = Image.new("RGBA", (width, leading * len(lines) + 4))
                d = ImageDraw.Draw(self.caption)
                for i, line in enumerate(lines):
                    x, y = round(width * 0.47), 2 + leading * (i + 0.5)
                    radius = f.getlength(line) / 2 + width * 0.022
                    d.rounded_rectangle(
                        (x - radius, y - leading / 2 - 1, x + radius, y + leading / 2 + 1),
                        width * 0.01,
                        (10, 15, 16, 228),
                    )
                    d.text((x, y - 1), line, font=f, anchor="mm", fill="white")
                self.caption_key = caption
            center = 0.77 if mode in ("camera", "headline", "push") else 0.53
            image.paste(self.caption, (0, round(center * height - self.caption.height / 2)), self.caption)
        return image
