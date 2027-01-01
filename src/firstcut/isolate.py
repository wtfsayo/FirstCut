"""Make an aligned 48 kHz dialogue stem locally. No media or weights are uploaded."""

import argparse
import hashlib
import subprocess as sp
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.ndimage import gaussian_filter, maximum_filter1d
from scipy.signal import istft, resample_poly, stft

RATE = 48000
WESEP_SHA256 = "257d6c0c990fd833d2fa6b19a8e020c9f2ced38deb9bc087401b8a83a7600712"


def read_mono(path, rate):
    return np.frombuffer(
        sp.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                path,
                "-map",
                "0:a:0",
                "-af",
                f"aresample={rate}:async=1:first_pts=0",
                "-ac",
                "1",
                "-f",
                "f32le",
                "-",
            ]
        ),
        "<f4",
    )


def extract(mix, reference, model):
    # Use the narrowband separator as a mask, not as replacement speech. Retain
    # the full-band phase and consonants even when the model misses a soft sound.
    pad = RATE // 2
    tail = None
    for start in range(0, len(mix), 16 * RATE):
        end = min(start + 16 * RATE, len(mix))
        lo, hi = max(0, start - pad), min(len(mix), end + pad)
        block = mix[lo:hi]
        if len(block) < 1536:
            raise ValueError("Choose a longer recording.")
        low = resample_poly(block, 1, 3)
        target = model.run(["target"], {"mixture": low[None], "reference": reference[None]})[0].ravel()
        _, _, estimate = stft(target, nperseg=512, noverlap=384)
        _, _, spectrum = stft(block, nperseg=1536, noverlap=1152)
        strength = np.abs(estimate[:, : spectrum.shape[1]])
        origin = np.abs(spectrum[: len(estimate)])
        ratio = strength / (origin + 1e-6)
        active = origin > max(1e-6, np.max(origin) * 0.025)
        scale = max(1e-4, np.median(ratio[active])) if active.any() else 1.0
        mask = gaussian_filter(np.clip(ratio / scale, 0, 1), (1.6, 2))
        mask = maximum_filter1d(mask, size=5, axis=1)
        spectrum[: len(mask)] *= 0.28 + 0.72 * np.sqrt(mask)
        spectrum[len(mask) :] *= 0.55 + 0.45 * np.max(mask, axis=0)
        clean = istft(spectrum, nperseg=1536, noverlap=1152)[1][: len(block)]
        # Gradually hand off between neighboring estimates, with no clock change.
        if tail is not None:
            n = min(pad, end - start)
            weight = np.linspace(0, 1, n, dtype="f")
            clean[start - lo : start - lo + n] = (
                tail[:n] * (1 - weight) + clean[start - lo : start - lo + n] * weight
            )
        tail = clean[end - lo :].copy()
        yield clean[start - lo : end - lo]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Model: https://huggingface.co/yaleh/wesep-bsrnn-ecapa-onnx (model.onnx). Check its third-party terms. For full-band enhancement, install mlx-audio and supply the local starkdmi/MossFormer2-SE directory.",
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new FLAC file")
    parser.add_argument("--reference", type=Path, help="3–10 seconds of the intended speaker alone")
    parser.add_argument("--model", type=Path, help="WeSep BSRNN ECAPA ONNX weights")
    parser.add_argument("--enhance", type=Path, help="optional local MossFormer2-SE weights on Apple Silicon")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".flac" or args.output.exists():
        parser.error("Choose a new .flac output path.")
    if bool(args.reference) != bool(args.model) or not (args.model or args.enhance):
        parser.error("Use --enhance to keep all speakers, or supply both --model and --reference.")
    if args.model:
        with args.model.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WESEP_SHA256:
                parser.error("Unexpected WeSep checkpoint. See --help for the supported model.")
        reference = read_mono(args.reference, 16000)
        if not 48000 <= len(reference) <= 160000 or reference.std() < 1e-5:
            parser.error("Supply 3–10 seconds of audible reference speech.")
    mix = read_mono(args.source, RATE)
    if args.enhance:
        from mlx_audio.sts.models.mossformer2_se import MossFormer2SEModel

        enhancer = MossFormer2SEModel.from_pretrained(str(args.enhance.resolve(strict=True)))
        audio = enhancer.enhance(mix, chunked=True).reshape(-1)
        if len(audio) != len(mix):
            parser.error("Enhancement changed the track length.")
        mix = np.asarray(audio, dtype="f")
    if args.model:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        model = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
        blocks = extract(mix, reference, model)
    else:
        blocks = (mix,)
    gain = min(1.0, 0.85 / max(1e-8, np.max(np.abs(mix))))
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "f32le",
        "-ar",
        str(RATE),
        "-ac",
        "1",
        "-i",
        "-",
        "-i",
        args.source,
        "-map",
        "0:a",
        "-map_metadata",
        "1",
        "-c:a",
        "flac",
        "-sample_fmt",
        "s32",
        args.output,
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as encoder:
        for block in blocks:
            encoder.stdin.write(memoryview((block * gain).astype("<f4", copy=False)).cast("B"))
        encoder.stdin.close()
        if encoder.wait():
            raise ValueError("Could not write isolated audio.")


if __name__ == "__main__":
    main()
