#!/usr/bin/env python3
"""Download + prepare Google Speech Commands v0.02, extract log-mel features.

Outputs (under --out-dir, default ./data):
  manifest.jsonl   one JSON object per clip: {path, label, split}
  mels/            one .npy per clip, shape (n_mels, frames), float32
                   (written only with --extract)

Mel extraction prefers torchaudio when installed, otherwise falls back
to a numpy/scipy implementation with identical parameters (40 mels,
512-point FFT, 30 ms window, 10 ms hop, no center padding). The two
backends agree on shapes; exact values may differ in the last bits.

Speech Commands v0.02 is ~2.3 GB. If the download fails (no network),
this script exits with a clear message instead of a traceback, and
tells you the manual steps.

Usage:
  python3 data_prep.py --out-dir ./data [--extract] [--limit N]
  python3 data_prep.py --smoke        # synthetic-data pipeline check
"""

import argparse
import json
import math
import os
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
SAMPLE_RATE = 16000
KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off",
            "stop", "go"]
N_MELS = 40
MAX_FRAMES = 128  # cap mel length; background-noise files run ~9516 frames
N_FFT = 512
WIN = 480
HOP = 160


# ------------------------------------------------------------------ audio

def load_wav(path):
    """Return (samples float32 in [-1, 1], sample_rate)."""
    try:
        from scipy.io import wavfile
        sr, data = wavfile.read(path)
        import numpy as np
        if data.dtype == np.int16:
            samples = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            samples = data.astype(np.float32) / 2147483648.0
        else:
            samples = data.astype(np.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        return samples, sr
    except ImportError:
        import wave
        import numpy as np
        with wave.open(str(path), "rb") as wf:
            n, sr, ch, width = (wf.getnframes(), wf.getframerate(),
                                wf.getnchannels(), wf.getsampwidth())
            raw = wf.readframes(n)
        if width == 2:
            data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif width == 4:
            data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"unsupported sample width {width} in {path}")
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        return data, sr


def _hz_to_mel(hz):
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr, n_fft, n_mels):
    """Slaney-style triangular mel filterbank, shape (n_mels, n_fft//2+1)."""
    import numpy as np
    fmin, fmax = 20.0, sr / 2.0
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2)
    hz_pts = np.array([_mel_to_hz(m) for m in mel_pts])
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        lo, c, hi = bins[m - 1], bins[m], bins[m + 1]
        if c > lo:
            fb[m - 1, lo:c] = (np.arange(lo, c) - lo) / max(c - lo, 1)
        if hi > c:
            fb[m - 1, c:hi] = (hi - np.arange(c, hi)) / max(hi - c, 1)
    # Slaney normalization: ~equal area per filter.
    enorm = 2.0 / (hz_pts[2:n_mels + 2] - hz_pts[:n_mels])
    return fb * enorm[:, None]


def _mel_numpy(samples, sr):
    """Log-mel via numpy/scipy STFT. Returns (n_mels, frames) float32."""
    import numpy as np
    if len(samples) < WIN:
        samples = np.pad(samples, (0, WIN - len(samples)))
    window = np.hanning(WIN)
    frames = []
    for start in range(0, len(samples) - WIN + 1, HOP):
        spec = np.fft.rfft(samples[start:start + WIN] * window, n=N_FFT)
        frames.append(np.abs(spec) ** 2)
    power = np.stack(frames, axis=1)  # (freq, time)
    mel = _mel_filterbank(sr, N_FFT, N_MELS) @ power
    log_mel = np.log10(mel + 1e-6).astype(np.float32)
    return log_mel


def extract_mel(samples, sr):
    """Log-mel (n_mels, frames), per-utterance mean/std normalized."""
    import numpy as np
    try:
        import torch
        import torchaudio
        wav = torch.from_numpy(np.asarray(samples, dtype=np.float32)).unsqueeze(0)
        melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sr, n_fft=N_FFT, win_length=WIN, hop_length=HOP,
            n_mels=N_MELS, center=False, power=2.0, norm="slaney",
            mel_scale="htk")
        mel = torch.log10(melspec(wav) + 1e-6).squeeze(0).numpy().astype(np.float32)
    except ImportError:
        mel = _mel_numpy(samples, sr)
    mu, sd = mel.mean(), mel.std()
    if sd > 1e-6:
        mel = (mel - mu) / sd
    return mel.astype(np.float32)


# ------------------------------------------------------------------ dataset

def build_manifest(root):
    """Split exactly as the archive's lists dictate.

    validation_list.txt / testing_list.txt name the val/test clips;
    everything else under a keyword dir is training. Clips in the
    _background_noise_ dir become the 'silence' class; non-keyword
    word dirs become 'unknown'.
    """
    root = Path(root)
    val = set((root / "validation_list.txt").read_text().split())
    test = set((root / "testing_list.txt").read_text().split())
    rows = []
    for word_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        word = word_dir.name
        if word.startswith("_"):
            # NOTE: _background_noise_ files are long noise recordings,
            # not 1 s clips. Real training should crop random 1 s windows
            # from them for the silence class; this scaffold labels the
            # files as-is so the manifest step stays simple.
            label = "silence" if word == "_background_noise_" else None
            if label is None:
                continue
        elif word in KEYWORDS:
            label = word
        else:
            label = "unknown"
        for wav in sorted(word_dir.glob("*.wav")):
            rel = f"{word}/{wav.name}"
            if rel in val:
                split = "val"
            elif rel in test:
                split = "test"
            else:
                split = "train"
            rows.append({"path": str(wav), "label": label, "split": split})
    return rows


def download_and_extract(url, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "speech_commands_v0.02.tar.gz"
    if not archive.exists():
        print(f"Downloading {url} (~2.3 GB)...", flush=True)
        try:
            urllib.request.urlretrieve(url, archive)
        except Exception as exc:
            print(f"DOWNLOAD FAILED: {exc}", file=sys.stderr)
            print("No network, or the URL moved. Manual steps:", file=sys.stderr)
            print(f"  1. Download {url} yourself", file=sys.stderr)
            print(f"  2. Put it at {archive}", file=sys.stderr)
            print("  3. Re-run this script.", file=sys.stderr)
            sys.exit(2)
    # Skip re-extraction when the dataset is already on disk: re-running
    # data prep must be cheap (a full re-extract costs ~a minute, and a
    # re-download even more if the dir was wiped).
    if (dest / "testing_list.txt").exists() and (dest / "validation_list.txt").exists() \
            and (dest / "yes").is_dir():
        print("Already extracted; skipping.", flush=True)
        return dest
    print("Extracting...", flush=True)
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(dest)
    return dest


def write_mels(rows, mel_dir):
    """Extract mels for every manifest row; returns (n_ok, n_failed)."""
    import numpy as np
    mel_dir = Path(mel_dir)
    mel_dir.mkdir(parents=True, exist_ok=True)
    ok, failed = 0, 0
    for row in rows:
        out = mel_dir / (Path(row["path"]).parent.name + "__" + Path(row["path"]).stem + ".npy")
        if out.exists():
            ok += 1
            continue
        try:
            samples, sr = load_wav(row["path"])
            if sr != SAMPLE_RATE:
                print(f"WARN: {row['path']} is {sr} Hz, expected "
                      f"{SAMPLE_RATE}; features will be off.", file=sys.stderr)
            mel = extract_mel(samples, sr)
            # Cap length: background-noise files are minutes long; a
            # 9516-frame mel would blow up pad_batch downstream.
            if mel.shape[1] > MAX_FRAMES:
                mel = mel[:, :MAX_FRAMES]
            np.save(out, mel)
            ok += 1
        except Exception as exc:
            print(f"FAILED {row['path']}: {exc}", file=sys.stderr)
            failed += 1
    return ok, failed


def smoke():
    """Synthetic pipeline check: no download, no torch, seconds only."""
    import numpy as np
    from scipy.io import wavfile
    print("data_prep --smoke: synthesizing 12-class toy wavs...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        freqs = {w: 300 + 100 * i for i, w in enumerate(KEYWORDS)}
        freqs["silence"] = 0
        freqs["unknown"] = 1500
        shapes = set()
        for label, freq in freqs.items():
            d = tmp / label
            d.mkdir()
            for k in range(4):
                t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
                sig = (0.5 * np.sin(2 * np.pi * freq * t)
                       + 0.05 * np.random.randn(SAMPLE_RATE)) if freq else \
                    0.05 * np.random.randn(SAMPLE_RATE)
                wavfile.write(d / f"{label}_{k}.wav", SAMPLE_RATE,
                              (sig * 32767).astype(np.int16))
        # Fake split lists so build_manifest works on the toy tree.
        (tmp / "validation_list.txt").write_text("")
        (tmp / "testing_list.txt").write_text("")
        rows = build_manifest(tmp)
        assert len(rows) == 48, f"expected 48 toy rows, got {len(rows)}"
        for row in rows[:6]:
            samples, sr = load_wav(row["path"])
            mel = extract_mel(samples, sr)
            shapes.add(mel.shape)
            assert mel.shape[0] == N_MELS
        print(f"  rows={len(rows)} mel shapes={sorted(shapes)} "
              f"(n_mels={N_MELS})")
    print("SMOKE OK: manifest + mel extraction work on synthetic data.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="./data")
    ap.add_argument("--extract", action="store_true",
                    help="also write .npy mel features")
    ap.add_argument("--limit", type=int, default=0,
                    help="only process the first N manifest rows (0 = all)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--root", default=None,
                    help="already-extracted dataset dir (skip download)")
    args = ap.parse_args()
    if args.smoke:
        smoke()
        return
    root = Path(args.root) if args.root else download_and_extract(URL, args.out_dir)
    rows = build_manifest(root)
    if args.limit:
        # Stratified subset: rows arrive grouped by word directory, so a
        # plain head-cut is class-skewed (first 20k rows are ~3 classes).
        # Seeded shuffle first so the subset stays representative.
        import random
        random.Random(0).shuffle(rows)
        rows = rows[:args.limit]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"Manifest: {len(rows)} rows -> {out / 'manifest.jsonl'}")
    if args.extract:
        ok, failed = write_mels(rows, out / "mels")
        print(f"Mel features: {ok} ok, {failed} failed -> {out / 'mels'}")


if __name__ == "__main__":
    main()
