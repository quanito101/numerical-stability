"""
Stage 2 – extract_embeddings.py
────────────────────────────────
Loads each (speaker, word, start, end, wav_path) entry from the manifest,
extracts the corresponding audio segment, runs it through a pretrained
wav2vec2 model, and aggregates the frame-level hidden states into a single
fixed-size vector per token using mean pooling over time.

All embeddings are saved in float64 (the reference precision) as a single
NumPy .npz archive:
    data/embeddings/embeddings.npz

The archive contains three arrays:
    embeddings  – shape (N, D), float64
    metadata    – shape (N,)  , structured array with fields:
                    file_id, speaker, l1, word
    (plus) a JSON-encoded string 'info' with model/layer/pooling details

Usage (called by DVC):
    python src/extract_embeddings.py
"""

import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────────────────────

def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_manifest(processed_dir: Path) -> list[dict]:
    rows = []
    with open(processed_dir / "manifest.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["start"] = float(row["start"])
            row["end"]   = float(row["end"])
            rows.append(row)
    return rows


# ── audio loading ─────────────────────────────────────────────────────────────

def load_audio_segment(wav_path: str, start: float, end: float, target_sr: int):
    """
    Load a time-bounded segment from a wav file and resample to target_sr.
    Returns a 1-D float32 numpy array.
    """
    import soundfile as sf
    import numpy as np

    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)

    # Convert stereo to mono if needed
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Slice the segment
    start_sample = int(start * sr)
    end_sample   = int(end   * sr)
    segment = audio[start_sample:end_sample]

    # Resample if necessary
    if sr != target_sr:
        # Simple linear resampling via numpy (no extra dependency)
        # For production use librosa.resample or torchaudio.functional.resample
        num_samples = int(len(segment) * target_sr / sr)
        segment = np.interp(
            np.linspace(0, len(segment) - 1, num_samples),
            np.arange(len(segment)),
            segment,
        ).astype(np.float32)

    return segment


# ── embedding extraction ──────────────────────────────────────────────────────

def extract_embeddings(manifest: list[dict], params: dict) -> tuple[np.ndarray, list[dict]]:
    """
    Run wav2vec2 over every segment in the manifest and return:
        embeddings  – (N, D) float64 array
        meta        – list of dicts with file_id, speaker, l1, word
    """
    from transformers import Wav2Vec2Model, Wav2Vec2Processor
    import torch

    ep = params["embeddings"]
    model_name = ep["model"]
    target_sr  = ep["target_sr"]
    layer      = ep["layer"]      # -1 = last hidden layer
    pooling    = ep["pooling"]    # mean | max | first

    log.info(f"Loading model '{model_name}' …")
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model     = Wav2Vec2Model.from_pretrained(model_name, output_hidden_states=True)
    model.eval()

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model  = model.to(device)
    log.info(f"Running on {device}.")

    embeddings = []
    meta       = []
    n          = len(manifest)

    for i, row in enumerate(manifest):
        if i % 100 == 0:
            log.info(f"  [{i}/{n}] Processing {row['speaker']} / {row['word']} …")

        try:
            audio = load_audio_segment(row["wav_path"], row["start"], row["end"], target_sr)
        except Exception as e:
            log.warning(f"  Could not load audio for {row['file_id']}: {e}")
            continue

        # wav2vec2 expects a minimum number of samples; skip if segment too short
        if len(audio) < 400:
            log.warning(f"  Segment too short ({len(audio)} samples), skipping {row['file_id']}.")
            continue

        inputs = processor(
            audio,
            sampling_rate=target_sr,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with __import__("torch").no_grad():
            outputs = model(**inputs)

        # outputs.hidden_states is a tuple of (n_layers+1) tensors, each (1, T, D)
        hidden = outputs.hidden_states[layer]  # (1, T, D)
        hidden = hidden.squeeze(0).cpu().numpy()  # (T, D)

        # Pool over time
        if pooling == "mean":
            vec = hidden.mean(axis=0)
        elif pooling == "max":
            vec = hidden.max(axis=0)
        elif pooling == "first":
            vec = hidden[0]
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling}")

        embeddings.append(vec.astype(np.float64))
        meta.append({
            "file_id": row["file_id"],
            "speaker": row["speaker"],
            "l1":      row["l1"],
            "word":    row["word"],
        })

    log.info(f"Extracted {len(embeddings)} embeddings (skipped {n - len(embeddings)}).")
    return np.array(embeddings, dtype=np.float64), meta


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    params      = load_params()
    ep          = params["embeddings"]
    dp          = params["data"]

    processed_dir = Path(dp["processed_dir"])
    output_dir    = Path(ep["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(processed_dir)
    log.info(f"Manifest loaded: {len(manifest)} entries.")

    t0         = time.time()
    embs, meta = extract_embeddings(manifest, params)
    elapsed    = time.time() - t0
    log.info(f"Extraction took {elapsed:.1f}s for {len(embs)} segments.")

    # Save as float64 reference
    out_path = output_dir / "embeddings.npz"
    np.savez_compressed(
        out_path,
        embeddings=embs,
        # Structured metadata stored as JSON string (npz only holds arrays)
        meta=np.array(json.dumps(meta)),
    )
    log.info(f"Embeddings saved to {out_path}  (shape {embs.shape}, dtype {embs.dtype})")

    # Save a small stats file
    stats = {
        "n_embeddings": len(embs),
        "embedding_dim": embs.shape[1] if len(embs) > 0 else None,
        "model": ep["model"],
        "layer": ep["layer"],
        "pooling": ep["pooling"],
        "extraction_time_s": round(elapsed, 2),
    }
    with open(output_dir / "extraction_stats.json", "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
