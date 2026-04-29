"""
Stage 3 – convert_precision.py
────────────────────────────────
Loads the reference float64 embeddings and converts them to:
    - float32
    - float16
    - int8  (custom min-max quantisation, per-dimension)

Each precision level is saved as a separate .npz file in
data/precision/, along with its file size and conversion time.

Custom int8 quantisation scheme:
    For each dimension d, we compute:
        scale[d]  = (max[d] - min[d]) / 255
        zero[d]   = min[d]
    Then:
        q[d] = clip(round((x[d] - zero[d]) / scale[d]), 0, 255)  → uint8
    Dequantisation:
        x_hat[d] = q[d] * scale[d] + zero[d]

    This is a symmetric min-max scheme applied column-wise (per feature
    dimension), which minimises the quantisation error for each dimension
    independently. It is equivalent to the standard affine quantisation
    used in frameworks like ONNX Runtime and TensorFlow Lite, but
    implemented from scratch here for transparency.

Usage (called by DVC):
    python src/convert_precision.py
"""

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


def load_embeddings(emb_dir: Path):
    """Load reference float64 embeddings and metadata from embeddings.npz."""
    data = np.load(emb_dir / "embeddings.npz", allow_pickle=True)
    embeddings = data["embeddings"]          # (N, D) float64
    meta       = json.loads(str(data["meta"]))  # list of dicts
    return embeddings, meta


# ── quantisation ──────────────────────────────────────────────────────────────

def quantise_int8(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-dimension min-max affine quantisation to uint8.

    Returns:
        quantised  – (N, D) uint8
        scale      – (D,)   float64  (one scale per dimension)
        zero_point – (D,)   float64  (one zero point per dimension)
    """
    min_vals = embeddings.min(axis=0)   # (D,)
    max_vals = embeddings.max(axis=0)   # (D,)

    # Avoid division by zero for constant dimensions
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1.0

    scale      = range_vals / 255.0
    zero_point = min_vals

    # Quantise
    q = np.round((embeddings - zero_point) / scale)
    q = np.clip(q, 0, 255).astype(np.uint8)

    return q, scale, zero_point


def dequantise_int8(q: np.ndarray, scale: np.ndarray, zero_point: np.ndarray) -> np.ndarray:
    """Reconstruct float64 embeddings from uint8 + scale + zero_point."""
    return q.astype(np.float64) * scale + zero_point


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    params     = load_params()
    emb_dir    = Path(params["embeddings"]["output_dir"])
    output_dir = Path(params["precision"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading reference float64 embeddings …")
    embeddings, meta = load_embeddings(emb_dir)
    log.info(f"Loaded embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}")

    meta_arr = np.array(json.dumps(meta))

    report = {}

    for level in params["precision"]["levels"]:
        log.info(f"Converting to {level} …")
        t0 = time.time()

        out_path = output_dir / f"embeddings_{level}.npz"

        if level == "float64":
            # Reference — just copy
            converted = embeddings.astype(np.float64)
            np.savez_compressed(out_path, embeddings=converted, meta=meta_arr)

        elif level == "float32":
            converted = embeddings.astype(np.float32)
            np.savez_compressed(out_path, embeddings=converted, meta=meta_arr)

        elif level == "float16":
            converted = embeddings.astype(np.float16)
            np.savez_compressed(out_path, embeddings=converted, meta=meta_arr)

        elif level == "int8":
            q, scale, zero_point = quantise_int8(embeddings)
            np.savez_compressed(
                out_path,
                embeddings=q,
                scale=scale,
                zero_point=zero_point,
                meta=meta_arr,
            )
            # Verify round-trip error
            reconstructed = dequantise_int8(q, scale, zero_point)
            max_err  = np.abs(embeddings - reconstructed).max()
            mean_err = np.abs(embeddings - reconstructed).mean()
            log.info(f"  int8 round-trip error — max: {max_err:.6f}, mean: {mean_err:.6f}")

        else:
            log.warning(f"Unknown precision level '{level}', skipping.")
            continue

        elapsed   = time.time() - t0
        file_size = out_path.stat().st_size

        report[level] = {
            "file_size_bytes": file_size,
            "file_size_mb":    round(file_size / 1024**2, 3),
            "conversion_time_s": round(elapsed, 4),
        }

        log.info(
            f"  Saved {out_path.name} — "
            f"{file_size / 1024**2:.2f} MB — "
            f"{elapsed*1000:.1f} ms"
        )

    # Save report
    report_path = output_dir / "precision_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Report written to {report_path}")

    # Print summary table
    print("\n── Precision conversion summary ──────────────────────────")
    print(f"{'Level':<10} {'Size (MB)':>10} {'Time (ms)':>12}")
    print("─" * 36)
    for level, stats in report.items():
        print(f"{level:<10} {stats['file_size_mb']:>10.3f} {stats['conversion_time_s']*1000:>12.1f}")
    print()


if __name__ == "__main__":
    main()
