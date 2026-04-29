"""
Stage 4 – compute_distances.py
────────────────────────────────
For each precision level, loads the corresponding embeddings and computes:
    - intra-speaker distances: same speaker, same word, different recordings
    - inter-speaker distances: different speakers, same word

Distances are computed using cosine distance (1 - cosine similarity).
For int8, embeddings are dequantised back to float64 before distance
computation, so that we isolate the effect of the precision loss in the
representations themselves rather than in the arithmetic.

Outputs (in data/distances/):
    distances_{level}.npz   — arrays of intra/inter distances + metadata
    distances_report.json   — timing and summary statistics per level

Usage (called by DVC):
    python src/compute_distances.py
"""

import json
import logging
import time
from itertools import combinations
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


def cosine_distance_matrix(X: np.ndarray) -> np.ndarray:
    """
    Compute the pairwise cosine distance matrix for rows of X.
    cosine_distance = 1 - cosine_similarity

    X is normalised row-wise, then distances = 1 - X @ X.T
    All computation is done in float64 regardless of input dtype.
    """
    X = X.astype(np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    # Avoid division by zero
    norms[norms == 0] = 1.0
    X_norm = X / norms
    sim = X_norm @ X_norm.T
    # Clip to [-1, 1] to handle floating-point noise before subtracting
    sim = np.clip(sim, -1.0, 1.0)
    return 1.0 - sim


def load_precision_embeddings(prec_dir: Path, level: str):
    """
    Load embeddings for a given precision level.
    For int8, dequantises back to float64.
    Returns (embeddings: float64 ndarray, meta: list of dicts).
    """
    path = prec_dir / f"embeddings_{level}.npz"
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))

    if level == "int8":
        q          = data["embeddings"]    # uint8
        scale      = data["scale"]         # float64
        zero_point = data["zero_point"]    # float64
        embeddings = q.astype(np.float64) * scale + zero_point
    else:
        embeddings = data["embeddings"].astype(np.float64)

    return embeddings, meta


# ── distance computation ──────────────────────────────────────────────────────

def compute_intra_inter(embeddings: np.ndarray, meta: list[dict]):
    """
    Given embeddings and their metadata, compute:
        intra: distances between recordings of the SAME speaker, SAME word
        inter: distances between recordings of DIFFERENT speakers, SAME word

    Returns two lists of (distance, word, speaker_a, speaker_b) tuples.
    """
    intra_rows = []
    inter_rows = []

    # Group indices by word
    word_groups: dict[str, list[int]] = {}
    for i, m in enumerate(meta):
        word_groups.setdefault(m["word"], []).append(i)

    for word, indices in word_groups.items():
        if len(indices) < 2:
            continue

        # Sub-matrix for this word
        sub_emb = embeddings[indices]   # (K, D)
        dist_mat = cosine_distance_matrix(sub_emb)  # (K, K)

        for a, b in combinations(range(len(indices)), 2):
            i, j   = indices[a], indices[b]
            spk_a  = meta[i]["speaker"]
            spk_b  = meta[j]["speaker"]
            dist   = float(dist_mat[a, b])

            row = {
                "distance": dist,
                "word":     word,
                "speaker_a": spk_a,
                "speaker_b": spk_b,
                "l1_a": meta[i]["l1"],
                "l1_b": meta[j]["l1"],
            }

            if spk_a == spk_b:
                intra_rows.append(row)
            else:
                inter_rows.append(row)

    return intra_rows, inter_rows


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    params    = load_params()
    prec_dir  = Path(params["precision"]["output_dir"])
    out_dir   = Path(params["distances"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    levels = params["precision"]["levels"]
    report = {}

    for level in levels:
        log.info(f"Computing distances for {level} …")
        t0 = time.time()

        embeddings, meta = load_precision_embeddings(prec_dir, level)
        intra, inter     = compute_intra_inter(embeddings, meta)

        elapsed = time.time() - t0

        intra_dists = np.array([r["distance"] for r in intra])
        inter_dists = np.array([r["distance"] for r in inter])

        ratio = intra_dists.mean() / inter_dists.mean() if inter_dists.mean() > 0 else np.nan

        log.info(
            f"  {level}: {len(intra)} intra pairs, {len(inter)} inter pairs — "
            f"intra_mean={intra_dists.mean():.6f}, "
            f"inter_mean={inter_dists.mean():.6f}, "
            f"ratio={ratio:.4f}, "
            f"time={elapsed:.2f}s"
        )

        # Save distances
        out_path = out_dir / f"distances_{level}.npz"
        np.savez_compressed(
            out_path,
            intra_distances=intra_dists,
            inter_distances=inter_dists,
            intra_meta=np.array(json.dumps(intra)),
            inter_meta=np.array(json.dumps(inter)),
        )

        report[level] = {
            "n_intra_pairs":    len(intra),
            "n_inter_pairs":    len(inter),
            "intra_mean":       round(float(intra_dists.mean()), 8),
            "intra_std":        round(float(intra_dists.std()),  8),
            "inter_mean":       round(float(inter_dists.mean()), 8),
            "inter_std":        round(float(inter_dists.std()),  8),
            "intra_inter_ratio": round(float(ratio),             6),
            "computation_time_s": round(elapsed, 4),
        }

    # Save report
    report_path = out_dir / "distances_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Report written to {report_path}")

    # Print summary table
    print("\n── Distance summary ──────────────────────────────────────────────────")
    print(f"{'Level':<10} {'Intra mean':>12} {'Inter mean':>12} {'Ratio':>8} {'Time (s)':>10}")
    print("─" * 58)
    for level, s in report.items():
        print(
            f"{level:<10} {s['intra_mean']:>12.6f} {s['inter_mean']:>12.6f} "
            f"{s['intra_inter_ratio']:>8.4f} {s['computation_time_s']:>10.2f}"
        )
    print()


if __name__ == "__main__":
    main()
