"""
Stage 1 – prepare_data.py
─────────────────────────
Parses the ru-fr_interference corpus (manually downloaded from
https://www.ortolang.fr/market/corpora/ru-fr_interference/v1
and placed in data/raw/) to locate individual word tokens from
Praat TextGrid annotations, and writes a manifest CSV with columns:

    file_id, speaker, l1, word, start, end, wav_path

The corpus is organised as one folder per speaker (e.g. SD/, KL/, CB/),
each containing paired .wav and .TextGrid files. Speaker metadata
(L1, age, gender, proficiency levels) is read from metadata_RUFR.csv.
The 12 target words are read from RUFRcorr.csv (the 'distractor' entry
is excluded). Each speaker produced up to 6 repetitions of each word.

Usage (called by DVC):
    python src/prepare_data.py
"""

import re
import csv
import json
import logging
from pathlib import Path
from collections import defaultdict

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


# ── metadata loaders ──────────────────────────────────────────────────────────

def load_speaker_metadata(raw_dir: Path) -> dict[str, dict]:
    """
    Read metadata_RUFR.csv and return a dict keyed by speaker code, e.g.:
        {"SD": {"l1": "fr", "age": "21", "gender": "f", ...}, ...}
    """
    path = raw_dir / "metadata_RUFR.csv"
    metadata = {}
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            spk = row["spk"].strip().upper()
            metadata[spk] = {
                "l1":      row["L1"].strip(),
                "age":     row["Age"].strip(),
                "gender":  row["Gender"].strip(),
                "fr_level": row["FR level"].strip(),
                "ru_level": row["RU level"].strip(),
            }
    log.info(f"Loaded metadata for {len(metadata)} speakers.")
    return metadata


def load_target_words(raw_dir: Path) -> set[str]:
    """
    Read RUFRcorr.csv and return the set of target words,
    excluding the 'distractor' entry (IPA = N/A).
    Words are lowercased and stripped for matching against TextGrid labels.
    """
    path = raw_dir / "RUFRcorr.csv"
    words = set()
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            ipa = row["Ipa"].strip()
            word = row["Word"].strip().lower()
            if ipa == "N/A":
                log.info(f"  Skipping distractor word: '{word}'")
                continue
            words.add(word)
    log.info(f"Loaded {len(words)} target words: {sorted(words)}")
    return words


# ── TextGrid parser (no external dependency) ──────────────────────────────────

def parse_textgrid(path: Path) -> list[dict]:
    """
    Parse a Praat TextGrid file (long or short format) and return a list of
        {"tier": str, "start": float, "end": float, "text": str}
    for every non-empty interval on every IntervalTier.
    """
    content = path.read_text(encoding="utf-8", errors="replace")
    content = content.replace("\r\n", "\n").replace("\r", "\n")

    tier_pattern = re.compile(r'name\s*=\s*"([^"]*)"', re.MULTILINE)
    interval_pattern = re.compile(
        r'xmin\s*=\s*([\d.eE+\-]+)\s*\n\s*xmax\s*=\s*([\d.eE+\-]+)\s*\n\s*(?:text|mark)\s*=\s*"([^"]*)"',
        re.MULTILINE,
    )

    intervals = []
    for block in re.split(r'\bitem\s*\[\d+\]\s*:', content)[1:]:
        name_match = tier_pattern.search(block)
        tier_name = name_match.group(1) if name_match else "unknown"
        for m in interval_pattern.finditer(block):
            text = m.group(3).strip()
            if text:
                intervals.append({
                    "tier":  tier_name,
                    "start": float(m.group(1)),
                    "end":   float(m.group(2)),
                    "text":  text,
                })
    return intervals


def find_matching_textgrid(wav_path: Path) -> Path | None:
    """Return the .TextGrid file paired with wav_path, or None."""
    for ext in (".TextGrid", ".textgrid", ".tg"):
        candidate = wav_path.with_suffix(ext)
        if candidate.exists():
            return candidate
    return None


# ── manifest builder ──────────────────────────────────────────────────────────

def build_manifest(raw_dir, processed_dir, min_speakers, min_reps):
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    speaker_meta = load_speaker_metadata(raw_dir)
    target_words = load_target_words(raw_dir)

    wav_files = sorted(raw_dir.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(
            f"No .wav files found in {raw_dir}. "
            "Place the corpus speaker folders there before running this script."
        )
    log.info(f"Found {len(wav_files)} wav files.")

    rows = []
    skipped_no_tg = 0
    skipped_no_meta = 0

    for wav_path in wav_files:
        speaker = wav_path.parent.name.upper()

        if speaker not in speaker_meta:
            log.debug(f"No metadata for speaker '{speaker}', skipping {wav_path.name}.")
            skipped_no_meta += 1
            continue

        tg_path = find_matching_textgrid(wav_path)
        if tg_path is None:
            skipped_no_tg += 1
            continue

        try:
            intervals = parse_textgrid(tg_path)
        except Exception as e:
            log.warning(f"Failed to parse {tg_path}: {e}")
            continue

        meta = speaker_meta[speaker]

        for iv in intervals:
            word = iv["text"].strip().lower()

            # Keep only the 12 known target words
            if word not in target_words:
                continue

            rows.append({
                "file_id": wav_path.stem,
                "speaker": speaker,
                "l1":      meta["l1"],
                "word":    word,
                "start":   iv["start"],
                "end":     iv["end"],
                "wav_path": str(wav_path.resolve()),
            })

    log.info(f"Skipped {skipped_no_tg} wav files with no matching TextGrid.")
    log.info(f"Skipped {skipped_no_meta} wav files with no speaker metadata.")
    log.info(f"Total target-word intervals found: {len(rows)}")

    # ── Filter: keep words with >= min_speakers speakers,
    #            each speaker having >= min_reps recordings ──────
    spk_word_count: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        spk_word_count[row["word"]][row["speaker"]] += 1

    valid_words = {
        word for word, spk_counts in spk_word_count.items()
        if sum(1 for c in spk_counts.values() if c >= min_reps) >= min_speakers
    }

    filtered = [r for r in rows if r["word"] in valid_words]
    n_speakers = len({r["speaker"] for r in filtered})
    log.info(
        f"After filtering: {len(filtered)} intervals, "
        f"{len(valid_words)} words, {n_speakers} speakers."
    )

    if not filtered:
        log.warning(
            "No intervals survived filtering. "
            "Consider lowering min_speakers or min_reps_per_speaker in params.yaml."
        )

    # ── Write manifest ────────────────────────────────────────────
    manifest_path = processed_dir / "manifest.csv"
    fieldnames = ["file_id", "speaker", "l1", "word", "start", "end", "wav_path"]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered)
    log.info(f"Manifest written to {manifest_path}")

    # ── Write stats (tracked by DVC as a metric) ──────────────────
    stats = {
        "n_intervals": len(filtered),
        "n_words":     len(valid_words),
        "n_speakers":  n_speakers,
        "speakers":    sorted({r["speaker"] for r in filtered}),
        "words":       sorted(valid_words),
        "l1_counts":   {
            l1: len({r["speaker"] for r in filtered if r["l1"] == l1})
            for l1 in ("fr", "ru")
        },
    }
    stats_path = processed_dir / "stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    log.info(f"Stats written to {stats_path}")

    return manifest_path


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    params = load_params()
    dp = params["data"]
    build_manifest(
        raw_dir=dp["raw_dir"],
        processed_dir=dp["processed_dir"],
        min_speakers=dp["min_speakers"],
        min_reps=dp["min_reps_per_speaker"],
    )


if __name__ == "__main__":
    main()
