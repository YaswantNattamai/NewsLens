"""
WNC loader — Wiki Neutrality Corpus (Pryzant et al., AAAI 2020).

Downloads, extracts, and prepares aligned (biased -> neutral) sentence pairs
for fine-tuning the bias rewriting model.

The WNC dataset provides aligned pairs from Wikipedia NPOV edit histories:
- biased.word.train (~53.8k pairs)
- biased.word.dev (700 pairs)
- biased.word.test (1,000 pairs)

TSV columns:
  [0] Revision ID
  [1] Source tokenized (WordPiece subwords)
  [2] Target tokenized (WordPiece subwords)
  [3] Source raw sentence (natural text)
  [4] Target raw sentence (natural text)
  [5] POS tags
  [6] Dependency parse tags

We extract columns 3 and 4 (the raw natural sentences) so Flan-T5 learns
on natural phrasing rather than WordPiece artifacts.
"""
import json
import os
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

WNC_DATA_DIR = Path(os.getenv("WNC_DATA_DIR", "./data/wnc"))

WNC_URLS = [
    "https://nlp.stanford.edu/projects/bias/bias_data.zip",
    "https://www.dropbox.com/s/qol3rmn0rq0dfhn/bias_data.zip?dl=1",
    "http://bit.ly/bias-corpus",
]


def download_wnc(dest_dir: Path) -> Path:
    """
    Downloads bias_data.zip and extracts the WNC directory.
    Returns path to extracted WNC directory.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = dest_dir / "raw"
    wnc_dir = raw_dir / "bias_data" / "WNC"

    if wnc_dir.exists() and (wnc_dir / "biased.word.train").exists():
        return wnc_dir

    # Check if a cached zip is in scratch or dest_dir
    local_zip = dest_dir / "bias_data.zip"
    scratch_zip = Path("scratch/bias_data.zip")

    if not local_zip.exists():
        if scratch_zip.exists():
            print(f"Using local cached zip: {scratch_zip}")
            shutil.copyfile(scratch_zip, local_zip)
        else:
            downloaded = False
            for url in WNC_URLS:
                print(f"Attempting download from {url}...")
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=60) as resp, open(local_zip, "wb") as out:
                        total = int(resp.headers.get("Content-Length", 0))
                        dl_bytes = 0
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            out.write(chunk)
                            dl_bytes += len(chunk)
                            if total > 0:
                                mb = dl_bytes / (1024 * 1024)
                                tot_mb = total / (1024 * 1024)
                                print(f"\rDownloading WNC: {mb:.1f} / {tot_mb:.1f} MB", end="", flush=True)
                        print("\nDownload complete.")
                    downloaded = True
                    break
                except Exception as e:
                    print(f"\nFailed to download from {url}: {e}")
                    if local_zip.exists():
                        local_zip.unlink()

            if not downloaded:
                raise RuntimeError(
                    f"Could not download WNC dataset from any known mirror. "
                    f"Please download bias_data.zip manually into {dest_dir}"
                )

    print(f"Extracting {local_zip}...")
    with zipfile.ZipFile(local_zip, "r") as zf:
        # Extract only bias_data/WNC/ members to conserve disk space
        members = [m for m in zf.namelist() if m.startswith("bias_data/WNC/") and not m.startswith("__MACOSX")]
        zf.extractall(raw_dir, members=members)

    return wnc_dir


def load_split(tsv_path: Path) -> list[dict]:
    """
    Parses a WNC TSV file, extracting raw source (col 3) and raw target (col 4).
    Returns list of dicts: [{'source': str, 'target': str}, ...]
    """
    if not tsv_path.exists():
        raise FileNotFoundError(f"TSV file not found: {tsv_path}")

    pairs = []
    with open(tsv_path, "r", encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f):
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 5:
                continue
            src = parts[3].strip()
            tgt = parts[4].strip()
            if src and tgt:
                pairs.append({"source": src, "target": tgt})
    return pairs


def write_jsonl(rows: list[dict], path: Path) -> None:
    """Writes list of dicts to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_wnc(
    dest_dir: Path = WNC_DATA_DIR,
    train_n: int = 30000,
    seed: int = 42,
) -> dict[str, Path]:
    """
    Prepares WNC dataset splits:
    - train.jsonl (subsampled to train_n with seed)
    - dev.jsonl (700 pairs)
    - test.jsonl (1,000 pairs)
    """
    wnc_dir = download_wnc(dest_dir)

    print(f"Loading raw WNC splits from {wnc_dir}...")
    raw_train = load_split(wnc_dir / "biased.word.train")
    raw_dev = load_split(wnc_dir / "biased.word.dev")
    raw_test = load_split(wnc_dir / "biased.word.test")

    print(f"Raw pairs loaded - Train: {len(raw_train)}, Dev: {len(raw_dev)}, Test: {len(raw_test)}")

    if train_n and len(raw_train) > train_n:
        rng = random.Random(seed)
        train_rows = rng.sample(raw_train, train_n)
        print(f"Subsampled train to {train_n} pairs (seed={seed})")
    else:
        train_rows = raw_train

    out_train = dest_dir / "train.jsonl"
    out_dev = dest_dir / "dev.jsonl"
    out_test = dest_dir / "test.jsonl"

    write_jsonl(train_rows, out_train)
    write_jsonl(raw_dev, out_dev)
    write_jsonl(raw_test, out_test)

    print(f"Wrote {out_train} ({len(train_rows)} rows)")
    print(f"Wrote {out_dev} ({len(raw_dev)} rows)")
    print(f"Wrote {out_test} ({len(raw_test)} rows)")

    return {
        "train": out_train,
        "dev": out_dev,
        "test": out_test,
    }


if __name__ == "__main__":
    prepare_wnc()
