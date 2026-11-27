"""Package existing data for Colab. No model loading, inference or training."""
import csv
import json
from pathlib import Path
import random
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ingestion.basil_loader import list_event_ids, load_event
from rewriting.contracts import digest


def prepare(output=ROOT / "artifacts/colab/newslens_colab_data.zip"):
    manifest = json.loads((ROOT / "bert_8ft/split_manifest.json").read_text())
    train = sorted(manifest["train_events"])
    random.Random(42).shuffle(train)
    splits = {"train": sorted(train[10:]), "validation": sorted(train[:10]),
              "test": sorted(manifest["test_events"])}
    assert set().union(*map(set, splits.values())) == set(list_event_ids())
    assigned = {eid: split for split, ids in splits.items() for eid in ids}
    records, review = [], []
    for eid in sorted(assigned):
        articles = [{"source": a.source, "raw_text": a.raw_text} for a in load_event(eid)]
        source_hash = digest(articles)
        records.append({"event_id": eid, "split": assigned[eid], "articles": articles,
                        "source_hash": source_hash})
        cached_path = ROOT / f"data/basil_neutral_reports/{eid}.json"
        cached = json.loads(cached_path.read_text(encoding="utf-8")) if cached_path.exists() else {}
        review.append({"event_id": eid, "source_hash": source_hash,
                       "target_text": cached.get("report", ""), "reviewed": "false",
                       "reviewer": "", "target_origin": "legacy_teacher_draft" if cached else "",
                       "review_notes": "Review against the source evidence before use."})
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, removed, seen = {}, {}, set()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        # Preserve held-out examples first; exclude normalized source OR target reuse.
        for split, filename in [("test", "test"), ("validation", "dev"), ("train", "train")]:
            clean = []
            dropped = 0
            for line in (ROOT / f"data/wnc/{filename}.jsonl").read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                source, target = row["source"].strip(), row["target"].strip()
                normalize = lambda text: " ".join(text.casefold().split())
                keys = {digest(normalize(source)), digest(normalize(target))}
                if not source or not target or normalize(source) == normalize(target) or keys & seen:
                    dropped += 1
                    continue
                seen.update(keys)
                clean.append({"id": digest([source, target]), "source": source, "target": target})
            counts[split], removed[split] = len(clean), dropped
            archive.writestr(f"wnc/{split}.jsonl", "\n".join(json.dumps(r) for r in clean) + "\n")
        archive.writestr("basil/events.jsonl", "\n".join(json.dumps(r) for r in records) + "\n")
        import io
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(review)
        archive.writestr("basil/review.csv", stream.getvalue())
        metadata = {"seed": 42, "basil_splits": splits, "wnc_counts": counts,
                    "wnc_removed": removed, "basil_hash": digest(records),
                    "limitations": ["WNC JSONL lacks page/revision IDs; exact normalized text "
                                     "deduplication does not establish page-level isolation.",
                                     "Legacy report drafts are unreviewed synthetic teacher outputs."]}
        archive.writestr("manifest.json", json.dumps(metadata, indent=2))
    print(json.dumps({"package": str(output), "wnc": counts, "removed": removed,
                      "basil": {k: len(v) for k, v in splits.items()}}, indent=2))
    return output


if __name__ == "__main__":
    prepare()
