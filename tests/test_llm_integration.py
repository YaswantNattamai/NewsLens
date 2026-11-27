"""Contract/cache tests use fakes; no weights, training or notebook execution."""
import ast
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from rewriting import synthesize
from rewriting.contracts import digest, synthesis_prompt
from rewriting.local_model import artifact_metadata


class Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return text.split() + (["EOS"] if add_special_tokens else [])


def artifact(tmp_path, task="synthesis"):
    path = tmp_path / "model"
    path.mkdir()
    (path / "model.safetensors").write_bytes(b"fake-not-loaded")
    (path / "newslens_config.json").write_text(json.dumps({
        "task": task, "prompt_version": "newslens-v1", "format": "merged",
        "max_input_tokens": 150, "max_new_tokens": 50, "num_beams": 4}))
    return path


ARTICLES = [{"source": "fox", "raw_text": "A senator spoke today. The vote was 20 to 10."},
            {"source": "nyt", "raw_text": "A vote was held today. A senator disputed the proposal."}]


def test_budget_represents_every_outlet_without_tail_truncation():
    articles = [{"source": "a", "raw_text": "One fact here. " * 100},
                {"source": "b", "raw_text": "Other source fact. " * 100}]
    prompt, coverage = synthesis_prompt(articles, Tokenizer(), 90)
    assert len(Tokenizer().encode(prompt)) <= 90
    assert all(s["selected_sentences"] > 0 for s in coverage["sources"])
    assert "=== a ===" in prompt and "=== b ===" in prompt
    with pytest.raises(ValueError):
        synthesis_prompt(articles, Tokenizer(), 5)


def test_missing_model_never_serves_teacher_cache_or_calls_gemini(tmp_path):
    with patch.dict("os.environ", {"GEMINI_API_KEY": "must-never-be-used"}), \
         patch.object(synthesize, "get_cached_report", side_effect=AssertionError("teacher cache read")):
        result = synthesize.synthesize_neutral_report(ARTICLES, "known-event", str(tmp_path / "missing"))
    assert result["method"] == "unavailable" and not result["report"]
    assert result["message"]


def test_cache_keys_include_model_and_article_content_and_can_be_bypassed(tmp_path):
    model_dir = artifact(tmp_path)
    config = artifact_metadata(model_dir, "synthesis")[1]
    with patch.object(synthesize, "CACHE_DIR", tmp_path / "cache"), \
         patch.object(synthesize, "load_local_model", return_value=(Tokenizer(), object(), "synthesis", config, "v1")), \
         patch.object(synthesize, "artifact_metadata", return_value=(model_dir, config, "v1")), \
         patch.object(synthesize, "generate_text", return_value=["A factual report."]) as generate:
        first = synthesize.synthesize_neutral_report(ARTICLES, "e", str(model_dir))
        assert first["method"] == "local_model"
        assert synthesize.synthesize_neutral_report(ARTICLES, "e", str(model_dir))["method"] == "cached_local_model"
        assert generate.call_count == 1
        synthesize.synthesize_neutral_report(ARTICLES, "e", str(model_dir), use_cache=False)
        changed = [dict(ARTICLES[0], raw_text="A different fact."), ARTICLES[1]]
        synthesize.synthesize_neutral_report(changed, "e", str(model_dir))
        assert generate.call_count == 3


def test_wrong_task_artifact_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        artifact_metadata(artifact(tmp_path, "rewriting"), "synthesis")


def test_artifact_identity_changes_with_configuration(tmp_path):
    model_dir = artifact(tmp_path)
    old = artifact_metadata(model_dir, "synthesis")[2]
    path = model_dir / "newslens_config.json"
    config = json.loads(path.read_text())
    config["num_beams"] = 2
    path.write_text(json.dumps(config))
    assert artifact_metadata(model_dir, "synthesis")[2] != old


def test_unreviewed_targets_cannot_train(tmp_path):
    import csv
    from colab.experiment import load_records
    basil = tmp_path / "basil"
    basil.mkdir()
    (basil / "events.jsonl").write_text(json.dumps({
        "event_id": "e1", "split": "train", "articles": ARTICLES, "source_hash": digest(ARTICLES)}) + "\n")
    with (basil / "review.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["event_id", "source_hash", "target_text", "reviewed", "reviewer"])
        writer.writeheader()
        writer.writerow(dict(event_id="e1", source_hash=digest(ARTICLES), target_text="Teacher draft", reviewed="false", reviewer=""))
    with pytest.raises(ValueError, match="reviewed targets"):
        load_records(tmp_path, "synthesis", "train")


def test_packaged_data_has_disjoint_events_and_no_secrets():
    import zipfile
    with zipfile.ZipFile("artifacts/colab/newslens_colab_data.zip") as archive:
        assert all(not n.endswith(".env") and "model" not in n for n in archive.namelist())
        manifest = json.loads(archive.read("manifest.json"))
        groups = [set(ids) for ids in manifest["basil_splits"].values()]
        assert sorted(map(len, groups)) == [10, 20, 70]
        assert len(set.union(*groups)) == 100
        assert not any(a & b for i, a in enumerate(groups) for b in groups[i + 1:])
        examples = [set(json.loads(line)["id"] for line in archive.read(f"wnc/{split}.jsonl").splitlines())
                    for split in ["train", "validation", "test"]]
        assert not any(a & b for i, a in enumerate(examples) for b in examples[i + 1:])


def test_notebooks_are_valid_python_and_unexecuted():
    paths = list(Path("notebooks/llm_colab").glob("*.ipynb"))
    assert len(paths) == 11
    for path in paths:
        nb = json.loads(path.read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None and cell["outputs"] == []
                ast.parse("".join(cell["source"]), filename=str(path))


def test_notebooks_embed_current_shared_modules():
    for path in Path("notebooks/llm_colab").glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        found = False
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "sources" for t in node.targets):
                    for name, text in ast.literal_eval(node.value).items():
                        if name.endswith("__init__.py"):
                            continue
                        assert text == Path(name).read_text(encoding="utf-8"), (path, name)
                    found = True
        assert found, path


def test_corrupt_cache_is_regenerated_and_cache_write_failure_keeps_report(tmp_path):
    model_dir = artifact(tmp_path)
    config = artifact_metadata(model_dir, "synthesis")[1]
    with patch.object(synthesize, "CACHE_DIR", tmp_path / "cache"), \
         patch.object(synthesize, "load_local_model", return_value=(Tokenizer(), object(), "synthesis", config, "v1")), \
         patch.object(synthesize, "artifact_metadata", return_value=(model_dir, config, "v1")), \
         patch.object(synthesize, "generate_text", return_value=["A factual report."]):
        synthesize.synthesize_neutral_report(ARTICLES, model_dir=str(model_dir))
        cache = next((tmp_path / "cache").glob("*.json"))
        cache.write_text("broken-json")
        assert synthesize.synthesize_neutral_report(ARTICLES, model_dir=str(model_dir))["method"] == "local_model"
        with patch("tempfile.NamedTemporaryFile", side_effect=OSError("disk unavailable")):
            result = synthesize.synthesize_neutral_report(ARTICLES, model_dir=str(model_dir), use_cache=False)
            assert result["method"] == "local_model"
            # Force a new content key so the cache writer is exercised.
            changed = [dict(ARTICLES[0], raw_text="Another fact."), ARTICLES[1]]
            result = synthesize.synthesize_neutral_report(changed, model_dir=str(model_dir))
            assert result["method"] == "local_model" and result["report"]
            assert result["cache_warning"]


def export_zip(path, *, trained=False, unsafe=False):
    import zipfile
    config = {"task": "synthesis", "format": "merged", "trained": trained,
              "experiment_id": "prototype", "prompt_version": "newslens-v1",
              "max_input_tokens": 1024, "max_new_tokens": 256, "num_beams": 4}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("deployment/newslens_config.json", json.dumps(config))
        archive.writestr("deployment/config.json", "{}")
        archive.writestr("deployment/tokenizer_config.json", "{}")
        archive.writestr("deployment/model.safetensors", b"fake-not-loaded")
        if unsafe:
            archive.writestr("deployment/../../outside.txt", "unsafe")
    return path


def test_installer_baseline_opt_in_and_environment_update(tmp_path, monkeypatch):
    from scripts import install_llm_artifact as installer
    monkeypatch.setattr(installer, "ROOT", tmp_path)
    (tmp_path / ".env").write_text("EXISTING_SETTING=preserved\n")
    archive = export_zip(tmp_path / "export.zip")
    with pytest.raises(ValueError, match="baseline"):
        installer.install(archive)
    target = installer.install(archive, allow_baseline=True)
    assert target == tmp_path / "models/synthesizer"
    environment = (tmp_path / ".env").read_text()
    assert "EXISTING_SETTING=preserved" in environment and "SYNTHESIS_MODEL_DIR='models/synthesizer'" in environment
    with pytest.raises(FileExistsError):
        installer.install(archive, allow_baseline=True)


def test_installer_rejects_zip_traversal(tmp_path, monkeypatch):
    from scripts import install_llm_artifact as installer
    monkeypatch.setattr(installer, "ROOT", tmp_path)
    archive = export_zip(tmp_path / "export.zip", trained=True, unsafe=True)
    with pytest.raises(ValueError, match="Unsafe"):
        installer.install(archive)
    assert not (tmp_path / "outside.txt").exists()


def test_numeric_audit_does_not_count_evidence_identifiers():
    from rewriting.contracts import preservation_flags
    flags = preservation_flags("[2:17] Officials counted 25 votes.", "Officials counted 25 votes.")
    assert flags["missing_numbers"] == [] and flags["added_numbers"] == []
