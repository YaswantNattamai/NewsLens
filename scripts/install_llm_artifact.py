"""Install a Colab export ZIP and configure its local path. No inference or training."""
import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def install(archive_path, destination=None, allow_baseline=False):
    from dotenv import set_key
    from rewriting.local_model import artifact_metadata
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        candidates = [n for n in names if n.endswith("deployment/newslens_config.json")]
        if len(candidates) != 1:
            raise ValueError("ZIP must contain exactly one deployment/newslens_config.json")
        config_name = candidates[0]
        config = json.loads(archive.read(config_name))
        task = config.get("task")
        if task not in ("rewriting", "synthesis") or config.get("format") != "merged":
            raise ValueError("Expected a merged NewsLens rewriting/synthesis artifact")
        if not config.get("trained") and not allow_baseline:
            raise ValueError("This is an untrained baseline. Pass --allow-baseline only for an explicit baseline demo.")
        if config.get("prompt_version") != "newslens-v1":
            raise ValueError("Unsupported artifact prompt version")
        target = Path(destination) if destination else ROOT / "models" / ("rewriter" if task == "rewriting" else "synthesizer")
        target = target.resolve()
        if not target.is_relative_to((ROOT / "models").resolve()):
            raise ValueError("Install destination must be inside this project's models directory")
        if target.exists():
            raise FileExistsError("Destination exists; use --destination models/<experiment-name> to preserve it")
        target.parent.mkdir(parents=True, exist_ok=True)
        prefix = config_name[:-len("newslens_config.json")]
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            staged = Path(temporary) / "model"
            staged.mkdir()
            for info in archive.infolist():
                if not info.filename.startswith(prefix) or info.is_dir():
                    continue
                relative = PurePosixPath(info.filename[len(prefix):])
                if relative.is_absolute() or ".." in relative.parts or any(":" in part or "\\" in part for part in relative.parts):
                    raise ValueError("Unsafe artifact ZIP member")
                output = staged.joinpath(*relative.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, output.open("wb") as stream:
                    shutil.copyfileobj(source, stream)
            if not (staged / "config.json").exists() or not (staged / "tokenizer_config.json").exists():
                raise ValueError("Model config/tokenizer files are missing")
            if not list(staged.glob("*.safetensors")):
                raise ValueError("Merged model weights are missing")
            artifact_metadata(staged, task)  # Validate serving contract without loading weights.
            staged.rename(target)
    key = "REWRITE_MODEL_DIR" if task == "rewriting" else "SYNTHESIS_MODEL_DIR"
    set_key(str(ROOT / ".env"), key, target.relative_to(ROOT).as_posix())
    print(f"Installed {config['experiment_id']}; configured {key}. Restart the backend.")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--allow-baseline", action="store_true")
    args = parser.parse_args()
    install(args.archive, args.destination, args.allow_baseline)
