"""Bundle authored notebooks and whitelisted data; never execute notebooks."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "artifacts/colab/NewsLens_LLM_Colab.zip"
    paths = [*sorted((ROOT / "notebooks/llm_colab").glob("*.ipynb")),
             ROOT / "notebooks/llm_colab/README.md",
             ROOT / "notebooks/llm_colab/experiment_matrix.json",
             ROOT / "artifacts/colab/newslens_colab_data.zip"]
    audit = ROOT / "artifacts/colab/data_audit.json"
    if audit.exists():
        paths.append(audit)
    if len([p for p in paths if p.suffix == ".ipynb"]) != 11:
        raise ValueError("Expected eleven authored notebooks")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("START_HERE.txt",
            "NewsLens Colab LLM suite\n\n"
            "1. Extract this ZIP. Read notebooks/llm_colab/README.md.\n"
            "2. For the quickest report prototype, upload notebook 10 to Colab and select a GPU runtime.\n"
            "3. Upload artifacts/colab/newslens_colab_data.zip when prompted.\n"
            "4. Install the prototype export with --allow-baseline, then run rewriting experiments 01-04.\n"
            "5. Use notebook 00 to draft/edit/review synthesis targets, then run 05-08.\n"
            "6. Use notebook 09 for comparisons, charts, human review and final tests.\n"
            "7. Download selected trained export ZIPs; install them from the original\n"
            "   project using scripts/install_llm_artifact.py and restart its backend.\n\n"
            "No trained weights or pre-filled experiment results are included.\n"
            "No notebook cells were executed on the laptop. Synthesis requires reviewed\n"
            "targets because BASIL does not provide gold combined reports.\n")
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
    print(f"Created {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
