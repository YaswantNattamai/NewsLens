"""Author self-contained Colab notebooks. Does not execute any notebook cells."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "notebooks/llm_colab"


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "source": text.splitlines(keepends=True),
            "execution_count": None, "outputs": []}


INSTALL = '''# Run on Colab only. PyTorch is supplied by the GPU runtime.
import os, sys, subprocess
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
    "transformers==4.57.3", "peft==0.18.0", "accelerate==1.10.1",
    "datasets==3.6.0", "sentencepiece==0.2.0", "rouge-score==0.1.2",
    "sacrebleu==2.4.2", "protobuf==5.28.3"])
# If Colab reports already-imported packages, restart the session and continue here.
'''

DATA_SETUP = '''from google.colab import drive, files
from pathlib import Path
import json, csv, zipfile, sys, shutil
drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/NewsLens_LLM')
ROOT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 'data'
DATA.mkdir(exist_ok=True)
if not (DATA / 'manifest.json').exists():
    print('Upload artifacts/colab/newslens_colab_data.zip from your project.')
    uploaded = files.upload()
    candidates = [Path(name) for name in uploaded if name.endswith('.zip')]
    if len(candidates) != 1:
        raise ValueError('Upload exactly one data ZIP')
    with zipfile.ZipFile(candidates[0]) as archive:
        for member in archive.infolist():
            target = (DATA / member.filename).resolve()
            if not target.is_relative_to(DATA.resolve()):
                raise ValueError('Unsafe ZIP member')
        archive.extractall(DATA)
print(json.dumps(json.loads((DATA / 'manifest.json').read_text()), indent=2))
REVIEW_CSV = DATA / 'basil/review.csv'
'''


def shared_sources():
    sources = {"rewriting/__init__.py": "", "colab/__init__.py": ""}
    for name in ["rewriting/contracts.py", "rewriting/local_model.py", "colab/experiment.py", "colab/compare.py", "colab/prototype.py"]:
        sources[name] = (ROOT / name).read_text(encoding="utf-8")
    return '''# Embed the SAME preprocessing and runner in every notebook; no repo clone needed.
runtime = Path('/content/newslens_runtime')
runtime.mkdir(exist_ok=True)
''' + f"sources = {sources!r}\n" + '''for name, text in sources.items():
    target = runtime / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding='utf-8')
sys.path.insert(0, str(runtime))
'''


def write(name, cells):
    DEST.mkdir(parents=True, exist_ok=True)
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "colab": {"name": name, "provenance": []}, "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells}
    for index, cell in enumerate(cells):
        cell["id"] = f"cell-{index:03}"
    (DEST / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")


DRAFT = '''# Optional GPU draft generation. These are synthetic drafts, NOT reviewed targets.
# Existing cached teacher drafts remain labelled as such; blank targets get local-model drafts.
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from huggingface_hub import model_info
from rewriting.contracts import synthesis_prompt
from colab.experiment import read_jsonl
assert torch.cuda.is_available(), 'Select a Colab GPU runtime'
teacher = 'google/flan-t5-large'
revision = model_info(teacher).sha
tokenizer = AutoTokenizer.from_pretrained(teacher, revision=revision)
model = AutoModelForSeq2SeqLM.from_pretrained(teacher, revision=revision).to('cuda').eval()
events = read_jsonl(DATA / 'basil/events.jsonl')
with REVIEW_CSV.open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
by_id = {row['event_id']: row for row in rows}
def save_reviews():
    temporary = REVIEW_CSV.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(REVIEW_CSV)
for event in events:
    row = by_id[event['event_id']]
    if row['target_text'].strip():
        continue
    prompt, coverage = synthesis_prompt(event['articles'], tokenizer, 1024)
    inputs = tokenizer(prompt, return_tensors='pt', truncation=False).to('cuda')
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=256, num_beams=4, do_sample=False)
    row['target_text'] = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    row['target_origin'] = f'{teacher}@{revision}:synthetic_draft'
    row['reviewed'], row['reviewer'] = 'false', ''
    save_reviews()  # resume safely after a Colab disconnect
    print('Draft saved:', event['event_id'], event['split'])
del model
torch.cuda.empty_cache()
'''

REVIEW = '''# Human review editor. Run this cell and edit each report before accepting.
# Review against BOTH the displayed model evidence and the original articles.
import ipywidgets as widgets
from IPython.display import display, clear_output
from colab.experiment import read_jsonl
from rewriting.contracts import synthesis_prompt
from transformers import AutoTokenizer
review_tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-base')
events = read_jsonl(DATA / 'basil/events.jsonl')
with REVIEW_CSV.open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))
by_id = {row['event_id']: row for row in rows}
picker = widgets.Dropdown(options=[(e['event_id'] + ' / ' + e['split'], e['event_id']) for e in events])
editor = widgets.Textarea(layout=widgets.Layout(width='100%', height='220px'))
reviewer = widgets.Text(description='Reviewer:')
notes = widgets.Text(description='Notes:')
check = widgets.Checkbox(value=False, description='Facts/attribution/coverage checked against evidence')
save = widgets.Button(description='Save reviewed target')
output = widgets.Output()
def show_event(change=None):
    row = by_id[picker.value]
    editor.value, notes.value = row['target_text'], row.get('review_notes', '')
    check.value = False
    event = next(e for e in events if e['event_id'] == picker.value)
    with output:
        clear_output()
        prompt, coverage = synthesis_prompt(event['articles'], review_tokenizer, 1024)
        print('MODEL EVIDENCE (target claims must be supported here):\\n', prompt)
        for article in event['articles']:
            print('\\nFULL SOURCE:', article['source'], '\\n', article['raw_text'])
def save_target(_):
    if not check.value or not reviewer.value.strip() or not editor.value.strip():
        raise ValueError('Review checklist, reviewer name and nonempty target are required')
    row = by_id[picker.value]
    row.update(target_text=editor.value.strip(), reviewed='true', reviewer=reviewer.value.strip(),
               review_notes=notes.value)
    temporary = REVIEW_CSV.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(REVIEW_CSV)
    print('Saved review:', picker.value)
picker.observe(show_event, names='value'); save.on_click(save_target)
display(picker, output, editor, reviewer, notes, check, save)
show_event()
'''


def main():
    write("00_synthesis_targets_and_review.ipynb", [
        markdown("# Prepare synthesis targets\nRun only on Colab. Drafts from an open model or existing teacher caches "
                 "must be edited/reviewed before training. Complete all 100 event reviews for the frozen suite; "
                 "keep test reference review independent from model output selection. No Gemini key is required."),
        code(INSTALL), code(DATA_SETUP), code(shared_sources()),
        markdown("## Optional draft generation\nSkip the next cell if you will write the targets yourself. "
                 "Do not treat generated drafts as neutral gold reports. Input uses the same 1024-token evidence policy as synthesis runs."),
        code(DRAFT), markdown("## Review and revise\nMaterial target claims must fit the displayed evidence. "
            "Targets must fit 256 output tokens; the training preflight rejects longer validation references. "
            "Do not change reviewed targets after starting experiments. Use a fresh suite directory if targets change."),
        code(REVIEW), code("files.download(str(REVIEW_CSV))\n")])
    experiments = []
    for task, first in [("rewriting", 1), ("synthesis", 5)]:
        for offset, (label, rank, seed) in enumerate([
            ("base", 0, 42), ("lora_r8", 8, 42), ("lora_r16", 16, 42), ("lora_r8_seed43", 8, 43)]):
            name = f"{first + offset:02}_{task}_{label}.ipynb"
            config = {"experiment_id": f"{task}_{label}", "task": task,
                      "base_model": "google/flan-t5-base", "rank": rank, "seed": seed,
                      "epochs": 5, "learning_rate": 2e-4, "batch_size": 2,
                      "gradient_accumulation_steps": 8, "num_beams": 4,
                      "max_input_tokens": 256 if task == "rewriting" else 1024,
                      "max_new_tokens": 128 if task == "rewriting" else 256}
            experiments.append(config)
            write(name, [markdown(f"# {task}: {label}\nControlled experiment with shared data, base revision, "
                "preprocessing and decoding. Base means no task-specific fine-tuning. "
                "Rank comparison fixes alpha/r=2. Seed 43 repeats rank 8; two seeds are only a limited stability check. "
                "Run on Colab GPU only. Drive stores checkpoints and exports. No results are precomputed."),
                code(INSTALL), code(DATA_SETUP), code(shared_sources()),
                code("CONFIG = " + repr(config) + "\nEVALUATE_TEST = False  # Freeze choices before enabling.\n"
                     "RUN_NAME = CONFIG['experiment_id']\n"
                     "RUN_DIR = ROOT / 'runs' / RUN_NAME\n"
                     "RESUME_CHECKPOINT = None  # Set an existing checkpoint directory after interruption.\n"
                     "if (RUN_DIR / 'results.json').exists():\n"
                     "    raise ValueError('Completed run exists. Keep it for comparison; use a new RUN_NAME for a new run.')\n"
                     "print(CONFIG)\n"),
                markdown("## Train and validate\nSynthesis requires all reviewed train/validation targets. "
                     "Validation loss selects the checkpoint. Validation generation is scored after reload of the merged export. "
                     "Final test is disabled by default. Training uses FP32 for stability and gradient checkpointing for memory."),
                code("from colab.experiment import run\n"
                     "results = run(CONFIG, DATA, RUN_DIR, review_csv=REVIEW_CSV,\n"
                     "              evaluate_test=EVALUATE_TEST, resume_from_checkpoint=RESUME_CHECKPOINT)\n"),
                markdown("## Download deployment + results\nThe ZIP contains a standalone merged model; "
                     "no adapter-base download is needed on the laptop. Keep Drive checkpoints for resuming training."),
                code("import shutil\n"
                     "export = ROOT / 'exports' / RUN_NAME\nexport.mkdir(parents=True, exist_ok=True)\n"
                     "shutil.copytree(RUN_DIR / 'deployment', export / 'deployment', dirs_exist_ok=True)\n"
                     "for source in RUN_DIR.glob('*.json*'):\n    shutil.copy2(source, export / source.name)\n"
                     "archive = shutil.make_archive(str(export), 'zip', root_dir=export)\n"
                     "files.download(archive)\n")])
    write("09_compare_and_final_test.ipynb", [
        markdown("# Compare configurations and evaluate the frozen final test\n"
            "Validation tables support model selection. Test results are reported separately. "
            "Do not tune using test scores. ROUGE/BLEU measure similarity, not factual correctness. "
            "Use the exported blind review sheet for factual support, attribution and coverage judgments."),
        code(INSTALL), code(DATA_SETUP), code(shared_sources()),
        code("from colab.compare import compare_runs, final_test\n"
             "compare_runs(ROOT / 'runs', ROOT / 'comparison')\n"),
        markdown("## Final test (opt-in)\nSet the frozen run names once decisions are fixed. "
            "Evaluation loads exported models, bypasses all report caches and never trains. "
            "For a predeclared research comparison you may evaluate all fixed configurations once; "
            "do not subsequently tune on those test results."),
        code("FROZEN_RUNS = []  # Example: ['rewriting_lora_r8', 'synthesis_lora_r8']\n"
             "for run_name in FROZEN_RUNS:\n"
             "    final_test(ROOT / 'runs' / run_name, DATA, REVIEW_CSV)\n"
             "compare_runs(ROOT / 'runs', ROOT / 'comparison')\n"),
        code("archive = shutil.make_archive(str(ROOT / 'comparison'), 'zip', ROOT / 'comparison')\nfiles.download(archive)\n")])
    (DEST / "experiment_matrix.json").write_text(json.dumps(experiments, indent=2))
    write("10_report_prototype_FIRST.ipynb", [
        markdown("# Run this first: report prototype\nThis exports pretrained Flan-T5-base for the NewsLens report panel. "
                 "No fine-tuning, target reports or research comparisons are required. Run on a Colab GPU. "
                 "It is a baseline demonstration; factual quality is not established."),
        code(INSTALL), code(DATA_SETUP), code(shared_sources()),
        code("from colab.prototype import export_prototype\n"
             "RUN_DIR = ROOT / 'prototype_runs' / 'synthesis_prototype_base'\n"
             "demo = export_prototype(DATA, RUN_DIR)\n"),
        markdown("## Download the model\nIf resuming after a completed export, skip the generation cell and run this cell. "
                 "The prototype lives outside the research runs directory so it cannot contaminate comparison tables."),
        code("RUN_DIR = ROOT / 'prototype_runs' / 'synthesis_prototype_base'\n"
             "export = ROOT / 'exports' / 'synthesis_prototype_base'\nexport.mkdir(parents=True, exist_ok=True)\n"
             "shutil.copytree(RUN_DIR / 'deployment', export / 'deployment', dirs_exist_ok=True)\n"
             "shutil.copy2(RUN_DIR / 'prototype_demo.json', export / 'prototype_demo.json')\n"
             "archive = shutil.make_archive(str(export), 'zip', root_dir=export)\nfiles.download(archive)\n"),
        markdown("## Activate in NewsLens\nFrom the original project folder on the laptop run:\n\n"
                 "```powershell\n.venv\\Scripts\\python.exe scripts/install_llm_artifact.py "
                 "\"C:\\path\\to\\synthesis_prototype_base.zip\" --allow-baseline\n```\n\n"
                 "Restart the backend and reopen an analyzed event. The report panel will say pretrained baseline. "
                 "For later fine-tuning use 02 for sentence rewriting; prepare reviewed targets in 00 before synthesis run 06.")])
    print(f"Authored {len(list(DEST.glob('*.ipynb')))} notebooks; no cells executed.")


if __name__ == "__main__":
    main()
