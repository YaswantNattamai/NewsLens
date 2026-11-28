# NewsLens

NewsLens compares how news outlets cover the same event: named entities, tone,
phrasing, missing topics, and narrative clusters. It also flags sentences with a
trained bias classifier and supports optional sentence rewriting and multi-source
report synthesis.

## Run locally

### This laptop (21 October 2026)

The local `.env` points to the dedicated PostgreSQL `newslens` database.
Credentials stay in `.env`. To create that database if absent and initialize
its tables, run `.venv\Scripts\python.exe scripts/setup_local_db.py` after
PostgreSQL is installed and running. Existing databases are retained.

Open two PowerShell terminals in this folder:

```powershell
# Terminal 1
.\start-backend.ps1
# Terminal 2
.\start-frontend.ps1
```

Open http://127.0.0.1:5173. Stop each server with Ctrl+C.
The startup scripts resolve paths relative to this folder and avoid copied
`pip`/`uvicorn`/`npm` launchers that may reference the previous laptop.
This laptop's existing environment uses Python 3.13 and newer packages than
the original pins below. Do not reinstall the old `requirements.txt` into it.
Keep the original Python 3.11 instructions below for a separate legacy setup.
The proposed generation work and Kaggle handoff are in `llmDoc.txt`.
`requirements-laptop.txt` records the installed environment. The analysis pipeline
has been checked with the local BERT checkpoint on a BASIL event; optional
training scripts and fresh Gemini generation have not been verified with these
versions. With both servers running, repeat the read-only smoke check using
`.venv\Scripts\python.exe scripts/check_local_app.py --event-id 1`.

### Original clean installation

Use Python 3.11, Node.js 18+, and PostgreSQL. From the project root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m spacy download en_core_web_sm
Copy-Item .env.example .env
```

Set `DATABASE_URL` in `.env`. Start your existing PostgreSQL service, or run
`docker compose up -d` for the development database. The API initializes its
schema on startup.

Prepare BASIL once:

```powershell
.venv\Scripts\python.exe scripts/prepare_basil.py
# Or use a local archive:
.venv\Scripts\python.exe scripts/prepare_basil.py --zip-path path\to\BASIL-master.zip
```

Start these in separate terminals:

```powershell
# Backend, from the project root
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Frontend
cd frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open http://127.0.0.1:5173. API documentation is at http://127.0.0.1:8000/docs.
If a local npm launcher is broken but Node and dependencies are installed, use
`node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173` from `frontend`.
Stop both servers with Ctrl+C. Model weights may download on first analysis.

## Dashboard

Select a BASIL event and choose **Load + analyze**, or reopen an already analyzed
event. The dashboard displays raw articles, entities, sentiment, framing,
omission, narrative clusters, flagged sentences, and optional reports/rewrites.

- The light/dark toggle remembers the browser's preference.
- Bias confidence percentages are hidden; all flagged sentences are displayed.
- Each narrative cluster shows one original sentence closest to its center, plus
  the total cluster size and source distribution. It is not a generated summary.
- Live-news controls are temporarily hidden. `POST /live-events` and the frontend
  client remain available; pass `showLiveNews={true}` to EventPicker to restore
  the controls. GDELT ingestion is still supported by the backend.

## Connect a trained bias classifier

Model weights and datasets are intentionally excluded from Git. Download a
complete model ZIP from a training notebook and extract it locally. The current
local installation uses the **fused BERT eight-feature** checkpoint in `bert_8ft`:

```env
BIAS_MODEL_DIR=./bert_8ft
```

Custom notebook exports require the `.pt` state dictionary, `config.json`,
tokenizer files, and `feature_config.json`. The backend reconstructs the custom
classification head and loads all weights strictly; it does not execute the
exported `model_architecture.py`. Standard Hugging Face sequence classifiers
remain supported when no custom feature metadata is present.

Supported custom exports use four or eight features without standardization:
three raw spaCy counts (PERSON, ORG, GPE), signed sentiment confidence, and,
for eight-feature models, four event-local MiniLM/KMeans cluster indicators.
Text-only exports use zero-valued feature inputs. Eight-feature inference pools
all event sentences in source order to match training-time clustering.

Restart the backend after changing the model, then reanalyze events. Stored
predictions do not update automatically. `GET /events/{id}/bias` returns flagged
sentences with source and prediction information, ordered by confidence.

## Training notebooks

Attach `basil.zip` on Kaggle or upload it when prompted on Colab. The test
notebooks automatically extract the archive and detect the event directory.
Select a GPU; enable Internet for downloading dependencies and pretrained models.

| Notebook | Platform | Experiment |
|---|---|---|
| `roberta_test.ipynb` | Kaggle | Text-only vs eight-feature fusion (RoBERTa) |
| `bert_test_colab.ipynb`, `deberta_test_colab.ipynb`, `roberta_test_colab.ipynb` | Colab | Text-only vs eight-feature fusion, with Colab upload/download controls |
| `Roberta_colab_ft4.ipynb` | Colab | Text-only vs four-feature RoBERTa |
| `notebooks/roberta_8ft_trained.ipynb` | Colab | Fused-only RoBERTa, eight features (Pipeline 2) |
| `notebooks/bert_4ft_trained.ipynb`, `notebooks/deberta_4ft_trained.ipynb` | Colab | Fused-only BERT/DeBERTa, four features (Pipeline 1) |

Each test notebook compares both variants and provides separate ZIP download
cells containing complete checkpoints. Runs use seed 42, an 80/20 event split,
three epochs, learning rate 2e-5, and no feature standardization. The final epoch
is evaluated once, so exported weights match the reported results. DeBERTa test
notebooks additionally use FP32 guards and AdamW epsilon 1e-6; lower the batch
size and enable gradient checkpointing if GPU memory is insufficient.

The three fused-only notebooks accept an uploaded `basil.zip` and skip baseline
training and output. They keep the same split, learning rate, epochs, feature
extraction and complete checkpoint format, and provide one model ZIP download
containing the results CSV. `deberta_4ft_trained.ipynb` defaults to batch size 4 with
gradient checkpointing, FP32 and AdamW epsilon 1e-6 for the prior memory and
numerical issues. This batch size differs from the BERT/RoBERTa runs.

Saved executed runs are in `notebooks/`:

- `Roberta_colab_4ft_trained.ipynb`, `roberta_8ft_trained.ipynb`
- `bert_test_colab_8ft_trained.ipynb`, `bert_4ft_trained.ipynb`
- `deberta_colab_8ft_trained.ipynb`, `deberta_4ft_trained.ipynb`

These runs differ in feature count and DeBERTa batch size, so they are not fully
controlled backbone comparisons. The older fused, baseline, and rewriting
notebooks are retained for reproducible training workflows.

## Local LLM rewriting and report synthesis

The Colab suite and instructions are in [notebooks/llm_colab/README.md](notebooks/llm_colab/README.md).
It includes eight controlled baseline/LoRA experiments, a target preparation and
review notebook, a comparison/final-test notebook, and a separate report prototype.
For the quickest running report panel, start with notebook 10; it exports a
pretrained baseline without fine-tuning or reviewed targets. No training or notebook
execution takes place on the laptop. Upload `artifacts/colab/newslens_colab_data.zip`
when a Colab notebook prompts for data.

After Colab training, install each selected export with:

```powershell
.venv\Scripts\python.exe scripts/install_llm_artifact.py path\to\export.zip
```

The installer configures `REWRITE_MODEL_DIR` or `SYNTHESIS_MODEL_DIR`. Restart the
backend, then reanalyze events for sentence rewrites. Reports use the installed
local synthesis model. The runtime supports merged seq2seq artifacts and PEFT
adapters with a cached base model; merged Colab exports are self-contained.
Report serving no longer calls Gemini or uses its historical report cache.
Missing artifacts return an explicit unavailable state. Old teacher caches are
retained solely as unreviewed data candidates. New local report caches track
source content and artifact identity. Generation quality remains unverified until
trained exports and held-out results are available.

**Current local models (27 November 2026).** `models/rewriter` is notebook 02
(`rewriting_lora_r8_2epoch`, LoRA rank 8 merged into Flan-T5-base; WNC validation
sacreBLEU 93.6 vs 71.2 for the untuned base in notebook 01). Synthesis
fine-tuning (notebooks 06-08) is still ongoing. The notebook 10 pretrained
prototype was exported and its reload verified on Colab (reported in the project
report), but the folder now in `models/synthesizer` (assembled 3 November 2026)
holds a copy of the rewriter weights, not that export. Reports served locally
since then, including the two in `data/local_report_cache`, came from the
rewriter weights. Its `newslens_config.json` now says so, and the report panel
shows that note. Reinstall the notebook 10 export, or a trained synthesis
export, to replace it.

## Validation and interpretation

BASIL includes lexical and informational bias annotations. The sentence classifier
combines both into biased/non-biased labels using approximate annotation-text
matching. No detected bias does not establish neutrality, and a lower score after
rewriting does not establish factual correctness.

Framing divergence is a weak signal: earlier BASIL evaluation reported AUC around
0.56. Omission and clustering describe differences in the available sources,
not deliberate suppression or definitive bias. Cluster IDs have arbitrary
meanings across events. Feature fusion is not guaranteed to improve performance.

```powershell
# Verify the local BERT checkpoint and feature parity against its trained notebook
.venv\Scripts\python.exe scripts/verify_bert_integration.py
# Framing validation
.venv\Scripts\python.exe -m scripts.evaluate_framing
# Generation evaluations require their datasets/models/API configuration
.venv\Scripts\python.exe -m scripts.evaluate_rewriting
.venv\Scripts\python.exe -m scripts.evaluate_synthesis --model-dir models/synthesizer
# Frontend production check
cd frontend
node node_modules/vite/bin/vite.js build
```

The BERT integration check uses an API connection mock, not database writes, and
sets the local classifier path after successful checks. The app currently runs
locally; production deployment and broader omission/clustering validation remain
future work.
