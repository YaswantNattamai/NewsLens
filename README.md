# NewsLens

NewsLens compares how news outlets cover the same event: named entities, tone,
phrasing, missing topics, and narrative clusters. It also flags sentences with a
trained bias classifier and supports optional sentence rewriting and multi-source
report synthesis.

## Run locally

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
| `roberta_test.ipynb`, `bert_test.ipynb`, `deberta_test.ipynb` | Kaggle | Text-only vs eight-feature fusion |
| Corresponding `*_test_colab.ipynb` files | Colab | Same experiment with Colab upload/download controls |
| `Roberta_colab_ft4.ipynb` | Colab | Text-only vs four-feature RoBERTa |

Each test notebook compares both variants and provides separate ZIP download
cells containing complete checkpoints. Runs use seed 42, an 80/20 event split,
three epochs, learning rate 2e-5, and no feature standardization. The final epoch
is evaluated once, so exported weights match the reported results. DeBERTa test
notebooks additionally use FP32 guards and AdamW epsilon 1e-6; lower the batch
size and enable gradient checkpointing if GPU memory is insufficient.

Saved executed runs are in `notebooks/`:

- `Roberta_colab_4ft_trained.ipynb`
- `bert_test_colab_8ft_trained.ipynb`
- `deberta_colab_8ft_trained.ipynb`

These runs differ in feature count and DeBERTa batch size, so they are not fully
controlled backbone comparisons. The older fused, baseline, and rewriting
notebooks are retained for reproducible training workflows.

## Optional rewriting and report synthesis

Set `REWRITE_MODEL_DIR` only when a trained Flan-T5 LoRA adapter is available.
With both classifier and rewriter configured, flagged sentences are rewritten
and classified again. Without the adapter, analysis still works and rewrites
remain empty.

`GET /events/{id}/neutral-report` first checks saved BASIL reports, then a local
seq2seq model under `models/synthesizer`, then Gemini when `GEMINI_API_KEY` is set.
Successful Gemini BASIL reports are saved as `data/basil_neutral_reports/<id>.json`.
Live reports are currently not cached. Failed generations are not cached.
Reanalyzing BASIL does not invalidate its saved report; remove its local cache
file if the article inputs changed and a new report is needed.

Generation requires a configured local model or API access. Missing configuration
and quota failures are reported in the report panel; classification is separate.
Generated text should be checked for factual preservation and attribution.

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
.venv\Scripts\python.exe -m scripts.evaluate_synthesis
# Frontend production check
cd frontend
node node_modules/vite/bin/vite.js build
```

The BERT integration check uses an API connection mock, not database writes, and
sets the local classifier path after successful checks. The app currently runs
locally; production deployment and broader omission/clustering validation remain
future work.
