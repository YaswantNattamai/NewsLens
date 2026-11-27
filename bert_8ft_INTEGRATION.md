# BERT eight-feature backend integration

The local `.env` selects `BIAS_MODEL_DIR='./bert_8ft'`. This folder contains the
**fused** BERT checkpoint, not the text-only baseline. Its complete custom head
and encoder are loaded strictly from `fused_model.pt`, without executing the
exported Python file or downloading the BERT encoder again.

Inference reproduces the notebook's three raw spaCy entity counts, signed
sentiment confidence, and four event-local MiniLM/KMeans cluster indicators.
All source sentences are pooled in source order before classification. When
rewrites are evaluated, the rewritten sentences replace their originals in the
event context. Standard Hugging Face classifiers remain supported.

Restart the API, then use **Load + analyze** to reprocess a BASIL event. For live
events, force a refresh to bypass cached analysis. Previously stored predictions
are not automatically changed by selecting a new checkpoint.

`GET /events/{event_id}/bias` returns only flagged sentences, ordered by confidence,
with source, sentence, biased, and probability fields. The dashboard now displays
all returned sentences. Probability retains the existing API meaning: confidence
in the predicted class, rather than independently calibrated bias probability.

Validation: `python scripts/verify_bert_integration.py` checks the real checkpoint,
compares exact feature values with the trained notebook on a local BASIL event,
checks empty input and missing event context, and verifies the API's SQL filtering
using a fake connection. It sets the local model path after those checks pass.
It does not start the API or update database predictions.
