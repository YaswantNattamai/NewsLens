"""Offline integration check against the exported notebook and a real BASIL event."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch
from dotenv import set_key

torch.set_num_threads(4)
from analysis.bias_classifier import load_classifier, predict_bias
from analysis.fused_classifier import notebook_features
from ingestion.basil_loader import load_event, list_event_ids
from preprocessing.clean import to_sentences, get_nlp
from analysis.sentiment import get_pipe
from analysis.framing import get_model
from sklearn.cluster import KMeans

directory = ROOT / 'bert_8ft'
tokenizer, model = load_classifier(str(directory))
metadata = model.feature_metadata
assert metadata['variant'] == 'fused' and metadata['feature_dim'] == 8
articles = sorted(load_event(list_event_ids()[0]), key=lambda article: article.source)
sentences = [sentence for article in articles for sentence in to_sentences(article.raw_text)]
features = notebook_features(sentences, metadata, sentences)
assert features.shape == (len(sentences), 8)
assert np.all(features[:, 4:].sum(axis=1) == 1)

# Execute only the original notebook's feature function, using the same cached models.
notebook = json.loads((ROOT / 'notebooks' / 'bert_test_colab_8ft_trained.ipynb').read_text(encoding='utf-8'))
import ast
from types import SimpleNamespace
source = next(''.join(c['source']) for c in notebook['cells'] if 'def extract_features_for_dataset' in ''.join(c['source']))
tree = ast.parse(source)
function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'extract_features_for_dataset')
namespace = {'np': np, 'KMeans': KMeans, 'SEED': 42, 'nlp': get_nlp(), 'embedder': get_model(),
             'sentiment_pipe': get_pipe(), 'POLARITY': {'positive': 1., 'neutral': 0., 'negative': -1.}}
exec(compile(ast.Module(body=[function], type_ignores=[]), '<trained notebook>', 'exec'), namespace)
expected = namespace['extract_features_for_dataset']([SimpleNamespace(event_id='test', sentence=s) for s in sentences])
np.testing.assert_allclose(features, expected, rtol=1e-6, atol=1e-6)
predictions = predict_bias(sentences, str(directory), event_sentences=sentences)
assert len(predictions) == len(sentences)
assert all(0 <= prediction['probability'] <= 1 for prediction in predictions)
assert predict_bias([], str(directory)) == []
try:
    notebook_features(sentences, metadata)
except ValueError:
    pass
else:
    raise AssertionError('Missing event context should be rejected')
text_metadata = dict(metadata, variant='text_only')
assert not notebook_features(sentences[:2], text_metadata).any()

# Verify API filtering contract through its actual function with a read-only fake connection.
from contextlib import contextmanager
from unittest.mock import patch
from api.main import get_bias_predictions
flagged = [dict(source='test', **p) for p in predictions if p['biased']]
class Connection:
    def execute(self, sql, params):
        assert 'p.biased = TRUE' in sql and params == (123,)
        return self
    def fetchall(self):
        return flagged
@contextmanager
def connection():
    yield Connection()
with patch('api.main.get_conn', connection):
    assert get_bias_predictions(123) == flagged

# Exercise the read endpoints against the real local database, without generating reports.
from fastapi.testclient import TestClient
from api.main import app
with TestClient(app) as client:
    assert client.get('/basil-events').status_code == 200
    events_response = client.get('/events')
    assert events_response.status_code == 200
    existing = events_response.json()
    if existing:
        event_id = existing[0]['id']
        for endpoint in ['articles', 'entities', 'sentiment', 'framing', 'omission', 'bias', 'rewrites', 'clusters']:
            response = client.get(f'/events/{event_id}/{endpoint}')
            assert response.status_code == 200, (endpoint, response.text)

# Verify successful synthesis caching without sending article text to Gemini.
import tempfile
import rewriting.synthesize as synthesis
with tempfile.TemporaryDirectory() as temporary:
    cache = Path(temporary)
    original_read, original_write = synthesis.get_cached_report, synthesis._write_cached_report
    with patch.dict(os.environ, {'GEMINI_API_KEY': 'test-placeholder'}), \
         patch('rewriting.synthesize.load_synthesis_model', return_value=(None, None)), \
         patch('rewriting.synthesize.get_cached_report', side_effect=lambda eid: original_read(eid, cache)), \
         patch('rewriting.synthesize._write_cached_report', side_effect=lambda eid, data: original_write(eid, data, cache)), \
         patch('ingestion.gemini_neutralize.synthesize_event_report', return_value='Example neutral report.') as generate:
        first = synthesis.synthesize_neutral_report([{'source': 'test', 'clean_text': 'Example input.'}], event_id='test')
        second = synthesis.synthesize_neutral_report([{'source': 'test', 'clean_text': 'Example input.'}], event_id='test')
        assert first['method'] == 'gemini_zeroshot' and second['method'] == 'cached'
        assert generate.call_count == 1

import compileall
for folder in ['analysis', 'api', 'ingestion', 'preprocessing', 'rewriting', 'storage', 'scripts']:
    assert compileall.compile_dir(str(ROOT / folder), quiet=1)

# Configure only after the real checkpoint and inference have passed.
set_key(str(ROOT / '.env'), 'BIAS_MODEL_DIR', './bert_8ft')
print(json.dumps({'checkpoint': 'bert_8ft', 'variant': metadata['variant'],
                  'sentences_checked': len(sentences), 'flagged_sentences': len(flagged),
                  'notebook_feature_parity': True, 'api_filter_verified': True,
                  'read_endpoints_verified': True, 'report_cache_verified': True,
                  'environment_configured': True}, indent=2))
