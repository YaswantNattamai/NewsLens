"""analyze_event orchestration with every model and the database faked."""
import importlib
import json
import sys
import types
from contextlib import contextmanager
from unittest.mock import patch

import pytest

ARTICLES = [
    {"id": 1, "source": "fox", "clean_text": "Trump spoke. Trump was bad."},
    {"id": 2, "source": "hpo", "clean_text": "Donald Trump spoke today."},
]


class FakeCursor:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.log.append(("execute", " ".join(sql.split())[:40], params))

    def executemany(self, sql, rows):
        self.log.append(("executemany", " ".join(sql.split())[:40], list(rows)))


class FakeConn:
    def __init__(self, log):
        self.log = log

    def execute(self, sql, params=None):
        assert sql.lstrip().startswith("SELECT"), "pipeline must not write outside the final transaction"
        return types.SimpleNamespace(fetchall=lambda: ARTICLES)

    def cursor(self):
        return FakeCursor(self.log)


@pytest.fixture
def pipeline():
    log, opened = [], []

    @contextmanager
    def get_conn():
        opened.append(1)
        yield FakeConn(log)

    stubs = {
        "storage.db": types.SimpleNamespace(get_conn=get_conn, dumps=json.dumps),
        "analysis.framing": types.SimpleNamespace(
            align_and_score=lambda a, b: {"score": 0.3, "aligned_pairs": []}),
        "analysis.omission": types.SimpleNamespace(
            build_reference_weights=lambda e: {"Donald Trump": 1.0},
            omission_score=lambda s, w: 0.0,
            missing_entities=lambda s, w: [],
            topic_overlap_score=lambda t, o: 0.5),
        "analysis.sentiment": types.SimpleNamespace(
            entity_sentiment_batch=lambda sents, ents: {e: -0.5 for e in ents}),
        "preprocessing.clean": types.SimpleNamespace(
            to_sentences=lambda text: [s.strip() + "." for s in text.split(".") if s.strip()],
            get_nlp=None),
    }
    with patch.dict(sys.modules, stubs):
        sys.modules.pop("analysis.pipeline", None)
        sys.modules.pop("analysis.ner", None)
        module = importlib.import_module("analysis.pipeline")
        module.BIAS_MODEL_DIR = None
        module.extract_entities = lambda text: (
            [("Donald Trump", "PERSON")] if "Donald" in text else [("Trump", "PERSON")] * 2)
        yield module, log, opened
    sys.modules.pop("analysis.pipeline", None)
    sys.modules.pop("analysis.ner", None)


def test_results_are_written_in_one_final_transaction(pipeline):
    module, log, opened = pipeline
    module.analyze_event(7)
    assert len(opened) == 2  # one read, one write
    inserts = {sql.split("(")[0]: rows for kind, sql, rows in log if kind == "executemany"}
    entity_rows = inserts["INSERT INTO entity_mentions "]
    # fox wrote 'Trump' but the canonical name is 'Donald Trump': still scored.
    assert (1, "Donald Trump", "PERSON", 2, -0.5) in entity_rows
    assert len(inserts["INSERT INTO bias_scores "]) == 1
    deletes = [sql for kind, sql, _ in log if kind == "execute"]
    assert all(sql.startswith("DELETE") for sql in deletes)


def test_failure_mid_analysis_writes_nothing(pipeline):
    module, log, opened = pipeline

    def boom(*args):
        raise RuntimeError("model crashed")

    module.align_and_score = boom
    with pytest.raises(RuntimeError):
        module.analyze_event(7)
    assert log == [] and len(opened) == 1
