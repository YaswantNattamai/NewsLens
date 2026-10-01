"""
NewsLens Neutral Rewriting and Multi-Document Synthesis Module.
"""
from rewriting.rewrite import rewrite_sentence, rewrite_batch
from rewriting.synthesize import synthesize_neutral_report

__all__ = ["rewrite_sentence", "rewrite_batch", "synthesize_neutral_report"]
