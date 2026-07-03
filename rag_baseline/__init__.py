"""Baseline RAG building blocks: load, chunk, embed, store, generate.

This package is intentionally left as a plain, "dumb" RAG pipeline —
no lifecycle, no dedup, no usage tracking. It is reused as-is by the
memory_store / memory_api / scheduler / ingestion / orchestrator layers
that sit on top of it, and it is also used directly ("baseline mode")
in the Streamlit demo so the two approaches can be compared fairly on
the exact same underlying Chroma collection.
"""
