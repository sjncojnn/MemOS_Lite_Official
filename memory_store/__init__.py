"""MemCube-lite: a deliberately small subset of MemOS's MemCube concept.

Only what Phase 1 needs:
  - descriptive identifiers (source, category, version)
  - a 3-state lifecycle (active / cold_archived / expired) + TTL
  - behavioral usage indicators (usage_count, last_used_at) driving a
    simple hot/normal/cold tier used for performance optimization
  - minimal provenance (origin + timestamps)

Explicitly NOT modeled here (see README "Ngoai pham vi"):
  - activation memory / parameter memory payload types
  - fine-grained ACLs, watermarking, Time Machine rollback
  - cross-platform migration, MemStore publish/subscribe
"""
