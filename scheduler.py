"""MemScheduler-lite / MemLifecycle-lite runner.

The actual mechanics (what counts as hot/cold, what counts as expired)
live in memory_api.py, right next to the store they mutate — this module
is just the thing you call on a timer (or a Streamlit button) to trigger
a sweep, plus a tiny optional background-loop helper for running it
unattended while the app is up.
"""
from __future__ import annotations

import threading
import time
from typing import Dict

import memory_api


def run_once() -> Dict:
    """Run one full lifecycle sweep: TTL expiry, then hot/cold tiering.

    Order matters: expiring first means an already-expired memcube is
    never mistakenly promoted to hot or demoted to cold_archived in the
    same pass.
    """
    expired_ids = memory_api.expire_check()
    tiering_report = memory_api.run_hot_cold_tiering()
    return {
        "expired": expired_ids,
        "expired_count": len(expired_ids),
        **tiering_report,
    }


class BackgroundScheduler:
    """Optional: run `run_once` every `interval_seconds` in a daemon thread.

    Not started by default — the Streamlit demo triggers sweeps manually
    via a button so results are visible and reproducible, but this is
    here for anyone running the pipeline as a long-lived local service.
    """

    def __init__(self, interval_seconds: int = 300):
        self.interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_report: Dict | None = None

    def _loop(self):
        while not self._stop_event.is_set():
            try:
                self.last_report = run_once()
            except Exception as exc:  # pragma: no cover - background safety net
                self.last_report = {"error": str(exc)}
            self._stop_event.wait(self.interval_seconds)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1)


if __name__ == "__main__":
    report = run_once()
    print(f"Lifecycle sweep: {report}")
