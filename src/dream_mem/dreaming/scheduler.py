"""Background daemon scheduler for non-blocking offline dreaming."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

from dream_mem.models import DreamReport

logger = logging.getLogger(__name__)


class AutoDreamer:
    """Serialized background worker that triggers dreaming after N logged episodes."""

    def __init__(
        self,
        run_fn: Callable[[], DreamReport],
        *,
        every_n_episodes: int,
        min_interval_seconds: float = 0.0,
    ) -> None:
        self._run_fn = run_fn
        self._every_n = max(0, every_n_episodes)
        self._min_interval = max(0.0, min_interval_seconds)

        self._cond = threading.Condition()
        self._pending_episodes = 0
        self._trigger_requested = False
        self._running = False
        self._stop_requested = False
        self._last_run_mono = 0.0

        self.last_report: DreamReport | None = None
        self.last_error: Exception | None = None
        self.run_count = 0

        self._thread = threading.Thread(
            target=self._loop,
            name="dream-mem-autodreamer",
            daemon=True,
        )
        self._thread.start()

    def notify_episode(self) -> bool:
        """Record one newly logged episode; return True if a dream run was scheduled."""
        if self._every_n <= 0:
            return False
        now = time.monotonic()
        with self._cond:
            if self._stop_requested:
                return False
            self._pending_episodes += 1
            cooldown_ok = (
                self._min_interval <= 0.0
                or self._last_run_mono == 0.0
                or (now - self._last_run_mono) >= self._min_interval
            )
            if self._pending_episodes >= self._every_n and cooldown_ok:
                self._pending_episodes = 0
                self._trigger_requested = True
                self._cond.notify_all()
                return True
            return False

    def trigger_now(self) -> None:
        """Schedule an immediate background dream run."""
        with self._cond:
            if self._stop_requested:
                return
            self._pending_episodes = 0
            self._trigger_requested = True
            self._cond.notify_all()

    def wait_for_idle(self, timeout: float | None = None) -> DreamReport | None:
        """Block until any queued or in-flight dream run finishes and return last_report."""
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        with self._cond:
            while self._trigger_requested or self._running:
                remaining = (deadline - time.monotonic()) if deadline is not None else None
                if remaining is not None and remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)
            return self.last_report

    def stop(self, timeout: float = 5.0) -> None:
        """Request shutdown and join the worker thread before storage teardown."""
        with self._cond:
            self._stop_requested = True
            self._trigger_requested = False
            self._cond.notify_all()
        self._thread.join(timeout=timeout)

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._trigger_requested and not self._stop_requested:
                    self._cond.wait()
                if self._stop_requested:
                    return
                self._trigger_requested = False
                self._running = True

            report: DreamReport | None = None
            err: Exception | None = None
            try:
                report = self._run_fn()
            except Exception as exc:  # pragma: no cover - defensive worker guard
                err = exc
                logger.warning("AutoDreamer background run failed: %s", exc)
            finally:
                with self._cond:
                    self._running = False
                    self._last_run_mono = time.monotonic()
                    if report is not None:
                        self.last_report = report
                    self.last_error = err
                    self.run_count += 1
                    self._cond.notify_all()
