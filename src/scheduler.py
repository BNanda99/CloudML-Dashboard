from datetime import datetime, timedelta, timezone
import os
import threading
from src.logging_store import get_pipeline_logger
from src.pipeline import run_pipeline

logger = get_pipeline_logger("cloudml.scheduler")


class DataOpsScheduler:
    """In-process DataOps scheduler that executes the preprocessing & EDA pipeline every 2 minutes."""

    def __init__(self, interval_seconds: int | None = None):
        self.interval_seconds = interval_seconds or int(os.getenv("DATAOPS_INTERVAL_SECONDS", "120"))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.running = False
        self.last_run_at: str | None = None
        self.next_run_at: str | None = None
        self.last_status: str = "idle"
        self.total_scheduled_runs: int = 0

    def _run_once(self) -> None:
        with self._lock:
            self.last_run_at = datetime.now(timezone.utc).isoformat()
            try:
                run_pipeline(trigger="scheduled_2min")
                self.last_status = "success"
                self.total_scheduled_runs += 1
            except Exception as exc:
                self.last_status = f"failed: {exc}"
                logger.exception("Scheduled 2-minute pipeline run failed: %s", exc)

    def _loop(self) -> None:
        if os.getenv("DATAOPS_RUN_ON_START", "false").lower() == "true":
            self._run_once()

        while not self._stop_event.is_set():
            next_dt = datetime.now(timezone.utc) + timedelta(seconds=self.interval_seconds)
            self.next_run_at = next_dt.isoformat()
            if self._stop_event.wait(timeout=self.interval_seconds):
                break
            self._run_once()

        self.running = False
        self.next_run_at = None

    def start(self) -> None:
        if self.running:
            return
        self._stop_event.clear()
        self.running = True
        self._thread = threading.Thread(target=self._loop, name="dataops-2min-scheduler", daemon=True)
        self._thread.start()
        logger.info("Started DataOps 2-minute scheduler (interval=%ss)", self.interval_seconds)

    def stop(self) -> None:
        if not self.running:
            return
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        self.running = False
        self.next_run_at = None
        logger.info("Stopped DataOps 2-minute scheduler")

    def status(self) -> dict:
        return {
            "enabled": os.getenv("ENABLE_DATAOPS_SCHEDULER", "true").lower() == "true",
            "running": self.running,
            "interval_seconds": self.interval_seconds,
            "schedule_expression": f"every {self.interval_seconds // 60} minutes"
            if self.interval_seconds % 60 == 0
            else f"every {self.interval_seconds} seconds",
            "cron_equivalent": "*/2 * * * *" if self.interval_seconds == 120 else None,
            "last_run_at": self.last_run_at,
            "next_run_at": self.next_run_at,
            "last_status": self.last_status,
            "total_scheduled_runs": self.total_scheduled_runs,
        }


scheduler = DataOpsScheduler()
