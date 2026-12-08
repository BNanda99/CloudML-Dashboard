import json
import logging
from pathlib import Path
from typing import Any

LOG_FILE = Path("artifacts/pipeline.log")
ACTIVITY_LOG_FILE = Path("artifacts/activity_logs.jsonl")


def get_pipeline_logger(name: str = "cloudml.dataops") -> logging.Logger:
    """Return a logger that writes structured DataOps messages to file and stdout."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.propagate = False
    return logger


def append_activity_log(entry: dict[str, Any], max_entries: int = 500) -> None:
    """Append a structured pipeline run record to the JSONL activity log."""
    ACTIVITY_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with ACTIVITY_LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")

    lines = ACTIVITY_LOG_FILE.read_text(encoding="utf-8").splitlines()
    if len(lines) > max_entries:
        ACTIVITY_LOG_FILE.write_text("\n".join(lines[-max_entries:]) + "\n", encoding="utf-8")


def load_activity_logs(limit: int = 100) -> list[dict[str, Any]]:
    """Load recent pipeline activity log entries ordered newest-first."""
    if not ACTIVITY_LOG_FILE.exists():
        return []
    entries = []
    for line in ACTIVITY_LOG_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entries.append(json.loads(line))
    entries.reverse()
    return entries[:limit]
