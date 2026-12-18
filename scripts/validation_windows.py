"""Общий календарь разработки и проверка неизменности протокола."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

PROTOCOL = Path(__file__).resolve().parents[1] / "config" / "temporal_validation.json"


def load_protocol(audit: Path | None = None) -> dict:
    """Для сравнения требуем совпадения настроек с исходным снимком."""
    data = PROTOCOL.read_bytes()
    if audit is not None:
        snapshot = (audit / "protocol.json").read_bytes()
        expected = (audit / "protocol.sha256").read_text().strip()
        if data != snapshot or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("После фиксации изменился протокол сравнения")
    return json.loads(data)


def lock_protocol(audit: Path) -> None:
    """Зафиксировать правила один раз, не затирая результаты эксперимента."""
    audit.mkdir(parents=True, exist_ok=True)
    snapshot = audit / "protocol.json"
    checksum = audit / "protocol.sha256"
    if not snapshot.exists() and not checksum.exists():
        data = PROTOCOL.read_bytes()
        with snapshot.open("xb") as stream:
            stream.write(data)
        with checksum.open("x") as stream:
            stream.write(hashlib.sha256(data).hexdigest() + "\n")
    load_protocol(audit)


WINDOWS = {
    name: (datetime.fromisoformat(left), datetime.fromisoformat(right))
    for name, (left, right) in load_protocol()["windows"].items()
}


def window(start: datetime, known_at: datetime) -> str:
    """Оставить событие в окне старта, только если ответ успел поступить."""
    if known_at < start:
        raise ValueError("Ответ получен до начала события")
    for name, (left, right) in WINDOWS.items():
        if left <= start <= known_at < right:
            return name
    return "excluded"
