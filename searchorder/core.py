"""Records shared by all tasks: requests, readings and scored outcomes."""

from __future__ import annotations

import gzip
import json
import zlib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .hashing import stable_seed

TASKS = ("symbolic", "zebra", "calendar", "colouring", "trip")

# A response is valid if it states one complete solution that satisfies every
# constraint. Every other status counts against validity.
STATUSES = ("valid", "invalid", "ambiguous", "unparsed", "truncated")


@dataclass(frozen=True)
class Request:
    """One sampling request.

    ``key`` holds what the scorer needs (the solution set, the predictions, the
    label mapping of a randomised presentation, the cue target). It is written
    next to the prompt but never sent to the model.
    """

    task: str
    model: str
    condition: str
    problem: str
    cluster: str
    draw: int
    messages: tuple[Mapping[str, str], ...]
    key: Mapping[str, Any]
    unit: str = ""                      # presentation or cue target, if a problem has several
    sampling: Mapping[str, Any] = field(default_factory=dict)  # overrides of the model's decoding
    prefill: str | None = None          # text at the start of the model's turn, which the model continues

    @property
    def request_id(self) -> str:
        unit = self.problem + (f":{self.unit}" if self.unit else "")
        return "/".join((self.task, self.model, self.condition, unit, str(self.draw)))

    @property
    def seed(self) -> int:
        return stable_seed(self.request_id)

    @property
    def answers_at_once(self) -> bool:
        """Whether the model only completes a final answer whose first words are given, without any reasoning."""
        return self.prefill is not None and self.sampling.get("reasoning") is False

    @property
    def prompt(self) -> str:
        """The last user message."""
        return str(self.messages[-1]["content"])

    def to_json(self) -> dict[str, Any]:
        row = asdict(self)
        return {"request_id": self.request_id, "seed": self.seed, **row}

    @classmethod
    def from_json(cls, row: Mapping[str, Any]) -> "Request":
        fields = {k: v for k, v in row.items() if k not in ("request_id", "seed")}
        fields["messages"] = tuple(fields["messages"])
        return cls(**fields)


@dataclass(frozen=True)
class Reading:
    """What a reader extracted from one response.

    ``solution`` is the index of the stated solution in the problem's canonical
    solution list. It is set exactly when ``status`` is ``"valid"``.
    """

    status: str
    solution: int | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown status: {self.status}")
        if (self.status == "valid") != (self.solution is not None):
            raise ValueError("a solution index is required for valid readings only")


def user(prompt: str) -> tuple[dict[str, str], ...]:
    """A conversation that consists of one user message."""
    return ({"role": "user", "content": prompt},)


class InputError(ValueError):
    """A file does not have the expected content."""


def read_jsonl(path: str | Path, *fields: str) -> Iterator[dict[str, Any]]:
    """The rows of a file with JSON lines. Each row must have the given fields."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    number = 0
    try:
        with opener(path, "rt", encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if missing := [name for name in fields if name not in row]:
                    raise InputError(f"{path}, line {number}: no field {' or '.join(missing)}")
                yield row
    except json.JSONDecodeError as error:
        raise InputError(f"{path}, line {number}: not a complete line of JSON") from error
    except (UnicodeDecodeError, gzip.BadGzipFile, EOFError, zlib.error) as error:
        kind = "a complete gzip file, as the name says" if path.suffix == ".gz" else "a text file"
        raise InputError(f"{path} is not {kind}") from error


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write rows as JSON lines, gzip-compressed if the name ends in ``.gz``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    if path.suffix == ".gz":
        raw = path.open("wb")
        # A fixed header (no name, no time) keeps the file identical across runs.
        binary = gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0)
    else:
        raw = None
        binary = path.open("wb")
    try:
        for row in rows:
            binary.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
            count += 1
    finally:
        binary.close()
        if raw is not None:
            raw.close()
    return count
