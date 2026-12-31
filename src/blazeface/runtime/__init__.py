"""Pre-allocated native execution workspace and stateful inference session."""

from __future__ import annotations

from blazeface.runtime.session import BackendRunner, Executable, Session
from blazeface.runtime.workspace import ExecutionWorkspace

__all__: tuple[str, ...] = (
    "BackendRunner",
    "Executable",
    "ExecutionWorkspace",
    "Session",
)
