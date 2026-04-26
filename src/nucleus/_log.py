"""Single-line console output for pipeline stages.

All stages print at most one line per event using a fixed prefix:

    [build]   3589 particles | 16 chr | nucleus 30%
    [fire]    core converged in 8 blocks  E/N=-0.42
    [loops]   268 placed (target 280, deficit 4%)
    [run]     rep 03/25  seed=44  done in 12.4s
    [hic]     wrote hic.npz + hic.png
"""

from __future__ import annotations

_WIDTH = 7


def info(stage: str, msg: str) -> None:
    print(f"[{stage:<{_WIDTH}}] {msg}", flush=True)


def warn(stage: str, msg: str) -> None:
    print(f"[{stage:<{_WIDTH}}] ! {msg}", flush=True)
