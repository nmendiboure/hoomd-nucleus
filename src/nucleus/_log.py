"""Single-line console output and MPI helpers.

All stages print at most one line per event. When run under MPI with more
than one rank, the prefix carries the rank so interleaved output stays
readable:

    Sequential (SIZE == 1):
        [build  ] 3589 particles | 16 chr | nucleus 30%
        [fire   ] rep   3/25 core converged in 8 blocks  E/N=-0.42

    MPI (SIZE > 1):
        [r02 build  ] 3589 particles | 16 chr | nucleus 30%
        [r02 fire   ] rep   3/25 core converged in 8 blocks  E/N=-0.42

Same stack as genomatch: import once, expose COMM/RANK/SIZE module-level,
and let the rest of the code stay agnostic.
"""

from __future__ import annotations

# --- MPI bootstrap ---------------------------------------------------------
#
# We do not require mpi4py to be installed: a sequential ``python -m nucleus
# run ...`` invocation must keep working even on a machine without an MPI
# stack. When mpi4py is missing we fall back to a 1-rank stub.

try:
    from mpi4py import MPI  # noqa: F401  (re-exported for callers)
    COMM = MPI.COMM_WORLD
    RANK = COMM.Get_rank()
    SIZE = COMM.Get_size()
except Exception:  # pragma: no cover - optional dep
    MPI = None
    COMM = None
    RANK = 0
    SIZE = 1


def is_mpi() -> bool:
    """True when running under MPI with more than one rank."""
    return SIZE > 1


def is_master() -> bool:
    """True on the rank that drives orchestration / shared writes.

    Sequential runs are always master.
    """
    return RANK == 0


# --- Console output --------------------------------------------------------

_STAGE_WIDTH = 7


def _prefix(stage: str) -> str:
    stage_str = f"{stage:<{_STAGE_WIDTH}}"
    if SIZE > 1:
        return f"[r{RANK:02d} {stage_str}]"
    return f"[{stage_str}]"


def info(stage: str, msg: str) -> None:
    print(f"{_prefix(stage)} {msg}", flush=True)


def warn(stage: str, msg: str) -> None:
    print(f"{_prefix(stage)} ! {msg}", flush=True)
