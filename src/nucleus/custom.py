from __future__ import annotations

import hoomd
from tqdm import tqdm

from nucleus._log import SIZE, info


# ---------------------------------------------------------------------------
# Progress reporting
# ---------------------------------------------------------------------------
#
# Two flavours, one rendering rule:
#
#   - Sequential (SIZE == 1): single tqdm bar per stage, fixed bar_format.
#   - MPI (SIZE > 1):         no tqdm. Each rank logs one line per block /
#                             checkpoint via the rank-aware [_log.info]
#                             prefix, so interleaved output stays readable.
#
# The label passed in ``desc``/``label`` already encodes seed + replicate,
# so the line printed under MPI is the requested ``RANK SEED REP STEP``.
# ---------------------------------------------------------------------------

_BAR_FORMAT = "{desc:<24}{percentage:3.0f}%|{bar:50}{r_bar}"


class _MPIProgressBar:
    """Drop-in stand-in for tqdm under MPI.

    Emits a single info line every ``log_every`` advances (and at completion).
    No carriage returns, no ANSI bar — safe to mix with other ranks' output.
    """

    def __init__(self, total: int, desc: str, log_every: int | None = None):
        self._total = int(total)
        self._desc = str(desc)
        self._n = 0
        # Coarser cadence than tqdm (~4 lines per phase) to keep the master
        # log readable when many ranks run in parallel.
        self._log_every = int(log_every) if log_every else max(1, self._total // 4 or 1)
        self._last_logged = -1

    def advance(self, n: int = 1) -> None:
        if n <= 0:
            return
        self._n += int(n)
        if self._n >= self._total:
            self._emit(force=True)
            return
        if self._n - self._last_logged >= self._log_every:
            self._emit()

    def _emit(self, force: bool = False) -> None:
        pct = 100.0 * self._n / max(1, self._total)
        info("step", f"{self._desc} {self._n:>6}/{self._total} ({pct:5.1f}%)"
                     + (" done" if force else ""))
        self._last_logged = self._n

    def close(self) -> None:
        if self._last_logged != self._n:
            self._emit(force=True)

    def __enter__(self) -> "_MPIProgressBar":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _TqdmProgressBar:
    """Block-counting tqdm bar (sequential mode)."""

    def __init__(self, total: int, desc: str, colour: str | None = None):
        self._tqdm = tqdm(
            total=int(total),
            desc=desc,
            colour=colour,
            leave=True,
            bar_format=_BAR_FORMAT,
        )

    def advance(self, n: int = 1) -> None:
        if n > 0:
            self._tqdm.update(int(n))

    def close(self) -> None:
        self._tqdm.close()

    def __enter__(self) -> "_TqdmProgressBar":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def ProgressBar(total: int, desc: str, colour: str | None = None):
    """Return the appropriate progress reporter for the active MPI mode.

    Use as a context manager: ``with ProgressBar(...) as bar: bar.advance()``.
    Sequential -> tqdm. MPI -> rank-aware step lines.
    """
    if SIZE > 1:
        return _MPIProgressBar(total=total, desc=desc)
    return _TqdmProgressBar(total=total, desc=desc, colour=colour)


# ---------------------------------------------------------------------------
# HOOMD-driven step counter
# ---------------------------------------------------------------------------

class _StepProgressTqdmAction(hoomd.custom.Action):
    """tqdm bar advanced by HOOMD via a CustomUpdater trigger."""

    def __init__(self, total: int, desc: str, period: int, colour: str | None):
        self._total = int(total)
        self._period = int(period)
        self._tqdm = tqdm(
            total=self._total,
            desc=desc,
            colour=colour,
            leave=True,
            bar_format=_BAR_FORMAT,
        )

    def act(self, timestep: int) -> None:
        remaining = self._total - self._tqdm.n
        if remaining > 0:
            self._tqdm.update(min(self._period, remaining))


class _StepProgressMPIAction(hoomd.custom.Action):
    """One info line per progress checkpoint under MPI.

    Format: ``[r<rank> step   ] <desc> <n>/<total> (xx.x%)``.
    """

    def __init__(self, total: int, desc: str, period: int, log_every_steps: int):
        self._total = int(total)
        self._period = int(period)
        self._log_every_steps = int(log_every_steps)
        self._desc = str(desc)
        self._n = 0
        self._last_logged = -log_every_steps  # force first log

    def act(self, timestep: int) -> None:
        if self._n >= self._total:
            return
        self._n = min(self._n + self._period, self._total)
        if (self._n - self._last_logged) >= self._log_every_steps or self._n >= self._total:
            pct = 100.0 * self._n / max(1, self._total)
            info("step", f"{self._desc} {self._n:>8}/{self._total} ({pct:5.1f}%)")
            self._last_logged = self._n


def step_progress_updater(
    sim: hoomd.Simulation,
    total: int,
    desc: str = "Simulation",
    *,
    colour: str | None = "yellow",
    period: int | None = None,
) -> None:
    """Attach a step-counting reporter to ``sim``.

    Sequential: tqdm bar updated every ``period`` steps.
    MPI:        one ``info("step", ...)`` line per ~10 checkpoints (or
                ``period`` if it is already coarse), so the master log stays
                readable when several ranks run in parallel.
    """
    total = int(total)
    if total <= 0:
        return
    if period is None:
        period = min(5000, max(1, total))
    period = int(period)

    if SIZE > 1:
        # Coarser cadence than tqdm: roughly 4 lines over the run, but never
        # finer than the trigger period itself. Keeps the master log readable
        # when several ranks run in parallel.
        log_every_steps = max(period, max(1, total // 4))
        action = _StepProgressMPIAction(
            total=total, desc=desc, period=period, log_every_steps=log_every_steps,
        )
    else:
        action = _StepProgressTqdmAction(total=total, desc=desc, period=period, colour=colour)

    sim.operations.updaters.append(hoomd.update.CustomUpdater(action=action, trigger=period))
