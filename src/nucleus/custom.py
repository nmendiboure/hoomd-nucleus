from __future__ import annotations

import hoomd
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Progress bar (single tqdm wrapper used by every long-running stage)
# ---------------------------------------------------------------------------
#
# Two flavours, one bar style. The ``bar_format`` is fixed here so FIRE,
# production and any other long stage all render identically.
# ---------------------------------------------------------------------------

_BAR_FORMAT = "{desc:<24}{percentage:3.0f}%|{bar:50}{r_bar}"


class ProgressBar:
    """Block-counting progress bar. ``advance(k)`` after each block.

    Use this when *you* drive the loop (FIRE, custom retry loops, etc.).
    The bar is closed by exiting the ``with`` block.
    """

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

    def __enter__(self) -> "ProgressBar":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _StepProgressAction(hoomd.custom.Action):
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


def step_progress_updater(
    sim: hoomd.Simulation,
    total: int,
    desc: str = "Simulation",
    *,
    colour: str | None = "yellow",
    period: int | None = None,
) -> None:
    """Attach a step-counting progress bar to ``sim``.

    Use this for HOOMD-driven runs (production, equilibration).
    The bar updates every ``period`` steps; default = 5000 steps capped to
    the total step count.
    """
    total = int(total)
    if total <= 0:
        return
    if period is None:
        period = min(5000, max(1, total))
    period = int(period)
    sim.operations.updaters.append(hoomd.update.CustomUpdater(
        action=_StepProgressAction(total=total, desc=desc, period=period, colour=colour),
        trigger=period,
    ))

