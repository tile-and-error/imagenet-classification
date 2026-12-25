from collections.abc import Iterator
from types import TracebackType
from typing import Self

from lwfm.orchestration.recipe import Recipe
from lwfm.orchestration.runcontext import RunContext
from lwfm.orchestration.stages import StageResult


class Trial:
    """One config and seed, run through the recipe in its own output folder. The
    folder's `experiment.json` holds its config and completed stages, so that
    `ExperimentBuilder.resume` can carry it on."""

    def __init__(self, context: RunContext, recipe: Recipe) -> None:
        self.context = context
        self.recipe = recipe

    def run(self) -> list[StageResult]:
        """The results of the stages it ran, not those restored from a resumed run.
        Records how it ended (see `OutputRouter`), then closes the sinks."""
        with self.context.output_router:
            self.context.save_record()  # before any stage, so an early crash resumes
            return self.recipe.execute(self.context)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.context.output_router.close()  # for a trial that was never run


class Experiment:
    """Single pass, building each trial only when iteration reaches it."""

    def __init__(self, trials: Iterator[Trial]) -> None:
        self._trials = trials

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> Trial:
        return next(self._trials)

    def run(self) -> None:
        for trial in self:
            with trial:
                trial.run()
