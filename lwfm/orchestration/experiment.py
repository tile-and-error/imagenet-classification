from collections.abc import Iterator
from types import TracebackType
from typing import Self

from lwfm.orchestration.recipe import Recipe
from lwfm.orchestration.runcontext import RunContext
from lwfm.results.events import RunEvent, RunStatus


class Trial:
    def __init__(self, context: RunContext, recipe: Recipe) -> None:
        self.context = context
        self.recipe = recipe

    def run(self) -> None:
        status: RunStatus = "failed"
        try:
            self.recipe.execute(self.context)
            status = "completed"

        except KeyboardInterrupt:
            status = "interrupted"
            raise

        finally:
            self.context.output_router.write(
                RunEvent(
                    kind="status",
                    name="experiment/status",
                    value=status,
                    stage=None,
                    step=None,
                )
            )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.context.output_router.close()


class Experiment:
    """Single pass: each trial is built only when iteration reaches it."""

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
