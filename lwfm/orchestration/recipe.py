from lwfm.orchestration.runcontext import RunContext
from lwfm.orchestration.stages import Stage, StageResult


class Recipe:
    def __init__(self, stages: list[Stage]):
        names = [stage.name for stage in stages]

        if len(set(names)) < len(names):
            raise ValueError("Stage names must be unique")

        self.stages = stages

    def execute(self, ctx: RunContext) -> list[StageResult]:
        """Runs each stage in order, and records it once it completes. A stage the
        resumed run already completed is restored instead of run again."""
        results = []

        for stage in self.stages:
            if stage.name in ctx.completed_stages:
                stage.restore(ctx)
                continue

            result = stage.execute(ctx)
            results.append(result)

            if result.status != "completed":
                break

            ctx.completed_stages.append(stage.name)
            ctx.save_record()

        return results
