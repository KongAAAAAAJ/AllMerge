"""Expected longitudinal planning failures handled by emergency braking."""


class SpeedPlanningError(RuntimeError):
    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage
