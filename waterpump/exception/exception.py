class WaterPumpException(Exception):
    """Application error with optional source location from a caught exception."""

    def __init__(self, message: str, error: Exception | None = None):
        if error is not None:
            message = f"{message}: {type(error).__name__}: {error}"
            trace = error.__traceback__
            if trace is not None:
                while trace.tb_next is not None:
                    trace = trace.tb_next
                filename = trace.tb_frame.f_code.co_filename
                message += f" ({filename}:{trace.tb_lineno})"
        super().__init__(message)
