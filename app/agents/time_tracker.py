import time
import logging


class FastTimer:
    def __init__(self, logger=None):
        self.logger = logger
        self.timings = {}

    def time_function(self, label: str, func, *args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        self.timings[label] = elapsed
        if self.logger and self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(f"{label} took {elapsed:.4f} seconds")
        return result

    def log_results(self):
        if self.logger and self.logger.isEnabledFor(logging.DEBUG):
            for label, elapsed in self.timings.items():
                self.logger.debug(f"{label} took {elapsed:.4f} seconds")