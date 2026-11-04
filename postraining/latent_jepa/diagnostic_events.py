"""TensorBoard observations for diagnostics; no inferred training metrics."""

import atexit
import math
from torch.utils.tensorboard import SummaryWriter


class DiagnosticEvents:
    def __init__(self, out, description):
        self.writer = SummaryWriter(str(out), flush_secs=2)
        atexit.register(self.writer.close)
        self.writer.add_text("diagnostic/description", description)
        self.writer.add_scalar("progress/started", 1, 0)
        self.writer.flush()

    def progress(self, stage, completed, elapsed, total=None):
        self.writer.add_scalar(f"progress/{stage}_completed", completed, int(elapsed))
        if total is not None:
            self.writer.add_scalar(f"progress/{stage}_fraction", completed / total, int(elapsed))
        self.writer.add_scalar("progress/elapsed_seconds", elapsed, int(elapsed))
        self.writer.flush()

    def summary(self, data):
        def write(value, tag):
            if isinstance(value, dict):
                for key, item in value.items():
                    write(item, f"{tag}/{key}")
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    write(item, f"{tag}/{index}")
            elif isinstance(value, (int, float)) and math.isfinite(value):
                self.writer.add_scalar(tag, value, 0)
        write(data, "results")
        self.writer.add_scalar("job/summary_available", 1, 0)
        self.writer.flush()
        self.writer.close()
