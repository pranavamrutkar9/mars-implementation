from __future__ import annotations

from contextlib import contextmanager
import logging
from pathlib import Path
import threading
import time
from typing import Any, Iterator

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from models import StageTiming, UsageMetrics

# Approximate USD pricing per 1M tokens (input, output)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "default": (0.15, 0.60),
}

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def get_logger(name: str = "research_system", log_file: str | Path | None = "research_pipeline.log") -> logging.Logger:
    """Return a configured logger writing to console and optionally a log file."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


@contextmanager
def track_stage(
    stage_name: str,
    timings: list[StageTiming],
    logger: logging.Logger | None = None,
) -> Iterator[None]:
    """Time a pipeline stage, log start/completion, and append a StageTiming."""
    if logger is not None:
        logger.info("Starting stage: %s", stage_name)
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = round(time.perf_counter() - start, 3)
        timings.append(StageTiming(stage=stage_name, duration_seconds=elapsed))
        if logger is not None:
            logger.info("Completed stage: %s (%.3fs)", stage_name, elapsed)


class TokenCostTracker(BaseCallbackHandler):
    """Thread-safe LangChain callback handler tracking tokens and estimated USD cost."""

    def __init__(self, model_name: str = "gemini-2.5-flash") -> None:
        super().__init__()
        self.model_name = model_name
        self._lock = threading.Lock()
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.llm_calls = 0

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        in_tok = 0
        out_tok = 0
        tot_tok = 0

        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg is not None else None
                if isinstance(usage, dict):
                    in_tok += int(usage.get("input_tokens", 0) or 0)
                    out_tok += int(usage.get("output_tokens", 0) or 0)
                    tot_tok += int(usage.get("total_tokens", 0) or 0)

        if in_tok == 0 and out_tok == 0 and isinstance(response.llm_output, dict):
            usage_dict = (
                response.llm_output.get("token_usage")
                or response.llm_output.get("usage_metadata")
                or {}
            )
            if isinstance(usage_dict, dict):
                in_tok = int(usage_dict.get("input_tokens") or usage_dict.get("prompt_tokens") or 0)
                out_tok = int(usage_dict.get("output_tokens") or usage_dict.get("completion_tokens") or 0)
                tot_tok = int(usage_dict.get("total_tokens") or (in_tok + out_tok))

        if tot_tok == 0:
            tot_tok = in_tok + out_tok

        with self._lock:
            self.llm_calls += 1
            self.input_tokens += in_tok
            self.output_tokens += out_tok
            self.total_tokens += tot_tok

    def to_metrics(self) -> UsageMetrics:
        """Snapshot accumulated token usage and estimated USD cost."""
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(
            self.model_name, MODEL_PRICING_PER_1M["default"]
        )
        with self._lock:
            cost = (self.input_tokens / 1_000_000) * in_rate + (
                self.output_tokens / 1_000_000
            ) * out_rate
            return UsageMetrics(
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
                total_tokens=self.total_tokens,
                estimated_cost_usd=round(cost, 6),
                llm_calls=self.llm_calls,
            )
