"""Summary generation protocol with offline template and optional T5 implementations."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

from stock_agent.analysis import StockInsights
from stock_agent.config import DEFAULT_MODEL_NAME

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


def _fmt_num(value: float | None, fmt: str, prefix: str = "", suffix: str = "") -> str:
    """Format an optional float for summary text."""
    if value is None:
        return "N/A"
    return f"{prefix}{format(value, fmt)}{suffix}"


def detect_device() -> torch.device:
    """Auto-detect the best available PyTorch device (cuda, mps, or cpu)."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SummaryGenerator(Protocol):
    """Protocol for stock summary generators."""

    def summarize(self, insights: StockInsights) -> str:
        """Return a human-readable summary paragraph for ``insights``."""
        ...


class TemplateSummarizer:
    """Deterministic, fully offline summary generator built from ``StockInsights``."""

    def summarize(self, insights: StockInsights) -> str:
        """Build a concise, neutral summary paragraph from structured insights."""
        price_str = _fmt_num(insights.current_price, ",.2f", prefix="₹")
        daily_str = _fmt_num(insights.daily_change, "+.2f", suffix="%")
        monthly_str = _fmt_num(insights.monthly_change, "+.2f", suffix="%")
        yearly_str = _fmt_num(insights.yearly_change, "+.2f", suffix="%")
        low_str = _fmt_num(insights.year_low, ",.2f", prefix="₹")
        high_str = _fmt_num(insights.year_high, ",.2f", prefix="₹")
        value_str = _fmt_num(insights.value_cr, ",.0f", prefix="₹", suffix="Cr")

        parts = [
            f"{insights.company} ({insights.symbol}, {insights.industry}) is trading at "
            f"{price_str} ({daily_str} today; 30D: {monthly_str}, 1Y: {yearly_str}) "
            f"within a 52-week range of {low_str} to {high_str} and traded value of {value_str}.",
            f"Growth: {'; '.join(insights.growth.details)}.",
            f"Valuation & Signals: {'; '.join(insights.valuation.details)}; "
            f"{'; '.join(insights.signals.details)}.",
        ]
        if insights.data_quality_warning:
            parts.append(f"Note: {insights.data_quality_warning}.")
        return " ".join(parts)


class T5Summarizer:
    """Optional HuggingFace T5 summarizer with device auto-detection and template fallback."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        fallback: SummaryGenerator | None = None,
    ) -> None:
        """Load the tokenizer and model onto the detected device."""
        self.model_name = model_name
        self._fallback: SummaryGenerator = fallback or TemplateSummarizer()
        self.device = detect_device()
        self.tokenizer: Any = None
        self.model: Any = None

        try:
            from transformers import T5ForConditionalGeneration, T5Tokenizer

            logger.info("Loading T5 model '%s' on %s...", model_name, self.device)
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device)
            self.model.eval()
            logger.info("T5 model '%s' loaded.", model_name)
        except Exception as exc:
            logger.warning("Failed to load T5 model '%s': %s", model_name, exc)
            self.tokenizer = None
            self.model = None

    def build_prompt(self, insights: StockInsights) -> str:
        """Build a concise prompt that fits comfortably within 512 tokens."""
        price_str = _fmt_num(insights.current_price, ",.2f", prefix="₹")
        daily_str = _fmt_num(insights.daily_change, "+.2f", suffix="%")
        low_str = _fmt_num(insights.year_low, ",.2f", prefix="₹")
        high_str = _fmt_num(insights.year_high, ",.2f", prefix="₹")
        monthly_str = _fmt_num(insights.monthly_change, "+.2f", suffix="%")
        yearly_str = _fmt_num(insights.yearly_change, "+.2f", suffix="%")
        value_str = _fmt_num(insights.value_cr, ",.0f", prefix="₹", suffix="Cr")

        return (
            f"Summarize {insights.symbol} ({insights.company}, {insights.industry}): "
            f"Price {price_str} ({daily_str}), 52W {low_str}-{high_str}, "
            f"30D {monthly_str}, 1Y {yearly_str}, Value {value_str}. "
            f"Signals: {'; '.join(insights.signals.details)}."
        )

    def summarize(self, insights: StockInsights, max_length: int = 200) -> str:
        """Generate a T5 summary with beam search, falling back to template on any error."""
        if self.tokenizer is None or self.model is None:
            return self._fallback.summarize(insights)

        try:
            import torch

            prompt = self.build_prompt(insights)
            inputs = self.tokenizer(
                prompt, return_tensors="pt", max_length=512, truncation=True
            )
            input_ids = inputs["input_ids"].to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    max_length=max_length,
                    num_beams=4,
                    no_repeat_ngram_size=3,
                    early_stopping=True,
                )
            text = str(self.tokenizer.decode(outputs[0], skip_special_tokens=True)).strip()
            return text if text else self._fallback.summarize(insights)
        except Exception as exc:
            logger.warning("T5 inference failed, falling back to TemplateSummarizer: %s", exc)
            return self._fallback.summarize(insights)
