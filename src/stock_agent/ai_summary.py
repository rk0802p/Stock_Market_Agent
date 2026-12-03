"""Optional T5-based summary generator wrapper."""

from __future__ import annotations

import logging

from transformers import T5ForConditionalGeneration, T5Tokenizer

from stock_agent.analysis import StockInsights
from stock_agent.config import DEFAULT_MODEL_NAME

logger = logging.getLogger(__name__)


def _fmt_num(value: float | None, fmt: str, prefix: str = "", suffix: str = "") -> str:
    """Format an optional float for prompt strings."""
    if value is None:
        return "N/A"
    return f"{prefix}{format(value, fmt)}{suffix}"


class T5SummaryModel:
    """Wrapper around a HuggingFace T5 model for generating stock summaries."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        """Load the tokenizer and sequence-to-sequence model."""
        self.model_name = model_name
        logger.info("Loading T5 model '%s'...", model_name)
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        logger.info("T5 model '%s' loaded.", model_name)

    def build_prompt(self, insights: StockInsights) -> str:
        """Build a concise text prompt from a ``StockInsights`` dataclass."""
        price_str = _fmt_num(insights.current_price, ",.2f", prefix="₹")
        daily_str = _fmt_num(insights.daily_change, "+.2f", suffix="%")
        low_str = _fmt_num(insights.year_low, ",.2f", prefix="₹")
        high_str = _fmt_num(insights.year_high, ",.2f", prefix="₹")
        monthly_str = _fmt_num(insights.monthly_change, "+.2f", suffix="%")
        yearly_str = _fmt_num(insights.yearly_change, "+.2f", suffix="%")
        value_str = _fmt_num(insights.value_cr, ",.0f", prefix="₹", suffix="Cr")

        return (
            f"Question: Summarize {insights.symbol} ({insights.company}) in {insights.industry}. "
            f"Price: {price_str} ({daily_str} today), "
            f"52W range: {low_str}-{high_str}, "
            f"30D: {monthly_str}, 1Y: {yearly_str}, "
            f"Value: {value_str}. Answer:"
        )

    def summarize(self, insights: StockInsights, max_length: int = 256) -> str:
        """Generate a textual summary for the given stock insights."""
        prompt = self.build_prompt(insights)
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        outputs = self.model.generate(
            inputs["input_ids"],
            max_length=max_length,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
        return str(self.tokenizer.decode(outputs[0], skip_special_tokens=True))
