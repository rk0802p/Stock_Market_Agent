"""Optional T5-based summary generator wrapper."""

from __future__ import annotations

import logging
from typing import Any

from transformers import T5ForConditionalGeneration, T5Tokenizer

from stock_agent.config import DEFAULT_MODEL_NAME

logger = logging.getLogger(__name__)


class T5SummaryModel:
    """Wrapper around a HuggingFace T5 model for generating stock summaries."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        """Load the tokenizer and sequence-to-sequence model."""
        self.model_name = model_name
        logger.info("Loading T5 model '%s'...", model_name)
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        logger.info("T5 model '%s' loaded.", model_name)

    def build_prompt(self, analysis: dict[str, Any]) -> str:
        """Build a concise text prompt from an analysis dictionary."""
        basic = analysis["basic_info"]
        price = analysis["price_data"]
        perf = analysis["performance"]
        trading = analysis["trading_info"]
        return (
            f"Question: Summarize {basic['symbol']} ({basic['company']}) in {basic['industry']}. "
            f"Price: ₹{price['current_price']:,.2f} ({perf['daily_change']:+.2f}% today), "
            f"52W range: ₹{price['year_range']['low']:,.2f}-₹{price['year_range']['high']:,.2f}, "
            f"30D: {perf['monthly_change']:+.2f}%, 1Y: {perf['yearly_change']:+.2f}%, "
            f"Value: ₹{trading['value_cr']:,.0f}Cr. Answer:"
        )

    def summarize(self, analysis: dict[str, Any], max_length: int = 256) -> str:
        """Generate a textual summary for the given stock analysis."""
        prompt = self.build_prompt(analysis)
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        outputs = self.model.generate(
            inputs["input_ids"],
            max_length=max_length,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
        return str(self.tokenizer.decode(outputs[0], skip_special_tokens=True))
