"""Unit tests for stock_agent.ai_summary (TemplateSummarizer and mocked T5Summarizer)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from stock_agent.ai_summary import T5Summarizer, TemplateSummarizer
from stock_agent.analysis import analyze_stock
from stock_agent.config import SAMPLE_DATA_PATH
from stock_agent.processing import load_stock_data


def test_template_summarizer_deterministic_output() -> None:
    """TemplateSummarizer builds a readable paragraph offline including warnings."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    insights = analyze_stock(df, "RELIANCE")

    summarizer = TemplateSummarizer()
    text = summarizer.summarize(insights)

    assert "RELIANCE" in text
    assert "₹" in text
    assert "Growth:" in text
    assert "365d change may be distorted by a split/bonus" in text


def test_t5_summarizer_mocked_beam_search() -> None:
    """T5Summarizer uses beam search without sampling params and decodes output."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    insights = analyze_stock(df, "SBILIFE")

    mock_tokenizer = MagicMock()
    mock_tokenizer.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
    mock_tokenizer.decode.return_value = "SBILIFE shows steady performance."

    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_model.generate.return_value = torch.tensor([[10, 11, 12]])

    fake_transformers = SimpleNamespace(
        T5Tokenizer=SimpleNamespace(from_pretrained=MagicMock(return_value=mock_tokenizer)),
        T5ForConditionalGeneration=SimpleNamespace(
            from_pretrained=MagicMock(return_value=mock_model)
        ),
    )

    with patch.dict(sys.modules, {"transformers": fake_transformers}):
        summarizer = T5Summarizer()
        result = summarizer.summarize(insights)

    assert result == "SBILIFE shows steady performance."
    gen_kwargs = mock_model.generate.call_args.kwargs
    assert gen_kwargs["num_beams"] == 4
    assert gen_kwargs["no_repeat_ngram_size"] == 3
    assert "temperature" not in gen_kwargs
    assert "top_k" not in gen_kwargs
    assert "top_p" not in gen_kwargs


def test_t5_summarizer_falls_back_on_error() -> None:
    """T5Summarizer falls back to TemplateSummarizer when model loading or inference fails."""
    df = load_stock_data(SAMPLE_DATA_PATH)
    insights = analyze_stock(df, "SBILIFE")
    expected = TemplateSummarizer().summarize(insights)

    fake_transformers = SimpleNamespace(
        T5Tokenizer=SimpleNamespace(from_pretrained=MagicMock(side_effect=OSError("Offline mode"))),
        T5ForConditionalGeneration=SimpleNamespace(from_pretrained=MagicMock()),
    )

    with patch.dict(sys.modules, {"transformers": fake_transformers}):
        summarizer = T5Summarizer()
        assert summarizer.summarize(insights) == expected
