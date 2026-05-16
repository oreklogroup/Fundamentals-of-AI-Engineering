#!/usr/bin/env python3
"""Week 3 Monday homework: token and context budget helpers."""

from __future__ import annotations

import json
import re
from typing import Optional


def simple_tokenize(text: str) -> list[str]:
    """Return a rough regex tokenization that works without dependencies."""
    return re.findall(r"\w+|[^\w\s]", text)


def _get_tiktoken_encoding(model: str):
    try:
        import tiktoken
    except Exception:
        return None

    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        return tiktoken.get_encoding("cl100k_base")


def count_tiktoken_tokens(text: str, model: str = "gpt-4o") -> Optional[int]:
    """Return the model tokenizer count, or None when tiktoken is unavailable."""
    enc = _get_tiktoken_encoding(model)
    if enc is None:
        return None
    return int(len(enc.encode(text)))


def token_budget_summary(text: str, model: str = "gpt-4o") -> dict[str, Optional[int]]:
    """Return both approximate and exact token counts when available."""
    return {
        "n_simple_tokens": len(simple_tokenize(text)),
        "n_tiktoken_tokens": count_tiktoken_tokens(text, model=model),
    }


def context_budget_report(
    *,
    system_prompt: str,
    user_prompt: str,
    retrieved_context: str = "",
    context_window_tokens: int = 4096,
    reserved_output_tokens: int = 500,
    model: str = "gpt-4o",
) -> dict[str, object]:
    """Estimate whether an LLM request fits in the context window."""
    combined_input = "\n\n".join(
        part for part in [system_prompt, user_prompt, retrieved_context] if part
    )
    exact_count = count_tiktoken_tokens(combined_input, model=model)
    input_tokens = exact_count

    if input_tokens is None:
        input_tokens = len(simple_tokenize(combined_input))

    total_budgeted_tokens = input_tokens + reserved_output_tokens
    remaining_tokens = context_window_tokens - total_budgeted_tokens

    return {
        "model": model,
        "context_window_tokens": context_window_tokens,
        "input_tokens_estimate": input_tokens,
        "used_exact_tokenizer": exact_count is not None,
        "reserved_output_tokens": reserved_output_tokens,
        "total_budgeted_tokens": total_budgeted_tokens,
        "remaining_tokens": remaining_tokens,
        "fits": remaining_tokens >= 0,
    }


def main() -> None:
    examples = [
        "Hello world!",
        "https://example.com/some/path?with=query&and=more",
    ]

    print("Token summaries:")
    for text in examples:
        print(json.dumps({"text": text, **token_budget_summary(text)}, indent=2))

    report = context_budget_report(
        system_prompt="You are an information extraction engine.",
        user_prompt="Extract person and company. Return only JSON.",
        retrieved_context="data " * 400,
        context_window_tokens=1024,
        reserved_output_tokens=200,
    )
    print("\nContext budget report:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
