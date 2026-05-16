#!/usr/bin/env python3
"""Week 3 Tuesday homework: prompt contracts and JSON validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Extracted:
    person: Optional[str]
    company: Optional[str]


@dataclass(frozen=True)
class RefusalAwareExtraction:
    ok: bool
    person: Optional[str]
    company: Optional[str]
    error: Optional[str]


def validate_exact_keys(obj: dict, required_keys: set[str]) -> None:
    extra = set(obj.keys()) - required_keys
    missing = required_keys - set(obj.keys())
    if missing:
        raise ValueError(f"missing keys: {sorted(missing)}")
    if extra:
        raise ValueError(f"extra keys: {sorted(extra)}")


def _validate_optional_string(value: object, field_name: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be string or null")
    return value


def parse_basic_contract_output(text: str) -> Extracted:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("output must be a JSON object")

    validate_exact_keys(data, {"person", "company"})
    return Extracted(
        person=_validate_optional_string(data["person"], "person"),
        company=_validate_optional_string(data["company"], "company"),
    )


def parse_refusal_contract_output(text: str) -> RefusalAwareExtraction:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("output must be a JSON object")

    validate_exact_keys(data, {"ok", "person", "company", "error"})

    if not isinstance(data["ok"], bool):
        raise ValueError("ok must be boolean")

    person = _validate_optional_string(data["person"], "person")
    company = _validate_optional_string(data["company"], "company")
    error = _validate_optional_string(data["error"], "error")

    if data["ok"]:
        if error is not None:
            raise ValueError("error must be null when ok is true")
    else:
        if person is not None or company is not None:
            raise ValueError("person and company must be null when ok is false")
        if not error:
            raise ValueError("error must be a non-empty string when ok is false")

    return RefusalAwareExtraction(
        ok=data["ok"],
        person=person,
        company=company,
        error=error,
    )


def build_extraction_prompt(text: str) -> str:
    return (
        "Role: Information extraction engine.\n"
        "Task: Extract a person name and a company name from the input.\n"
        "Output: Return ONLY valid JSON with exactly these keys: person, company.\n"
        "Constraints: no markdown, no prose, no additional keys.\n"
        "Missing data rule: use null when a person or company is not found.\n\n"
        f"Input text:\n{text}\n"
    )


def build_refusal_contract(text: str) -> str:
    return (
        "Role: Information extraction engine.\n"
        "Task: Extract a person name and a company name from the input.\n"
        "Return ONLY valid JSON.\n"
        "Output schema: exactly these keys: ok, person, company, error.\n"
        "Constraints: no markdown, no prose, no additional keys.\n"
        "Success rule: if extraction is possible, set ok=true and error=null.\n"
        "Missing data rule: when ok=true, use null for missing person or company.\n"
        "Failure rule: if the task cannot be completed, set ok=false, "
        "person=null, company=null, and error to a short reason.\n\n"
        f"Input text:\n{text}\n"
    )


def simulate_model_output(prompt: str) -> str:
    """Small stand-in for an LLM call so the validator can be tested locally."""
    if "Ada" in prompt:
        return '{"person": "Ada Lovelace", "company": null}'
    if "Acme" in prompt:
        return '{"person": "John Smith", "company": "Acme Corp"}'
    return '{"person": null, "company": null}'


def main() -> None:
    sample_text = "John Smith from Acme Corp sent a project update."
    prompt = build_extraction_prompt(sample_text)
    raw = simulate_model_output(prompt)
    parsed = parse_basic_contract_output(raw)

    print("Prompt:")
    print(prompt)
    print("Raw output:")
    print(raw)
    print("Parsed output:")
    print(parsed)

    refusal_prompt = build_refusal_contract("No person or company appears here.")
    print("\nRefusal-aware prompt:")
    print(refusal_prompt)


if __name__ == "__main__":
    main()
