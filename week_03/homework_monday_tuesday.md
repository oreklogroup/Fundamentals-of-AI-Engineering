# Week 3 Monday and Tuesday Homework

This file summarizes the completed Week 3 Monday and Tuesday exercises.

## Monday: Tokens and Context Windows

Completed work:

- Implemented `token_budget_summary_todo` in `01_tokens_context.ipynb`.
- Added `monday_tokens_context.py` with a reusable token-budget helper.
- The helper reports:
  - approximate regex token count
  - optional `tiktoken` count when `tiktoken` is installed
  - context-window fit report with reserved output budget

Run:

```bash
python3 week_03/monday_tokens_context.py
```

## Tuesday: Prompt Contracts

Completed work:

- Implemented `build_refusal_contract_todo` in `02_prompt_contracts.ipynb`.
- Added `tuesday_prompt_contracts.py` with:
  - strict JSON prompt contract
  - exact-key validation
  - refusal-aware output schema
  - simulated model outputs for local testing

Run:

```bash
python3 week_03/tuesday_prompt_contracts.py
```

## Test Command

```bash
python3 -m unittest tests/test_week03_mon_tue.py
```
