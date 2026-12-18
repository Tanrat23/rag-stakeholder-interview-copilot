# extraction_results

Output of `extract_requirements.py` and `judge_extractions.py`. JSON files cannot hold comments, so this file explains them.

- `interview_01.json`: the requirements Qwen3 extracted from interview 1 (`found`), the model name, and the seconds per client turn (`seconds`)
- `judge_key.json`: for each extracted requirement, the judge's verdict (`judge`: true or false) and its short `reason`. Humans do not see this when they fill in `to_check.csv`
