# Real-Time RAG-Assisted Copilot for Stakeholder Interviews

Advanced NLP project (University of Twente). Supervisor: Martin Schmettow.
Team: Rattan Kumar, Prutha Thakkar, Vihang Bhalerao.

## Contents
- `generate_interviews.py`: creates 20 synthetic cybersecurity requirements interviews with `gemma4` (Ollama), following the 6 NIST CSF 2.0 functions. Planted items: 12 requirements, 1 contradiction, 2 interviewer mistakes, 2 biases.
- `interviews_v3/`: the 20 generated interviews (`interview_XX.json`) and answer keys (`interview_XX_labels.json`).
- `extract_requirements.py`: extracts requirements turn by turn with `qwen3:8b` and scores them against the labels (recall, precision, seconds per turn).
- `judge_extractions.py`: a second model judges the extractions; compares the judge with a human sample (`to_check.csv`).
- `extraction_results/`: outputs of the extraction and judge runs (interview 1 so far).

Every script has short comments in plain English. JSON and CSV files cannot hold comments, so the folders `interviews_v3` and `extraction_results` each have their own README.

## Run (needs a running Ollama server)
```
ollama pull gemma4 && ollama pull qwen3:8b && ollama pull all-minilm
python generate_interviews.py --test      # one short interview
python generate_interviews.py             # all 20 (about 90 minutes on one A10)
python extract_requirements.py --limit 40
python judge_extractions.py -i 1 2 3 4
```

## Status
- Dataset generated (20 interviews, about 7,800 words on average).
- Requirement extraction in progress, tuned on interviews 1 to 4 only; interviews 5 to 20 are kept for final results.
- Not built yet: contradiction check, RAG, follow-up questions.

## Known limits
Labels are generated automatically and only partly checked by hand. The generator sometimes adds unlabelled firm requirements, so automatic precision is a lower bound.
