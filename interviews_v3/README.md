# interviews_v3

The 20 synthetic interviews. JSON files cannot hold comments, so this file explains them.

## interview_XX.json
A list of turns. Each turn has:
- `speaker`: who talks (Software_Manager_01, Client_Security_01, or Client_Ops_01)
- `text`: what they say
- `section`: the NIST CSF 2.0 topic (Govern, Identify, Protect, Detect, Respond, Recover)
- `turn`: the number of the turn, starting at 0

## interview_XX_labels.json (the answer key)
- `labels`: the planted contradictions, biases and interviewer mistakes, each with an `id`, a `type` and the `turn` where it happens
    - C1a and C1b: the two halves of the contradiction
    - B1 and B2: biases
    - M1 and M2: interviewer mistakes
- `requirements`: the 12 planted requirements. Each has:
    - `text`: the requirement in clean words
    - `type`: functional, data, security, performance, safety or usability
    - `speaker`, `turn` and `quote`: who said it, where, and the exact words
    - `source`: `model` (the model wrote it in the first pass), `followup` (the model added it in a second try) or `inserted` (our script added a plain sentence)
- `missing`: planted items that could not be placed (only M2 in interview 06)
