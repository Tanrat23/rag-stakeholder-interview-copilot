"""Step 1 of the system: extract requirements turn by turn and score them against the labels.

Run:  python extract_requirements.py --limit 40      (quick check: first 40 turns of interview 1)
      python extract_requirements.py                 (all of interview 1)
      python extract_requirements.py -i 1 2 3 4      (the tuning interviews)
      python extract_requirements.py -i 1 --score-only --threshold 0.7   (re-score, no model calls)
"""
import argparse, json, math, statistics, time, urllib.request
from pathlib import Path

# Settings: the model that extracts requirements, the model for similarity, the server address and the folders
MODEL = "qwen3:8b"
EMBED = "all-minilm"
HOST = "http://localhost:11434"
DATA = Path("interviews_v3")
OUT = Path("extraction_results")
CONTEXT = 4   # earlier turns shown to the model

# The shape the model must answer in, so we always get valid JSON
SCHEMA = {"type": "object", "required": ["requirements"], "properties": {"requirements": {"type": "array", "items": {
    "type": "object", "required": ["quote", "kind", "text", "type"], "properties": {
        "quote": {"type": "string"},
        "kind": {"type": "string", "enum": ["requirement", "current_situation", "worry", "wish", "asset"]},
        "text": {"type": "string"},
        "type": {"type": "string", "enum": ["functional", "data", "security", "performance", "safety", "usability"]}}}}}}

# The instructions for the model, with examples of what is NOT a requirement
PROMPT = """You extract software requirements from a stakeholder interview about a cybersecurity product.

Earlier turns, for context only:
{context}

Latest turn:
{speaker}: {text}

List the requirements the client states in the LATEST turn only.
Be strict. A requirement is a specific rule that can be checked, which the client firmly says must hold,
for example with "must", "has to", "needs to", "no exceptions" or a clear number or limit.
These are NOT requirements:
- "We would like it to be flexible" (vague wish)
- "Right now someone checks that by hand" (current practice)
- "I worry that someone could get in" (worry)
- "Yeah, we should probably look at that" (not firm)
- "We have a spreadsheet, but it is split across teams" (describes what exists now)
- "What matters most to us is our payroll data" (says what is valuable, not what must be done)
Report each rule once. Do not split one rule into several. Do not report a rule already stated in the earlier turns.
For each candidate give, in this order:
- quote: the exact words from the latest turn
- kind: "requirement" (must hold in future), "current_situation" (how things are now), "worry", "wish" (vague) or "asset" (what is valuable)
- text: one clear sentence that keeps the client's meaning. Do not add "must" if the client only describes something.
- type
Most turns contain no requirement. Then return an empty list."""

# Sends a request to the Ollama server and returns its reply
def post(path, body):
    req = urllib.request.Request(HOST + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)

# Asks the model about one turn and returns its list of candidate requirements
def ask(prompt):
    reply = post("/api/chat", {"model": MODEL, "stream": False, "think": False, "format": SCHEMA, "keep_alive": "30m",
                               "messages": [{"role": "user", "content": prompt}],
                               "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1024}})
    try:
        return json.loads(reply["message"]["content"])["requirements"]
    except (ValueError, KeyError):
        print("  warning: could not read one model reply")
        return []

# Turns sentences into lists of numbers (vectors) so we can compare their meaning
def embed(texts):
    return post("/api/embed", {"model": EMBED, "input": texts})["embeddings"] if texts else []

# Similarity of two vectors: close to 1 means the same meaning, close to 0 means unrelated
def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

# Reads the interview turn by turn, like a live meeting, and collects the requirements
def extract(turns, limit):
    """Process the interview in order, as it would happen live."""
    # found = extracted requirements, seconds = time the model needed per turn
    found, seconds = [], []
    ask("Reply with an empty list.")  # load the model so the first turn is not timed with loading
    for n, turn in enumerate(turns[:limit]):
        # Only the client turns can contain requirements
        if not turn["speaker"].startswith("Client"):
            continue
        # The last few turns, shown to the model as background
        context = "\n".join(f'{t["speaker"]}: {t["text"]}' for t in turns[max(0, n - CONTEXT):n]) or "(start)"
        # Time the model call (this is our speed number)
        start = time.time()
        reqs = ask(PROMPT.format(context=context, speaker=turn["speaker"], text=turn["text"]))
        seconds.append(time.time() - start)
        for r in reqs:
            # Keep only real requirements. Skip current situation, worries, wishes and assets
            if r.get("kind", "requirement") != "requirement":
                print(f'  turn {n}: (left out, {r["kind"]}) {r["text"]}')
                continue
            found.append({**r, "turn": n, "speaker": turn["speaker"]})
            print(f'  turn {n}: {r["text"]}')
    return found, seconds

# Matches the extracted requirements to the labels. A match needs a similarity of at least the threshold
def score(found, gold, threshold):
    """Match each labelled requirement to at most one extracted one, most similar pairs first."""
    # Vectors for the extracted sentences (fv) and the labelled sentences (gv)
    fv, gv = embed([f["text"] for f in found]), embed([g["text"] for g in gold])
    pairs = sorted(((cosine(g, f), i, j) for i, g in enumerate(gv) for j, f in enumerate(fv)), reverse=True)
    # matched: label to extracted item. used: extracted items that already have a match
    matched, used = {}, set()
    for sim, i, j in pairs:
        if sim >= threshold and i not in matched and j not in used:
            matched[i] = j
            used.add(j)
    # an extracted requirement that says the same as a matched one is a repeat, not a mistake
    repeats = {j for j in range(len(found)) if j not in used and any(cosine(fv[j], gv[i]) >= threshold for i in matched)}
    return matched, used, repeats

# Writes a count as 'a/b = 0.xx'
def ratio(a, b):
    return f"{a}/{b} = {a / b:.2f}" if b else "none to find"

# Reads the options, runs the extraction for each interview and prints the scores
def main():
    # Command line options
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--interviews", type=int, nargs="+", default=[1])
    ap.add_argument("--limit", type=int, help="only the first N turns")
    ap.add_argument("--threshold", type=float, default=0.65)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    # Counters for recall: natural requirements and inserted (plain sentence) ones
    total = {"natural": [0, 0], "inserted": [0, 0]}
    hits = extracted = 0
    all_seconds = []
    for number in args.interviews:
        stem = f"interview_{number:02d}"
        # Load the interview and its answer key
        turns = json.loads((DATA / f"{stem}.json").read_text(encoding="utf-8"))
        gold = json.loads((DATA / f"{stem}_labels.json").read_text(encoding="utf-8"))["requirements"]
        limit = args.limit or len(turns)
        gold = [g for g in gold if g["turn"] < limit]
        saved = OUT / (f"{stem}_first{args.limit}.json" if args.limit else f"{stem}.json")
        print(f"{stem}:")
        # --score-only re-uses saved results, so the model is not called again
        if args.score_only:
            result = json.loads(saved.read_text(encoding="utf-8"))
        else:
            found, seconds = extract(turns, limit)
            result = {"model": MODEL, "found": found, "seconds": seconds}
            saved.write_text(json.dumps(result, indent=2), encoding="utf-8")
        found = result["found"]
        matched, used, repeats = score(found, gold, args.threshold)
        for i, g in enumerate(gold):
            group = "inserted" if g["source"] == "inserted" else "natural"
            total[group][0] += i in matched
            total[group][1] += 1
        hits += len(used)
        extracted += len(found) - len(repeats)
        all_seconds += result["seconds"]
        # Vectors for the extracted sentences (fv) and the labelled sentences (gv)
        fv, gv = embed([f["text"] for f in found]), embed([g["text"] for g in gold])
        # Show the matched pairs with their similarity
        print("\n  MATCHED (similarity | label | extracted):")
        for i, j in matched.items():
            print(f'    {cosine(gv[i], fv[j]):.2f} | {gold[i]["text"]} | {found[j]["text"]}')
        print("  MISSED:")
        for i, g in enumerate(gold):
            if i not in matched:
                print(f'    turn {g["turn"]}: {g["text"]}')
                if fv:
                    sim, j = max((cosine(gv[i], v), j) for j, v in enumerate(fv))
                    print(f'      closest ({sim:.2f}): {found[j]["text"]}')
        # Show the extra items. Check them by hand, some may be real but not labelled
        print("  EXTRA (check by hand, some may be real but unlabelled):")
        for j, f in enumerate(found):
            if j not in used and j not in repeats:
                print(f'    turn {f["turn"]}: {f["text"]}')
        print(f"  repeats ignored: {len(repeats)}")
    # Final scores over all chosen interviews
    found_all, gold_all = (sum(v[k] for v in total.values()) for k in (0, 1))
    print(f"\nRecall, all:      {ratio(found_all, gold_all)}")
    print(f"Recall, natural:  {ratio(*total['natural'])}")
    print(f"Recall, inserted: {ratio(*total['inserted'])}")
    print(f"Precision:        {ratio(hits, extracted)}")
    if all_seconds:
        s = sorted(all_seconds)
        print(f"Seconds per client turn: median {statistics.median(s):.2f}, 95% under {s[int(0.95 * (len(s) - 1))]:.2f}")

# Start the program
if __name__ == "__main__":
    main()