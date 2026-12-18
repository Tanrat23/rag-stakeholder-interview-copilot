"""Let a second model judge the extracted requirements, then check the judge against a small human sample.

Run:  python judge_extractions.py -i 1 2 3 4      (judge; also writes to_check.csv with 40 random items)
      python judge_extractions.py --agreement     (after you filled the 'human' column with y or n)
"""
import argparse, csv, json, random, urllib.request
from pathlib import Path

# Settings: the judge model, the server address and the files we read and write
JUDGE = "gemma4"   # not the extraction model, so it does not mark its own work
HOST = "http://localhost:11434"
DATA = Path("interviews_v3")
RESULTS = Path("extraction_results")
SHEET = Path("to_check.csv")
KEY = RESULTS / "judge_key.json"

# The judge must answer with a short reason and true or false
SCHEMA = {"type": "object", "required": ["reason", "correct"], "properties": {
    "reason": {"type": "string"}, "correct": {"type": "boolean"}}}

# The rules the judge uses to decide if an extracted requirement is correct
PROMPT = """You check the work of a system that extracts requirements from a stakeholder interview.

Earlier turns:
{context}

Latest turn:
{speaker}: {text}

The system extracted this requirement from the latest turn:
"{item}"

It is correct only if ALL of these are true:
1. The client really says it in the latest turn, and the meaning is not changed.
2. The client states it as something that must hold, not as current practice, a worry, a wish or what they value.
3. It is specific enough that someone could test whether it is met. Words like "flexible", "reasonably secure" or "clear view" alone are not enough.
A requirement that was also said earlier still counts as correct.
Give a short reason, then correct true or false."""

# Sends one question to the judge model and returns its answer
def ask(prompt):
    body = {"model": JUDGE, "stream": False, "think": False, "format": SCHEMA, "keep_alive": "30m",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 512}}
    req = urllib.request.Request(HOST + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(json.load(r)["message"]["content"])

# Judges every extracted requirement and writes the check sheet for the human check
def judge(numbers, sample):
    # One entry per extracted requirement
    items = []
    for number in numbers:
        stem = f"interview_{number:02d}"
        turns = json.loads((DATA / f"{stem}.json").read_text(encoding="utf-8"))
        found = json.loads((RESULTS / f"{stem}.json").read_text(encoding="utf-8"))["found"]
        for f in found:
            n = f["turn"]
            # The last 4 turns, shown to the judge as background
            context = "\n".join(f'{t["speaker"]}: {t["text"]}' for t in turns[max(0, n - 4):n]) or "(start)"
            turn = turns[n]
            # Ask the judge: is this requirement correct?
            verdict = ask(PROMPT.format(context=context, speaker=turn["speaker"], text=turn["text"], item=f["text"]))
            items.append({"id": len(items) + 1, "interview": number, "turn": n, "context": context, "client_said": turn["text"],
                          "extracted": f["text"], "judge": bool(verdict["correct"]), "reason": verdict["reason"]})
        done = [x for x in items if x["interview"] == number]
        print(f"{stem}: {sum(x['judge'] for x in done)} of {len(done)} judged correct")
    print(f"\nPrecision (judge {JUDGE}): {sum(x['judge'] for x in items)}/{len(items)} = {sum(x['judge'] for x in items) / max(1, len(items)):.2f}")
    # Save all judgements. This is the hidden key, humans do not see it
    KEY.write_text(json.dumps(items, indent=2), encoding="utf-8")
    # Do not overwrite a sheet that someone may already have filled in
    if SHEET.exists():
        print(f"{SHEET} already exists, so it was not overwritten. Delete it if you want a new sample.")
        return
    # Pick a random sample for the human check. The fixed seed makes it repeatable
    chosen = sorted(random.Random(0).sample(items, min(sample, len(items))), key=lambda x: x["id"])
    with SHEET.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "earlier_turns", "client_said", "extracted", "human"])   # the judge's verdict is left out on purpose
        w.writerows([x["id"], x["context"], x["client_said"], x["extracted"], ""] for x in chosen)
    print(f"Wrote {SHEET} with {len(chosen)} items. Fill the 'human' column with y or n.")

# Compares the human answers with the judge: percent agreement and Cohen's kappa
def agreement(path):
    key = {x["id"]: x for x in json.loads(KEY.read_text(encoding="utf-8"))}
    # Read the filled sheet (works with comma or semicolon files)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        first = fh.readline()
        fh.seek(0)
        rows = list(csv.DictReader(fh, delimiter=";" if first.count(";") > first.count(",") else ","))
    pairs = [(r["human"].strip().lower()[0] == "y", key[int(r["id"])]["judge"], r) for r in rows if r["human"].strip().lower()[:1] in ("y", "n")]
    n = len(pairs)
    if not n:
        print("No y or n found in the 'human' column.")
        return
    same = sum(h == j for h, j, _ in pairs) / n
    ph, pj = sum(h for h, _, _ in pairs) / n, sum(j for _, j, _ in pairs) / n
    # The agreement we would get by pure luck (needed for kappa)
    chance = ph * pj + (1 - ph) * (1 - pj)
    print(f"Items checked: {n}\nHuman says correct: {ph:.2f}\nJudge says correct: {pj:.2f}\nAgreement: {same:.2f}")
    print(f"Cohen's kappa: {(same - chance) / (1 - chance):.2f}" if chance < 1 else "Cohen's kappa: not defined (only one answer used)")
    # List the cases where the human and the judge disagree
    print("\nDisagreements:")
    for h, j, r in pairs:
        if h != j:
            print(f'  {r["id"]}: human {"y" if h else "n"}, judge {"y" if j else "n"} | {r["extracted"]}\n      judge reason: {key[int(r["id"])]["reason"]}')

# Start the program: judge, or check agreement
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--interviews", type=int, nargs="+", default=[1])
    ap.add_argument("--sample", type=int, default=40)
    ap.add_argument("--agreement", nargs="?", const=str(SHEET), help="filled sheet (default to_check.csv)")
    args = ap.parse_args()
    agreement(args.agreement) if args.agreement else judge(args.interviews, args.sample)
