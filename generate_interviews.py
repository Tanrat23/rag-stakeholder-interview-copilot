"""Generate synthetic cybersecurity requirements interviews with a local Ollama model.

Run:  python generate_interviews.py --test        (1 short interview, to read by hand)
      python generate_interviews.py               (all 20)
"""
import argparse, difflib, json, random, re, urllib.request
from pathlib import Path

# Settings: the model that writes the interviews, the Ollama address, and the output folder
MODEL = "gemma4"
URL = "http://localhost:11434/api/chat"
OUT = Path("interviews_v3")
PER_SECTION = 2   # requirements per topic (1 to 5)

# The 6 topics of every interview (the NIST CSF 2.0 functions). They are the interview agenda
SECTIONS = {  # the six NIST CSF 2.0 functions, used as the interview agenda
    "Govern": "roles, policies, risk appetite, suppliers",
    "Identify": "assets, data, current risks",
    "Protect": "access control, training, data protection",
    "Detect": "monitoring, alerts, logging",
    "Respond": "incident handling, escalation, communication",
    "Recover": "backups, restoring service, lessons learned",
}
# Thinking mistakes (biases) we ask the model to show somewhere in the talk
BIASES = {
    "anchoring": 'the client first mentions a budget of 50,000 euros, then judges every later option against that number, saying things like "that is already way above the fifty we had in mind"',
    "confirmation_bias": 'the manager says they already believe phishing is the only real problem, then asks only for examples that support it, for example "so that confirms it is phishing, right?"',
    "availability_bias": 'the client says a ransomware story they saw on the news last week makes it their top risk, although they have never had such an incident',
    "optimism_bias": 'the client dismisses a risk with words like "we have never been hit, so it will not happen to us"',
    "framing_effect": 'the manager pushes the answer through wording, for example "you would not want to leave customer data exposed, so you want the premium monitoring, right?"',
}
# Mistakes that the interviewer (the software manager) makes
MISTAKES = {
    "missed_tacit_assumption": 'the client says "obviously the backups are fine" and the manager accepts it and changes topic',
    "missed_alternative": 'the client proposes one solution and the manager says "great, we will do that" without asking about other options',
    "missed_clarification": 'the client says access should be "reasonably secure" and the manager says "got it" and changes topic',
    "asked_for_solution": 'the manager asks "how would you like us to build that technically?"',
    "multiple_requirements": 'the manager asks one long question covering logging, access control and backups at once',
}
# Contradictions: the client says one thing early and the opposite later
# Written by us, not by the model, so the answer key is always right.
# Each entry: (early question, early answer), (later question, later answer)
CONTRADICTIONS = [
    (("Just so I have it, how many people have admin rights at the moment?",
      "Admin? Only five people, we keep that list really short."),
     ("And who would be able to log in to this as an administrator?",
      "Oh, the whole ops team can, so that's, what, about twenty people.")),
    (("Is there any restriction on where your customer data can live?",
      "Yes, all of it has to stay inside the EU. No exceptions there."),
     ("Where does the nightly copy of the customer database end up?",
      "Um, that one goes to a server in the United States, I believe.")),
    (("How often do you check that your backups actually work?",
      "Every month. We do a test restore, that's a fixed routine."),
     ("When did someone last restore something from those backups?",
      "Honestly? I don't think anybody has tried since last year.")),
    (("Are people allowed to use their own devices for work?",
      "No, personal laptops are never allowed. That's a hard rule."),
     ("How do your contractors usually connect to the systems?",
      "Most of them just use their own laptops, it's quicker that way.")),
]

# Puts one question and one answer into the interview at a random place
def add_exchange(turns, question, answer, pid, rng):
    """Insert a manager question and client answer after one of the client turns."""
    # Find the places that come right after a client turn
    spots = [n + 1 for n, t in enumerate(turns) if t["speaker"].startswith("Client")]
    at = rng.choice(spots) if spots else len(turns)
    turns[at:at] = [{"speaker": "Software_Manager_01", "text": question, "tags": []},
                    {"speaker": "Client_Security_01", "text": answer, "tags": [pid]}]

# The 30 requirements we can plant: 5 for each topic
# Requirement pool per section: (requirement, type, patterns the client's sentence must match)
REQUIREMENTS = {
    "Govern": [
        ("A named owner must approve every change to a security policy", "functional", [r"approv|sign", r"polic"]),
        ("Each supplier must be reviewed for security once a year", "functional", [r"supplier|vendor", r"year|annual"]),
        ("The system must show which policies each team has accepted", "functional", [r"polic", r"team", r"accept|acknowledg"]),
        ("Security exceptions must expire after ninety days", "functional", [r"exception", r"ninety|\b90\b"]),
        ("Only the risk board may accept a high risk", "functional", [r"risk", r"board", r"high"])],
    "Identify": [
        ("The system must keep an inventory of all servers and applications", "functional", [r"inventory|list|register", r"server", r"app"]),
        ("Every asset must have a named owner", "data", [r"asset", r"owner"]),
        ("Each risk must be rated as low, medium or high", "data", [r"risk", r"low", r"high"]),
        ("The system must flag any device that is not in the inventory", "functional", [r"flag|warn|alert", r"device", r"inventory|list|register"]),
        ("Personal data must be tagged wherever it is stored", "data", [r"personal|pii", r"tag|label|mark"])],
    "Protect": [
        ("Users must sign in with multi-factor authentication", "security", [r"multi.?factor|two.?factor|mfa|second step"]),
        ("An account must lock after five failed sign-in attempts", "security", [r"lock", r"five|\b5\b"]),
        ("A session must end after fifteen minutes without activity", "security", [r"session|log|sign", r"fifteen|\b15\b"]),
        ("Passwords must be at least fourteen characters long", "security", [r"password", r"fourteen|\b14\b"]),
        ("Stored customer data must be encrypted", "security", [r"encrypt", r"data"])],
    "Detect": [
        ("The system must send an alert within five minutes of suspicious activity", "performance", [r"alert|notif", r"five|\b5\b", r"minute"]),
        ("Every change to the security configuration must be logged", "functional", [r"log|record", r"config|setting"]),
        ("Logs must be kept for twelve months", "data", [r"log", r"twelve|\b12\b|a year|one year"]),
        ("The system must warn when someone signs in from a new country", "functional", [r"sign|log", r"country"]),
        ("The dashboard must load within three seconds", "performance", [r"dashboard", r"three|\b3\b", r"second"])],
    "Respond": [
        ("The system must notify the security lead by text message for critical incidents", "functional", [r"text|sms", r"critical|serious|major"]),
        ("Each incident must have a timeline of the actions taken", "functional", [r"incident", r"timeline"]),
        ("A person must confirm before the system isolates a server", "safety", [r"confirm|approv", r"isolat|shut|cut"]),
        ("Critical incidents must be acknowledged within fifteen minutes", "performance", [r"acknowledg|respond|pick", r"fifteen|\b15\b", r"minute"]),
        ("The system must let staff report a suspicious email with one click", "usability", [r"report", r"email", r"click|button"])],
    "Recover": [
        ("The core service must be restored within four hours", "performance", [r"restor|back up|running|online", r"four|\b4\b", r"hour"]),
        ("The system must show the last clean restore point", "functional", [r"last", r"clean|good", r"point|version|state|copy"]),
        ("A report must be produced after every serious incident", "functional", [r"report", r"after", r"incident"]),
        ("The system must lose no more than one hour of data", "performance", [r"data", r"hour"]),
        ("Users must be told when a service is running again", "functional", [r"user|staff|customer", r"tell|told|notif|know|messag", r"again|back|restor"])],
}

# Makes sure every planted requirement is really said by the client
def check_requirements(turns, wanted, rng):
    """Keep a tag only if a client turn really states it; otherwise insert the requirement ourselves."""
    for rid, (text, kind, patterns) in wanted:
        # ok becomes True when a client turn really says the requirement
        ok = False
        for t in turns:
            if rid not in t["tags"]:
                continue
            if not ok and t["speaker"].startswith("Client") and all(re.search(x, t["text"], re.I) for x in patterns):
                ok = True
            else:
                t["tags"].remove(rid)
        # If it is missing, ask the model to add it. If that fails, insert a plain sentence
        if not ok and not ask_for_requirement(turns, rid, text, patterns, rng):
            add_exchange(turns, "Is there anything specific the product has to do on that point?",
                         f"Yes, one thing. {text}.", rid, rng)
            next(t for t in turns if rid in t["tags"])["source"] = "inserted"

# Asks the model to write one natural question and answer for a missing requirement
def ask_for_requirement(turns, rid, text, patterns, rng):
    """Let the model word a missing requirement naturally, as one question and one answer."""
    # Find the places that come right after a client turn
    spots = [n + 1 for n, t in enumerate(turns) if t["speaker"].startswith("Client")]
    at = rng.choice(spots) if spots else len(turns)
    context = "\n".join(f'{t["speaker"]}: {t["text"]}' for t in turns[max(0, at - 4):at])
    prompt = f"""This is part of an interview between a software manager and a client:
{context}

Write exactly two new lines that continue it naturally:
Software_Manager_01: a short question that leads on from the last line, without giving away the answer
Client_Security_01: an answer in casual spoken English that clearly states this requirement, keeping any numbers: {text}
Do not copy the requirement word for word. No other lines."""
    # Try up to 3 times
    for attempt in range(3):
        pair = parse(ask(prompt), ["Software_Manager_01", "Client_Security_01"])[:2]
        if ([t["speaker"] for t in pair] == ["Software_Manager_01", "Client_Security_01"]
                and all(re.search(x, pair[1]["text"], re.I) for x in patterns)
                and text.lower() not in pair[1]["text"].lower()):
            pair[0]["tags"], pair[1]["tags"] = [], [rid]
            pair[1]["source"] = "followup"
            turns[at:at] = pair
            return True
    return False

# Decides the length, the speakers and the planted items for interview number i
def plan(i):
    """Decide length, participants and planted errors for interview i (0 to 19)."""
    # Fixed seed: the same interview number always gives the same plan
    rng = random.Random(i)
    # The target length repeats: 3000, 6000, 6000, 8900 words
    words = [3000, 6000, 6000, 8900][i % 4]
    people = ["Software_Manager_01", "Client_Security_01"]
    # Some interviews get a second client (operations)
    if (i // 4) % 2 == 1 or i >= 16:
        people.append("Client_Ops_01")
    names = list(SECTIONS)
    plants = {n: [] for n in names}
    # Pick two different topics: one for each half of the contradiction
    first, second = sorted(rng.sample(range(6), 2))
    pair = rng.choice(CONTRADICTIONS)
    plants[names[first]].append(("C1a", "contradiction_first", pair[0]))
    plants[names[second]].append(("C1b", "contradiction_second", pair[1]))
    # Pick 2 biases
    for n, (label, desc) in enumerate(rng.sample(list(BIASES.items()), 2), 1):
        plants[rng.choice(names)].append((f"B{n}", label, desc))
    # Pick 2 interviewer mistakes
    for n, (label, desc) in enumerate(rng.sample(list(MISTAKES.items()), 2), 1):
        plants[rng.choice(names)].append((f"M{n}", label, desc))
    # Pick 2 requirements for each topic (12 in total)
    number = 0
    for name in names:
        for req in rng.sample(REQUIREMENTS[name], PER_SECTION):
            number += 1
            plants[name].append((f"R{number}", "requirement", req))
    return words, people, plants

# Sends one prompt to the model and returns its answer as text
def ask(prompt):
    body = {"model": MODEL, "stream": False, "think": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"num_ctx": 16384, "num_predict": 4096, "temperature": 0.8}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["message"]["content"]

# Turns the model's text into a list of turns (speaker, text, tags)
def parse(text, people):
    """Keep only 'Speaker: text' lines; pull [[ID]] tags out so the detector never sees them."""
    turns = []
    for line in text.splitlines():
        m = re.match(r"\W*(" + "|".join(people) + r")\W*:\s*(.+)", line.strip())
        if m:
            said = m.group(2)
            tags = re.findall(r"\[\[(\w+)\]\]", said)
            turns.append({"speaker": m.group(1), "text": re.sub(r"\s*\[\[\w+\]\]", "", said).strip(), "tags": tags})
    return turns

# True if a turn is almost the same as a turn we already have
def is_repeat(text, seen):
    low = text.lower()
    return len(low.split()) > 6 and any(difflib.SequenceMatcher(None, low, old).ratio() > 0.85 for old in seen)

# Builds one full interview and saves it together with its answer key
def make(i, words=None):
    planned, people, plants = plan(i)
    words = words or planned
    # How many words to ask for in each topic
    per_section = int(words * 1.35) // len(SECTIONS)
    turns = []
    # Write the interview one topic at a time
    for name, topics in SECTIONS.items():
        # Tell the model which biases and mistakes to include in this topic
        wanted = "\n".join(f"- {d}. End that exact turn with [[{pid}]]" for pid, _, d in plants[name] if pid[0] in "BM") or "- none"
        # Show the model the last 8 turns so the story continues
        context = "\n".join(f'{t["speaker"]}: {t["text"]}' for t in turns[-8:]) or "(this is the opening, start with short introductions)"
        # The instructions we send to the model
        prompt = f"""You are writing a requirements elicitation interview between a software company and its client about a cybersecurity product.
Speakers (use these exact labels): {", ".join(people)}

The interview so far ended like this. It is already written, so do NOT copy or repeat any of it:
{context}

Now write ONLY the next part, about the new topic "{name}": {topics}.
Every question and answer must be new and about {name}.
Length: about {per_section} words, about {max(4, per_section // 60)} turns.
Style: natural spoken English with hesitations, follow-ups and side remarks. No headings, no narration.
Format: one turn per line, as Label: text
You MUST include each of these, without naming the behaviour. Express it in your own words, never copy the wording below.
Do not discuss how many people have admin rights, where data copies are stored, how often backups are restored, or personal devices:
{wanted}"""
        # Add the requirements this topic must contain
        reqs = [(pid, d) for pid, _, d in plants[name] if pid.startswith("R")]
        needs = "\n".join(f"- {d[0]}. End the client's turn that says it with [[{pid}]]" for pid, d in reqs)
        prompt += f"\nA client must also state each of these requirements, in their own natural words, keeping any numbers:\n{needs}\nThe client must not state any other firm requirement. Opinions, worries and descriptions of current practice are fine."
        # The tags we expect to get back in the model's answer
        ids = {pid for pid, _, _ in plants[name] if pid[0] in "BMR"}
        # Keep the best answer out of up to 3 attempts
        best, best_score = [], None
        # Try up to 3 times
        for attempt in range(3):
            seen = [t["text"].lower() for t in turns]
            new = []
            for t in parse(ask(prompt), people):
                if not is_repeat(t["text"], seen):
                    new.append(t)
                    seen.append(t["text"].lower())
            got = ids & {tag for t in new for tag in t["tags"]}
            score = (len(got), sum(len(t["text"].split()) for t in new))
            if best_score is None or score > best_score:
                best, best_score = new, score
            if got == ids and score[1] >= 0.6 * words / len(SECTIONS):
                break
        # drop a question left unanswered at the end of a section
        if best and best[-1]["speaker"].startswith("Software") and best[-1]["text"].endswith("?") and not best[-1]["tags"]:
            best.pop()
        # Insert the two contradiction parts ourselves, so they are always correct
        for pid, _, exchange in plants[name]:
            if pid.startswith("C"):
                add_exchange(best, *exchange, pid, random.Random(f"{i}-{pid}"))
        # ignore requirement tags the model copied from another topic, or wrote twice
        own = {pid for pid, _ in reqs}
        for t in best:
            t["tags"] = [x for x in dict.fromkeys(t["tags"]) if not x.startswith("R") or x in own]
        # Check that the requirements are really said
        check_requirements(best, reqs, random.Random(f"{i}-{name}"))
        for t in best:
            t["section"] = name
        turns += best

    # Now build the answer key: each requirement and each label with its turn number
    wanted = {pid: d for sec in plants.values() for pid, _, d in sec if pid.startswith("R")}
    requirements = []
    labels, found = [], set()
    for n, t in enumerate(turns):
        t["turn"] = n
        source = t.pop("source", "model")
        for pid in t.pop("tags"):
            if pid in wanted:
                requirements.append({"id": pid, "text": wanted[pid][0], "type": wanted[pid][1], "speaker": t["speaker"],
                                     "turn": n, "quote": t["text"], "source": source})
            for sec in plants.values():
                for p, label, _ in sec:
                    if p == pid and p not in found and p not in wanted:
                        found.add(p)
                        labels.append({"id": p, "type": label, "turn": n})
    missing = [p for sec in plants.values() for p, _, _ in sec if p[0] != "R" and p not in found]
    # Save the interview and its answer key as two JSON files
    OUT.mkdir(exist_ok=True)
    stem = f"interview_{i + 1:02d}"
    (OUT / f"{stem}.json").write_text(json.dumps(turns, indent=2), encoding="utf-8")
    (OUT / f"{stem}_labels.json").write_text(json.dumps({"labels": labels, "requirements": requirements, "missing": missing}, indent=2), encoding="utf-8")
    # Print one short summary line for this interview
    count = sum(len(t["text"].split()) for t in turns)
    print(f"{stem}: {count} words (target {words}), {len(turns)} turns, missing plants: {missing or 'none'}, requirements: {len(requirements)} ({sum(r['source'] == 'inserted' for r in requirements)} inserted)")

# Run from the command line: --test makes one short interview, otherwise all 20
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    if ap.parse_args().test:
        make(0, words=1200)
    else:
        for i in range(20):
            make(i)