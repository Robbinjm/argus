"""Decision-tree rules shared by Argus (server.py) and the tree builder (treebuilder/serve.py).

Pure standard library, so the builder can check trees without loading Clef or OpenCV.
The tree format is documented at the top of server.py.
"""
from __future__ import annotations

import re

QTYPES = ("noul", "choice", "score")
NUM_OPS = ("gte", "gt", "lte", "lt")
MAX_STEPS = 12  # most nodes Argus will run on one frame
ACTION_TYPES = ("snapshot", "log", "webhook", "notify")
ACTION_ID = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,63}")  # also a folder name under snapshots/
MAX_SAY = 300
RECORD_FORMATS = ("csv", "jsonl", "sqlite")
RECORD_WHEN = ("start", "start_end", "every")
# description templates: {question}, {node.question}, {@node} (that node's whole description); [optional part]
SLOT = re.compile(r"\{(@?)([A-Za-z_][A-Za-z0-9_-]*)(?:\.([A-Za-z_][A-Za-z0-9_-]*))?\}")
OPTIONAL = re.compile(r"\[([^\[\]]*)\]")


def check_question(label: str, question) -> None:
    if not isinstance(question, dict) or question.get("type") not in QTYPES:
        raise ValueError(f"{label}: type must be noul, choice, or score")
    criteria = question.get("criteria")
    if question["type"] == "choice" and not (isinstance(criteria, dict) and len(criteria) >= 2):
        raise ValueError(f"{label}: a choice needs criteria as an object of at least two options")
    if question["type"] == "score" and not (isinstance(criteria, list) and len(criteria) >= 2):
        raise ValueError(f"{label}: a score needs criteria as a list of at least two ordered levels")
    says = question.get("says")
    if says is None:
        return
    if question["type"] == "noul":
        ok, hint = isinstance(says, dict) and set(says) <= {"yes", "no"}, 'an object with "yes" and/or "no" text'
    elif question["type"] == "choice":
        ok, hint = isinstance(says, dict) and set(says) <= set(criteria), "an object of option id -> text"
    else:
        ok, hint = isinstance(says, list) and len(says) == len(criteria), "a list with one text per level"
    texts = list(says.values()) if isinstance(says, dict) else says if isinstance(says, list) else [None]
    if not ok or any(not isinstance(t, str) or len(t) > MAX_SAY for t in texts):
        raise ValueError(f'{label}: "says" must be {hint} (at most {MAX_SAY} characters each)')


def check_say(say, nid: str, nodes: dict) -> None:
    if not isinstance(say, str) or len(say) > MAX_SAY:
        raise ValueError(f'{nid}: "say" must be text of at most {MAX_SAY} characters')
    for m in SLOT.finditer(say):
        at, a, b = m.groups()
        if at:
            if b or a not in nodes:
                raise ValueError(f'{nid}: "say" uses {m.group(0)}, but there is no node "{a}"')
        elif b is None:
            if a not in (nodes[nid].get("questions") or {}):
                raise ValueError(f'{nid}: "say" uses {m.group(0)}, but {nid} has no question "{a}"')
        elif b not in ((nodes.get(a) or {}).get("questions") or {}):
            raise ValueError(f'{nid}: "say" uses {m.group(0)}, but there is no question "{a}.{b}"')


def check_action(aid, action) -> None:
    if not isinstance(aid, str) or not ACTION_ID.fullmatch(aid):
        raise ValueError(f'action "{aid}": ids use letters, numbers, _ or -, start with a letter, and are at most 64 long')
    if not isinstance(action, dict) or action.get("type") not in ACTION_TYPES:
        raise ValueError(f'action "{aid}": type must be snapshot, log, webhook, or notify')
    cooldown = action.get("cooldown_s", 30)
    if isinstance(cooldown, bool) or not isinstance(cooldown, (int, float)) or cooldown < 0:
        raise ValueError(f'action "{aid}": cooldown_s must be a number of seconds, 0 or more')
    frames = action.get("min_frames", 1)
    if isinstance(frames, bool) or not isinstance(frames, int) or not 1 <= frames <= 1000:
        raise ValueError(f'action "{aid}": min_frames must be a whole number from 1 to 1000')
    if not isinstance(action.get("once", True), bool):
        raise ValueError(f'action "{aid}": once must be true or false')
    if not isinstance(action.get("message", ""), str):
        raise ValueError(f'action "{aid}": message must be text')
    if action["type"] == "webhook" and not (isinstance(action.get("url"), str) and re.fullmatch(r"https?://\S+", action["url"])):
        raise ValueError(f'action "{aid}": a webhook needs a url starting with http:// or https://')


def check_record(record) -> None:
    """ "record": {"format": "csv" | "jsonl" | "sqlite", "outcomes": {label: {"when": ..., "min_frames": n}}}"""
    if not isinstance(record, dict):
        raise ValueError('"record" must be an object')
    if record.get("format", "csv") not in RECORD_FORMATS:
        raise ValueError('record: "format" must be csv, jsonl or sqlite')
    outcomes = record.get("outcomes", {})
    if not isinstance(outcomes, dict):
        raise ValueError('record: "outcomes" must be an object of result label -> settings')
    for label, spec in outcomes.items():
        if not isinstance(spec, dict) or spec.get("when", "start") not in RECORD_WHEN:
            raise ValueError(f'record: "{label}": "when" must be start, start_end or every')
        frames = spec.get("min_frames", 1)
        if isinstance(frames, bool) or not isinstance(frames, int) or not 1 <= frames <= 1000:
            raise ValueError(f'record: "{label}": min_frames must be a whole number from 1 to 1000')


def resolve(ref: str, nid: str, nodes: dict) -> tuple[str, str]:
    if ref in (nodes[nid].get("questions") or {}):
        return nid, ref
    owner, _, qid = ref.partition(".")
    if qid in ((nodes.get(owner) or {}).get("questions") or {}):
        return owner, qid
    raise ValueError(f'{nid}: condition refers to unknown question "{ref}"')


def check_cond(cond, nid: str, nodes: dict) -> None:
    if not isinstance(cond, dict):
        raise ValueError(f"{nid}: a condition must be an object")
    for key in ("all", "any"):
        if key in cond:
            if not isinstance(cond[key], list) or not cond[key]:
                raise ValueError(f'{nid}: "{key}" needs a non-empty list of conditions')
            for sub in cond[key]:
                check_cond(sub, nid, nodes)
            return
    if "not" in cond:
        return check_cond(cond["not"], nid, nodes)
    if not isinstance(cond.get("q"), str):
        raise ValueError(f'{nid}: a condition needs "q" (a question id), or all / any / not')
    owner, qid = resolve(cond["q"], nid, nodes)
    question = nodes[owner]["questions"][qid]
    ops = [op for op in (*NUM_OPS, "is", "in") if op in cond]
    if not ops:
        raise ValueError(f'{nid}: condition on "{cond["q"]}" needs one of gte, gt, lte, lt, is, in')
    for op in ops:
        if question["type"] == "choice":
            wanted = cond[op] if op == "in" else [cond[op]]
            if op in NUM_OPS or not isinstance(wanted, list) or any(w not in question["criteria"] for w in wanted):
                raise ValueError(f'{nid}: "{cond["q"]}" is a choice; use "is" or "in" with its option ids')
        elif op not in NUM_OPS or isinstance(cond[op], bool) or not isinstance(cond[op], (int, float)):
            raise ValueError(f'{nid}: "{cond["q"]}" is a {question["type"]}; compare it to a number with gte, gt, lte, lt')


def validate_tree(tree) -> None:
    if not isinstance(tree, dict) or not isinstance(tree.get("nodes"), dict) or not tree["nodes"]:
        raise ValueError('the tree needs a non-empty "nodes" object')
    nodes = tree["nodes"]
    actions = tree.get("actions", {})
    if not isinstance(actions, dict):
        raise ValueError('"actions" must be an object of action id -> settings')
    for aid, action in actions.items():
        check_action(aid, action)
    if "record" in tree:
        check_record(tree["record"])
    if tree.get("root") not in nodes:
        raise ValueError(f'"root" must name a node (got {tree.get("root")!r})')
    for nid, node in nodes.items():
        if not isinstance(node, dict):
            raise ValueError(f"{nid}: a node must be an object")
        for qid, question in (node.get("questions") or {}).items():
            check_question(f"{nid}.{qid}", question)
        if node.get("follow", "first") not in ("first", "all"):
            raise ValueError(f'{nid}: "follow" must be "first" or "all"')
    for nid, node in nodes.items():
        for branch in node.get("branches") or []:
            if not isinstance(branch, dict) or not ("goto" in branch or "outcome" in branch or branch.get("actions") or branch.get("say")):
                raise ValueError(f'{nid}: every branch needs "goto", "outcome", "actions" or "say"')
            if "say" in branch:
                check_say(branch["say"], nid, nodes)
            if "actions" in branch and (not isinstance(branch["actions"], list)
                                        or any(not isinstance(a, str) or a not in actions for a in branch["actions"])):
                raise ValueError(f'{nid}: a branch runs an action that is not defined under "actions"')
            if "goto" in branch and branch["goto"] not in nodes:
                raise ValueError(f'{nid}: branch goes to unknown node "{branch["goto"]}"')
            if "when" in branch:
                check_cond(branch["when"], nid, nodes)
    labels = {b.get("outcome") for n in nodes.values() for b in n.get("branches") or [] if isinstance(b, dict)}
    labels |= {n.get("outcome") for n in nodes.values()}
    for label in (tree.get("record") or {}).get("outcomes") or {}:
        if label not in labels:
            raise ValueError(f'record: "{label}" is not a result anywhere in the tree, so it would never be logged')


def human(text: str) -> str:
    return text.replace("_", " ").replace("-", " ")


def lower_first(text: str) -> str:
    """'Armed person' -> 'armed person', but leave 'SMG nearby' alone."""
    return text[:1].lower() + text[1:] if text[1:2].islower() or len(text) == 1 else text


def words(question: dict, qid: str, answer: dict) -> str:
    """How one answer reads in a description. Defaults: yes -> the question id, no -> nothing,
    a choice -> its option id, a score -> its nearest level. A wording of "-" means say nothing."""
    says = question.get("says")
    if answer["type"] == "noul":
        says = says or {}
        text = (says.get("yes") or human(qid)) if answer["noul"] >= 0.5 else says.get("no", "")
    elif answer["type"] == "choice":
        text = (says or {}).get(answer["choice"]) or human(str(answer["choice"]))
    else:
        levels = question["criteria"]
        i = min(len(levels) - 1, max(0, int(answer["score"] + 0.5)))
        text = says[i] if isinstance(says, list) and i < len(says) and says[i] else lower_first(str(levels[i]))
    return "" if text.strip() == "-" else text


def tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?)])", r"\1", text)
    text = re.sub(r"\(\s*\)", "", re.sub(r"\(\s+", "(", text))
    text = re.sub(r",(\s*,)+", ",", text)
    text = re.sub(r"\(\s*,\s*", "(", re.sub(r"\s*,\s*\)", ")", text))
    text = re.sub(r"\(\s*\)", "", text)
    return re.sub(r"\s+", " ", text).strip(" ,;")


def join_words(parts: list[str]) -> str:
    """a | a and b | a, b and c; phrases that already have "and" or commas are kept apart with semicolons."""
    parts = [p for p in parts if p]
    if len(parts) < 2:
        return "".join(parts)
    if any(" and " in p or "," in p for p in parts):
        return "; ".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def describe(tree: dict, steps: list[dict]) -> str:
    """One plain-language sentence for a walked frame.

    Each taken branch contributes its "say" (default: its outcome label) followed by the description
    of the node it led to; the branches taken in one node are joined with commas and "and".
    {@node} moves a node's description into another phrase instead."""
    nodes = tree["nodes"]
    visited = {s["node"]: s for s in steps}
    answers = {(s["node"], qid): a for s in steps for qid, a in (s.get("answers") or {}).items()}

    def taken(nid):
        branches = nodes[nid].get("branches") or []
        return [(i, branches[i]) for i in visited[nid].get("taken", []) if i < len(branches)]

    parent, pulled = {}, set()
    for s in steps:
        for i, b in taken(s["node"]):
            if b.get("goto") in visited and b["goto"] != tree.get("root"):
                parent.setdefault(b["goto"], (s["node"], i))
            pulled.update(m.group(2) for m in SLOT.finditer(b.get("say", "")) if m.group(1))
    cache, active = {}, set()

    def slot(m, nid):
        at, a, b = m.groups()
        if at:
            return clause(a)
        owner, qid = (nid, a) if b is None else (a, b)
        question = ((nodes.get(owner) or {}).get("questions") or {}).get(qid)
        answer = answers.get((owner, qid))
        return words(question, qid, answer) if question and answer else ""

    def render(say, nid):
        def fill(text):
            empty = False

            def one(m):
                nonlocal empty
                v = slot(m, nid)
                empty = empty or not v
                return v
            return SLOT.sub(one, text), empty

        def optional(m):  # [ ... ] only shows when every slot inside it has words
            text, empty = fill(m.group(1))
            return "" if empty else text
        if say.strip() == "-":  # explicitly says nothing
            return ""
        return tidy(fill(OPTIONAL.sub(optional, say))[0])

    def clause(nid):
        if nid not in visited or nid in active:
            return ""
        if nid not in cache:
            active.add(nid)
            parts = []
            for i, b in taken(nid):
                text = render(b["say"], nid) if "say" in b else lower_first(str(b.get("outcome", "")))
                if b.get("goto") and parent.get(b["goto"]) == (nid, i) and b["goto"] not in pulled:
                    text = tidy(f"{text} {clause(b['goto'])}")
                parts.append(text)
            if not visited[nid].get("taken") and nodes[nid].get("outcome"):  # same fallback the headline uses
                parts.append(lower_first(str(nodes[nid]["outcome"])))
            active.discard(nid)
            cache[nid] = join_words(parts)
        return cache[nid]

    sentence = clause(tree["root"])
    if not sentence:
        return ""
    sentence = sentence[0].upper() + sentence[1:]
    return sentence if sentence[-1] in ".!?" else sentence + "."


def value(answer: dict):
    return answer["choice"] if answer["type"] == "choice" else answer[answer["type"]]


def holds(cond: dict, nid: str, nodes: dict, answers: dict) -> bool:
    if "all" in cond:
        return all(holds(sub, nid, nodes, answers) for sub in cond["all"])
    if "any" in cond:
        return any(holds(sub, nid, nodes, answers) for sub in cond["any"])
    if "not" in cond:
        return not holds(cond["not"], nid, nodes, answers)
    answer = answers.get(resolve(cond["q"], nid, nodes))
    if answer is None:  # the node that asks it was not visited on this walk
        return False
    v = value(answer)
    return (("gte" not in cond or v >= cond["gte"]) and ("gt" not in cond or v > cond["gt"])
            and ("lte" not in cond or v <= cond["lte"]) and ("lt" not in cond or v < cond["lt"])
            and ("is" not in cond or v == cond["is"]) and ("in" not in cond or v in cond["in"])
            and answer.get("confidence", 1.0) >= cond.get("min_conf", 0.0))
