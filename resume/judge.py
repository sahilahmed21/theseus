"""Verdict of one kill and resume trial, from the sample ids the training code logged.

Standard library only: nothing here shares code with the tool under test.
"""
import re

CHANGE = re.compile(r"batch|worker|world.?size|replica|accumul|changing B\b", re.I)
# a line is a warning when Python printed it with a "file.py:12:" prefix, or it says so itself
MARK = re.compile(r"warn|mismatch|do(es)? not match|differ|fast.?forward", re.I)
# and it is about the resume or the change, not advice about speed or a deprecation
ABOUT = re.compile(r"resum|mismatch|do(es)? not match|differ|fast.?forward|batch.?size|trainer_state", re.I)
WHERE = re.compile(r"^\S+:\d+:\s*(\w*Warning:\s*)?")
PATH = re.compile(r"(?<![\w.])/[^\s'\"`]+")


def verdict(n, k, victim_rows, resumed_rows, returncode, stderr, control_state=None, state=None):
    """n is a sample count or the set of ids one epoch holds; the victim was killed after checkpoint step k."""
    raw = [x.strip() for x in stderr.splitlines() if x.strip()]
    lines = [PATH.sub("<path>", WHERE.sub("", x)) for x in raw]  # a file path says nothing about the topic
    warnings = sorted({y[:300] for x, y in zip(raw, lines) if (WHERE.match(x) or MARK.search(y)) and ABOUT.search(y)})
    seen = [i for row in victim_rows if row["step"] <= k for i in row["ids"]]
    seen += [i for row in resumed_rows for i in row["ids"]]
    expected = set(range(n)) if isinstance(n, int) else n
    lost, repeated = len(expected - set(seen)), len(seen) - len(set(seen))
    if returncode != 0:
        name = "refuses" if lines and CHANGE.search(lines[-1]) else "crashes"
    elif control_state is not None:
        name = "exact" if state == control_state and not lost and not repeated else "not exact"
    elif lost or repeated:
        name = ", ".join(s for s, count in (("loses %d" % lost, lost), ("repeats %d" % repeated, repeated)) if count)
    else:
        name = "correct"
    return {"verdict": name, "lost": lost, "repeated": repeated, "of": len(expected), "warned": bool(warnings), "warnings": warnings}
