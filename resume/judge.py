"""Verdict of one kill and resume trial, from the sample ids the training code logged.

Standard library only: nothing here shares code with the tool under test.
"""
import re

CHANGE = re.compile(r"batch|worker|world.?size|replica|accumul", re.I)
TOPIC = re.compile(r"batch|worker|world|replica|accumul|resum|state|dataloader|sampler", re.I)
MARK = re.compile(r"warn|mismatch|does not match|differ", re.I)
WHERE = re.compile(r"^\S+:\d+:\s*")  # "file.py:12: " before a warning says nothing about its topic


def verdict(n, k, victim_rows, resumed_rows, returncode, stderr, control_state=None, state=None):
    """n samples; the victim was killed after checkpoint step k; rows are {"step", "rank", "ids"}."""
    lines = [WHERE.sub("", x.strip()) for x in stderr.splitlines() if x.strip()]
    warnings = sorted({x[:300] for x in lines if MARK.search(x) and TOPIC.search(x)})
    seen = [i for row in victim_rows if row["step"] <= k for i in row["ids"]]
    seen += [i for row in resumed_rows for i in row["ids"]]
    lost, repeated = n - len(set(seen)), len(seen) - len(set(seen))
    if returncode != 0:
        name = "refuses" if lines and CHANGE.search(lines[-1]) else "crashes"
    elif control_state is not None:
        name = "exact" if state == control_state and not lost and not repeated else "not exact"
    elif lost or repeated:
        name = ", ".join(s for s, count in (("loses %d" % lost, lost), ("repeats %d" % repeated, repeated)) if count)
    else:
        name = "correct"
    return {"verdict": name, "lost": lost, "repeated": repeated, "warned": bool(warnings), "warnings": warnings}
