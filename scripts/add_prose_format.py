"""Add the `prose` format to src/probe/formats.py (reviewer round 3, item 3).

Idempotent: running it twice changes nothing.
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(HERE, "src", "probe", "formats.py")

RENDERER = '''

# --------------------------------------------------------------------------- #
# The near-zero-structure prose control (reviewer round 3, item 3)
# --------------------------------------------------------------------------- #
#
# sentence_kv is NOT this control. It emits a literal "Record" connector once
# per row, separates fields with a fixed ", ... and ..." scaffold, and labels
# every field name KEY -- verbatim and repeated in every record. That is
# structured text in sentence clothing, and it measures 0.150 delimiter
# density, which Section IV-F reports honestly as a low-density STRUCTURED
# control rather than as prose.
#
# Three things differ here, all fixed before any measurement:
#   * no per-record connector token; sentence frames rotate
#   * no fixed separator scaffold; the frames carry their own connectives
#   * field words are VALUE, not KEY
#
# Field words stay verbatim because the question asks for a named field, and
# an unanswerable control could not distinguish "no gain because the mechanism
# is absent" from "no gain because nothing was readable". Labelling them VALUE
# is the same argument Mapping D makes for Retrieve.KV in Section IV-G: a word
# that carries meaning is content, not a delimiter. So DELIMITER here is
# whitespace and sentence punctuation only, and prose carries no KEY tokens.

_PROSE_FRAMES: tuple[tuple[str, str], ...] = (
    ("The entry known as", "records a"),
    ("For the item labelled", "shows a"),
    ("Looking at", "we find a"),
    ("The file for", "notes a"),
    ("Under", "the reported"),
)

_PROSE_JOINS: tuple[str, ...] = (
    "It also lists a", "Alongside this sits a", "The same entry gives a",
    "Recorded with it is a", "It further notes a",
)


def render_prose(records: list[dict]) -> RoleText:
    """Flowing prose: the near-zero-structure control.

    Only whitespace and sentence punctuation are DELIMITER; every word is
    VALUE, so no KEY tokens exist. See the notes above for why.
    """
    cols = [c for c in _columns(records) if c != "id"]
    rt = RoleText()
    for i, rec in enumerate(records):
        opener, verb = _PROSE_FRAMES[i % len(_PROSE_FRAMES)]
        rt.add(opener, VALUE)
        rt.add(" ", DELIMITER)
        rt.add(text_scalar(rec["id"]), VALUE)
        rt.add(" ", DELIMITER)
        for j, name in enumerate(cols):
            if j:
                rt.add(".", DELIMITER)
                rt.add(" ", DELIMITER)
                rt.add(_PROSE_JOINS[(i + j) % len(_PROSE_JOINS)], VALUE)
            else:
                rt.add(verb, VALUE)
            rt.add(" ", DELIMITER)
            rt.add(name, VALUE)
            rt.add(" ", DELIMITER)
            rt.add("of", VALUE)
            rt.add(" ", DELIMITER)
            rt.add(text_scalar(rec[name]), VALUE)
        rt.add(".", DELIMITER)
        rt.add(" ", DELIMITER)
    rt.validate()
    return rt
'''


def main():
    s = io.open(TARGET, encoding="utf8").read()
    if "def render_prose(" in s:
        print("already present; nothing to do")
        return 0

    anchor = '\nRECORD_FORMATS: dict[str, Callable[[list[dict]], RoleText]] = {'
    if anchor not in s:
        raise SystemExit("RECORD_FORMATS anchor not found")
    s = s.replace(anchor, RENDERER + anchor, 1)

    old = '    "sentence_kv": render_sentence_kv,\n}'
    new = '    "sentence_kv": render_sentence_kv,\n    "prose": render_prose,\n}'
    if old not in s:
        raise SystemExit("RECORD_FORMATS entry anchor not found")
    s = s.replace(old, new, 1)

    old2 = '    "sentence_kv": ".," + _WS,\n}'
    new2 = ('    "sentence_kv": ".," + _WS,\n'
            '    # Genuine prose: a full stop and whitespace, nothing else.\n'
            '    "prose": "." + _WS,\n}')
    if old2 not in s:
        raise SystemExit("STRUCTURAL_CHARS anchor not found")
    s = s.replace(old2, new2, 1)

    io.open(TARGET, "w", encoding="utf8").write(s)
    print("added render_prose + registry entries to", TARGET)
    return 0


if __name__ == "__main__":
    sys.exit(main())
