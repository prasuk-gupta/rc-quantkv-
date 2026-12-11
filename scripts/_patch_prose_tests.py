"""Exempt the prose control from the structured-format invariants.

prose is deliberately not a structured format: it has no machine parser and
no KEY role, which is the whole point of the control. Rather than weaken the
shared assertions for every format, this narrows their parametrize lists to
the parseable formats and adds test_prose_invariants, which asserts what
prose must satisfy instead.

Idempotent.  python scripts/_patch_prose_tests.py
"""
import io
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(HERE, "tests", "test_formats.py")

DEFS = '''ALL_RECORD_FORMATS = list(RECORD_FORMATS)

# Review 3, item 3. prose is an unstructured control: no machine parser and
# no KEY role, by construction. The shared round-trip and KEY-content
# invariants do not apply to it, so they run over the parseable formats and
# test_prose_invariants below asserts what prose must satisfy instead.
UNSTRUCTURED_FORMATS = {"prose"}
PARSED_RECORD_FORMATS = [f for f in ALL_RECORD_FORMATS
                         if f not in UNSTRUCTURED_FORMATS]
'''

PROSE_TEST = '''

# --------------------------------------------------------------------------- #
# The unstructured control (Review 3, item 3)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", SEEDS)
def test_prose_invariants(seed):
    """What prose must satisfy in place of the structured invariants.

    It is exempt from the parser round-trip and from the KEY-content check,
    so the properties the control actually depends on are asserted here: full
    character coverage, no KEY role at all, every field name and value
    carried as VALUE, delimiters confined to sentence punctuation, and a
    unique needle answer.
    """
    d = doc("prose", seed, needle=True)

    # Full coverage, same as every other format.
    assert len(d.rt.roles) == len(d.rt.text)

    # No KEY role anywhere. This is what gives the control key density 0.000
    # and removes the alpha_KEY = 0 confound.
    assert KEY not in set(d.rt.roles)
    assert runs(d.rt, KEY) == []

    # Both remaining roles are present.
    assert {DELIMITER, VALUE} <= set(d.rt.roles)

    # Field names and values are both carried as VALUE, so the text reads as
    # prose rather than as labelled pairs.
    vals = runs(d.rt, VALUE)
    cols = [c for c in d.records[0] if c != "id"]
    for col in cols:
        assert col in vals, col

    # Delimiters are only sentence punctuation and whitespace -- no markup.
    delim_chars = {ch for ch, r in zip(d.rt.text, d.rt.roles)
                   if r == DELIMITER}
    assert delim_chars <= set(". \\t\\n"), delim_chars

    # The needle is still unique and answerable.
    assert d.rt.text.count(d.needle["answer"]) == 1
'''


def main():
    s = io.open(P, encoding="utf8").read()
    if "UNSTRUCTURED_FORMATS" in s:
        print("already patched; nothing to do")
        return 0

    old = "ALL_RECORD_FORMATS = list(RECORD_FORMATS)\n"
    if old not in s:
        sys.stderr.write("definition anchor not found\n")
        return 1
    s = s.replace(old, DEFS, 1)

    # Narrow the three structured-only tests to the parseable formats.
    for fn in ("def test_parses_with_real_parser_to_intended_records(",
               "def test_needle_documents_also_round_trip(",
               "def test_key_and_value_runs_match_content("):
        i = s.index(fn)
        # Walk back over the WHOLE stacked decorator block, not just the
        # nearest decorator: these tests carry two parametrize lines and the
        # fmt one is the outer of the pair.
        lines = s[:i].split(chr(10))
        k = len(lines) - 1
        while k > 0 and (lines[k - 1].startswith("@") or not lines[k - 1].strip()):
            if not lines[k - 1].strip():
                break
            k -= 1
        start = len(chr(10).join(lines[:k])) + 1
        head = s[start:i]
        new_head = head.replace('"fmt", ALL_RECORD_FORMATS',
                                '"fmt", PARSED_RECORD_FORMATS')
        if new_head == head:
            sys.stderr.write("could not narrow " + fn + "\n")
            return 1
        s = s[:start] + new_head + s[i:]

    # The all-roles test must stay on every format but allow prose's missing
    # KEY, so assert coverage always and the full role set only when the
    # format has a KEY role.
    old_roles = ("    assert len(d.rt.roles) == len(d.rt.text)\n"
                 "    assert set(d.rt.roles) == {DELIMITER, KEY, VALUE}\n")
    if old_roles not in s:
        sys.stderr.write("roles assertion not found\n")
        return 1
    new_roles = ("    assert len(d.rt.roles) == len(d.rt.text)\n"
                 "    if fmt in UNSTRUCTURED_FORMATS:\n"
                 "        # prose has no KEY role by construction; see\n"
                 "        # test_prose_invariants for what it must satisfy.\n"
                 "        assert set(d.rt.roles) == {DELIMITER, VALUE}\n"
                 "    else:\n"
                 "        assert set(d.rt.roles) == {DELIMITER, KEY, VALUE}\n")
    s = s.replace(old_roles, new_roles, 1)

    # grow_to_token_length keeps its length and needle assertions for prose,
    # but cannot parse it.
    old_grow = '        if fmt != "json_nested":\n'
    if old_grow in s:
        s = s.replace(
            old_grow,
            '        if fmt != "json_nested" and fmt not in UNSTRUCTURED_FORMATS:\n',
            1)

    s = s.rstrip("\n") + "\n" + PROSE_TEST
    io.open(P, "w", encoding="utf8").write(s)
    print("patched: prose exempted from structured invariants, "
          "test_prose_invariants added")
    return 0


if __name__ == "__main__":
    sys.exit(main())
