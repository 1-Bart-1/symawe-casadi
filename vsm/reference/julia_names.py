"""The exports of VortexStepMethod.jl 6.3.1, with the keywords of its functions and the fields
of its types, read from its source.

    python vsm/reference/julia_names.py <src of VortexStepMethod.jl> <its ext>

Writes test/data/names_6_3_1.txt, which `test/test_names.jl` holds the package to: a line per
export, the name and then its keywords or fields.
"""

import re
import sys
from pathlib import Path

NAME = r"[A-Za-z_][A-Za-z_0-9!]*"


def inside(text, start):
    """What the bracket that opens at `start` holds."""
    depth = 0
    for at in range(start, len(text)):
        depth += (text[at] in "([{") - (text[at] in ")]}")
        if depth == 0:
            return text[start + 1:at]
    return text[start + 1:]


def parts(text, separator):
    """`text` cut at the separators that are in no bracket and no string."""
    found, depth, quoted = [""], 0, False
    for letter in text:
        quoted ^= letter == '"'
        depth += (not quoted) * ((letter in "([{") - (letter in ")]}"))
        if letter == separator and depth == 0 and not quoted:
            found.append("")
        else:
            found[-1] += letter
    return found


def keywords_of(source):
    """By function, the keywords that its methods name."""
    found = {}
    for match in re.finditer(rf"(?m)^[ \t]*(function\s+)?(?:\w+\.)?({NAME})(?:{{[^}}\n]*}})?\(",
                             source):
        arguments = inside(source, match.end() - 1)
        after = source[match.end() + len(arguments):][:80]
        if not match[1] and not re.match(r"\)\s*(::[^=\n]+)?\s*(where[^=\n]*)?=(?!=)", after):
            continue
        for keyword in parts(parts(arguments, ";")[1], ",") if ";" in arguments else []:
            name = re.split("::|=", keyword)[0].strip()
            if name and not name.endswith("..."):
                found.setdefault(match[2], set()).add(name)
    return found


def fields_of(source):
    """By type, its fields."""
    found = {}
    for match in re.finditer(rf"(?m)^[ \t]*(?:[\w.@]+\s+)?(?:mutable\s+)?struct\s+({NAME})"
                             r"[^\n]*\n([\s\S]*?)^end", source):
        rows = match[2].split("\n")
        inner = next((at for at, row in enumerate(rows)
                      if re.match(r"\s*function\b|.*\)\s*(where.*)?=", row)), len(rows))
        fields = (re.match(rf"\s*(?:const\s+)?({NAME})\s*(::|=|$)", row) for row in rows[:inner])
        found[match[1]] = {field[1] for field in fields if field}
    return found


if __name__ == "__main__":
    source = "\n".join(file.read_text() for folder in sys.argv[1:]
                       for file in sorted(Path(folder).rglob("*.jl")))
    source = re.sub(r'(?m)#[^\n"]*$', "", re.sub(r'"""[\s\S]*?"""', '""', source))
    exports = {name for found in re.findall(r"(?m)^export\s+((?:[^\n,]+,\s*)*[^\n,]+)", source)
               for name in re.findall(rf"@?{NAME}", found)}
    keywords, fields = keywords_of(source), fields_of(source)
    rows = [" ".join([name, *sorted(keywords.get(name, set()) | fields.get(name, set()))])
            for name in sorted(exports)]
    target = Path(__file__).parents[1] / "test/data/names_6_3_1.txt"
    target.write_text("\n".join(rows) + "\n")
