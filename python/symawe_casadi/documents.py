"""Structure documents from rows by header, their columns and units as the library defines
them. Needs PyYAML, the extra `documents` of the package."""

import hashlib
import re
from functools import cache
from pathlib import Path

import yaml

from .library import library


class Loader(yaml.CSafeLoader):
    """Reads numbers as YAML 1.2 does, 1e-6 among them."""


Loader.add_implicit_resolver("tag:yaml.org,2002:float",
                             re.compile(r"[-+]?[0-9]+(\.[0-9]*)?[eE][-+]?[0-9]+$"),
                             list("-+0123456789"))


def load(text):
    """The document of a YAML `text`."""
    return yaml.load(text, Loader)


@cache
def definition(name):
    """The definition `name` of the documents: `structure_schema`, `structure_columns` or
    `settings_schema`."""
    return load(library.symawe_definition(name.encode()).decode())


@cache
def columns(block):
    """The units of the columns of a `block` by header, those it must start with first, and how
    many these are."""
    rule = definition("structure_schema")["properties"][block]
    leading = next(part["properties"] for part in rule["allOf"] if "properties" in part)
    units = {header["const"]: unit["const"] for header, unit in
             zip(leading["headers"]["items"], leading["units"]["items"])}
    own = definition("structure_columns")["columns"][block]
    more = {**rule.get("optionalColumns", {}), **own}
    return units | {header: column["unit"] for header, column in more.items()}, len(units)


def rows(document, block):
    """The rows of a `block` of a structure document as dictionaries by header."""
    table = document.get(block) or {"headers": [], "data": []}
    return [dict(zip(table["headers"], row)) for row in table["data"]]


def table(block, rows):
    """The `block` of a structure document with these `rows` by header."""
    units, n_leading = columns(block)
    headers = list(dict.fromkeys([*list(units)[:n_leading], *(h for row in rows for h in row)]))
    return {"headers": headers, "units": [units.get(header, "-") for header in headers],
            "data": [[row.get(header) for header in headers] for row in rows]}


def connectivity(document):
    """The text that the hash `connectivity_sha` of a structure document is of."""
    text = ""
    for ends, block, counted in (("points", "segments", "points"), ("bodies", "tubes", "bodies"),
                                 ("points", "canopy_faces", "canopy_faces")):
        number = {row["name"]: str(k) for k, row in enumerate(rows(document, ends), 1)}
        text += f"{len(rows(document, counted))};"
        for row in rows(document, block):
            text += ",".join(number.get(name, "?") for name in row[ends]) + ";"
    return text


def with_metadata(document, name="structure"):
    """The `document` with the metadata of its blocks, first."""
    given = document.get("metadata", {"name": name, "description": "", "note": ""})
    version = definition("structure_columns")["awesIO"]["version"]
    metadata = {**given, "awesIO_version": version, "schema": "structure_schema.yml",
                "n_points": len(rows(document, "points")),
                "connectivity_sha": hashlib.sha256(connectivity(document).encode()).hexdigest()}
    return {**document, "metadata": metadata}


def flow(value):
    """A value as YAML on one line."""
    text = yaml.dump(value, Dumper=yaml.CSafeDumper, default_flow_style=True, width=10**9,
                     sort_keys=False)
    return text.removesuffix("...\n").strip()


def write(path, document):
    """Write a structure document, a row to a line."""
    lines = ["metadata:", *(f"  {key}: {flow(value)}"
                            for key, value in document["metadata"].items())]
    for block, value in document.items():
        if block == "metadata":
            continue
        if not (isinstance(value, dict) and "data" in value):
            lines.append(f"{block}: {flow(value)}")
            continue
        lines += ["", f"{block}:", f"  headers: {flow(value['headers'])}",
                  f"  units: {flow(value['units'])}",
                  "  data:" if value["data"] else "  data: []",
                  *(f"    - {flow(row)}" for row in value["data"])]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
