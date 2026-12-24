"""A settings file of KiteUtils.jl and a structure document as the files this library reads.

    symawe-convert-settings <settings.yaml> <structure.yml> <new_settings.yml> \
        <new_structure.yml> [<depower tape> <length at 0 %> <length at 100 %>]

or `python -m symawe_casadi.convert_settings` with the same arguments.

What the settings say of the structure goes into it, where it does not say so itself: the
kite's mass, spread over the points of a wing that has no mass of its own; the drag coefficient
and damping of its lines; the drum and drive of its winches; the polar of a wing of flat
plates. The depower needs the lengths [m] of the segment that sets it. All that was moved or
dropped is told.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

from .documents import definition, load, rows, table, with_metadata, write

WINCH = {"drum_radius": "drum_radius", "gear_ratio": "gear_ratio",
         "inertia_total": "inertia_total", "f_coulomb": "coulomb_friction",
         "c_vf": "viscous_coefficient"}
POLAR = {"alpha_cl": "alpha_cl", "cl_list": "cl", "alpha_cd": "alpha_cd", "cd_list": "cd"}


def wind_vector(environment):
    """The wind that KiteUtils.jl takes from the settings, east, north and up [m/s]."""
    if environment.get("use_wind_vec") or "v_wind" not in environment:
        return environment.get("wind_vec", [0.0, 0.0, 0.0])
    towards = np.radians(environment.get("upwind_dir", -90.0)) + np.pi
    rise = np.radians(environment.get("upwind_elevation", 0.0))
    wind = environment["v_wind"] * np.array([np.cos(rise) * np.sin(towards),
                                             np.cos(rise) * np.cos(towards), -np.sin(rise)])
    return (np.round(wind, 12) + 0.0).tolist()


class Structure:
    """A structure document that takes values for the cells it leaves empty."""

    def __init__(self, document):
        self.document = document
        self.blocks = {block: rows(document, block)
                       for block in definition("structure_columns")["columns"]
                       if block in document}
        self.changed = set()

    def fill(self, block, header, value, among=lambda row: True):
        """Give `value` to the rows `among` those of the `block` without one; whether any took
        it."""
        lacking = [row for row in self.blocks.get(block, ())
                   if row.get(header) is None and among(row)]
        for row in lacking:
            row[header] = value
        if lacking:
            self.changed.add(block)
        return bool(lacking)

    def result(self):
        changed = {block: table(block, self.blocks[block]) for block in self.changed}
        for block, new in changed.items():
            old = dict(zip(self.document[block]["headers"], self.document[block]["units"]))
            new["units"] = [old.get(header, unit)
                            for header, unit in zip(new["headers"], new["units"])]
        return with_metadata({**self.document, **changed})


def mass_shares(blocks, wing, mass):
    """The share [kg] of a kite's `mass` that each point of the frame of a `wing` takes, as
    KiteGeometry.jl's `wing_mass_shares` has it: equal ones, or none where the wing has a mass
    of its own, which a wing of points has in the points of its stations and in the bodies that
    those ride or that tubes join to them, a rigid one in its body and the points of its frame."""
    points = {row["name"]: row for row in blocks["points"]}
    bodies = {row["name"]: row for row in blocks.get("bodies", ())}
    tubes = {row["name"]: row["bodies"] for row in blocks.get("tubes", ())}
    stations = [row for row in blocks.get("spanwise_stations", ()) if row["wing"] == wing["name"]]
    on_stations = [name for row in stations for name in row["points"]]
    body = wing.get("body")
    frame = list(dict.fromkeys(on_stations + [name for name, row in points.items()
                                              if body is not None and row.get("body") == body]))
    if wing.get("dynamics_type") == "PARTICLE_DYNAMICS":
        of_wings = {row.get("body") for row in blocks["wings"]}
        carried = {name for row in stations for name in row.get("flap_bodies") or ()}
        for point in (points[name] for name in on_stations or frame):
            carried |= {point.get("body"), *tubes.get(point.get("tube"), ())}
        carried -= of_wings | {None}
        while joined := {name for pair in tubes.values() if carried & set(pair)
                         for name in pair} - carried - of_wings:
            carried |= joined
        heavy = [points[name] for name in on_stations or frame] + [bodies[b] for b in carried]
    else:
        heavy = [points[name] for name in frame] + ([bodies[body]] if body is not None else [])
    if not frame or mass <= 0 or any(row.get("extra_mass") for row in heavy):
        return {}
    return {name: mass / len(frame) for name in frame}


def move(settings, structure):
    """Put what `settings` say of the structure into it; what became of each key of them."""
    told = {}

    def fill(section, key, block, header, value, **among):
        took = structure.fill(block, header, value, **among)
        told[section, key] = f"to the column {header} of {block}" if took else \
            f"dropped, since the structure has it in the column {header} of {block}"

    kite, tether = settings.get("kite", {}), settings.get("tether", {})
    if "mass" in kite:
        shares = [mass_shares(structure.blocks, wing, kite["mass"])
                  for wing in structure.blocks.get("wings", ())]
        for row in structure.blocks["points"]:
            for share in shares:
                row["extra_mass"] = share.get(row["name"], row.get("extra_mass"))
        if any(shares):
            structure.changed.add("points")
        told["kite", "mass"] = "to the column extra_mass of the wing's points" if any(shares) \
            else "dropped, since the structure has its masses"
    if "cd_tether" in tether:
        fill("tether", "cd_tether", "segments", "drag_coeff", tether["cd_tether"])
    if "rel_damping" in tether:
        fill("tether", "rel_damping", "segments", "damping_per_stiffness", tether["rel_damping"],
             among=lambda row: row.get("unit_damping") is None)
    for key, header in WINCH.items():
        if key in settings.get("winch", {}):
            fill("winch", key, "winches", header, settings["winch"][key])
    if set(POLAR) <= set(kite):
        polar = {name: kite[key] for key, name in POLAR.items()}
        took = structure.fill("wings", "plate_polar", polar, lambda row: "plate" in
                              str(row.get("aero_mode", "")).lower())
        for key in POLAR:
            told["kite", key] = "to the column plate_polar of wings" if took else \
                "dropped, since the wing is not one of flat plates"
    return told


def start(initial, structure, tape):
    """The `initial` settings of the values that are of use for the structure, and what became of
    the others."""
    n_winches, kept, told = len(structure.blocks.get("winches", ())), {}, {}
    for key, count in (("l_tethers", n_winches), ("elevations", 1), ("v_reel_outs", n_winches)):
        if initial.get(key) and count and n_winches:
            kept[key] = [float(value) for value in initial[key][:count]]
    if any(length <= 0 for length in kept.get("l_tethers", ())):
        told["initial", "l_tethers"] = "dropped, since a length is 0"
        del kept["l_tethers"]
    if tape:
        name, *lengths = tape
        if not structure.fill("segments", "depower_lengths", [float(one) for one in lengths],
                              lambda row: row["name"] == name):
            raise ValueError(f"the structure has no segment {name} without depower_lengths")
    if initial.get("depowers"):
        if any(row.get("depower_lengths") for row in structure.blocks["segments"]):
            kept["depowers"] = [float(initial["depowers"][0])]
        else:
            told["initial", "depowers"] = "dropped, since no segment has depower_lengths"
    return kept, told


def convert(settings, document, tape=()):
    """The settings and the structure document that this library reads, from those of
    KiteUtils.jl, and what became of each key that the new settings do not have."""
    schema, structure = definition("settings_schema"), Structure(document)
    told = move(settings, structure)
    initial, dropped = start(settings.get("initial") or {}, structure, tape)
    told |= dropped
    new = {}
    for section, rule in schema["properties"].items():
        given = settings.get(section) or {}
        if section == "initial":
            given = {**given, **initial}
        if section == "environment":
            # KiteUtils.jl takes 0 degC where the settings give no temperature
            given = {"temp_ref": 0.0, **given, "wind_vec": wind_vector(given)}
        new[section] = {key: value for key, value in given.items()
                        if key in rule["properties"] and (section, key) not in told
                        and (section != "initial" or key in initial)}
    for section, given in settings.items():
        rule = schema["properties"].get(section, {})
        moved = rule.get("movedKeys") or schema["movedKeys"].get(section, "is not known")
        for key in given or ():
            if key not in new.get(section, ()):
                why = moved if isinstance(moved, str) else moved.get(key, "is not known")
                told.setdefault((section, key), why)
    return {section: values for section, values in new.items() if values}, structure.result(), \
        told


def main(settings, structure, new_settings, new_structure, *tape):
    """Write the two files this library reads from those of KiteUtils.jl, and print what became
    of each key that was moved or dropped."""
    new, document, told = convert(*(load(Path(path).read_text())
                                    for path in (settings, structure)), tape)
    Path(new_settings).write_text(yaml.safe_dump(new, sort_keys=False))
    write(new_structure, document)
    for (section, key), what in told.items():
        print(f"{section} {key}: {what}")


def run():
    """What the command `symawe-convert-settings` does with its arguments."""
    if not 4 <= len(sys.argv) - 1 <= 7 or len(sys.argv) - 1 in (5, 6):
        sys.exit(__doc__)
    main(*sys.argv[1:])


if __name__ == "__main__":
    run()
