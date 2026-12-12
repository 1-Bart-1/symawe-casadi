"""Refining a kite system: lines split into chains of shorter segments."""

from dataclasses import replace

import numpy as np

from .system import Points, Segments, Tethers


def split_lines(system, n_parts):
    """The system with every line carrying drag and no pulley split into `n_parts` segments.

    The new points lie evenly on each line and carry only the line's own mass; each part keeps
    the line's material, so the chain is as stiff and as heavy as the line it replaces.
    """
    points, segs = system.points, system.segments
    in_pulley = np.isin(np.arange(len(segs)), system.pulleys.segments)
    split = np.flatnonzero(segs.has_drag & ~in_pulley)
    if n_parts == 1 or not len(split):
        return system
    n_new = n_parts - 1
    fraction = np.arange(1, n_parts) / n_parts
    start, end = points.pos[segs.src[split]], points.pos[segs.dst[split]]
    new_pos = (start[:, None, :] + fraction[None, :, None] * (end - start)[:, None, :])
    new_idx = len(points) + np.arange(len(split) * n_new).reshape(len(split), n_new)
    zeros = np.zeros(new_idx.size)
    new_points = Points(
        names=points.names + [f"{segs.names[k]}_point_{i}" for k in split
                              for i in range(1, n_parts)],
        pos=np.vstack([points.pos, new_pos.reshape(-1, 3)]),
        fixed=np.r_[points.fixed, np.zeros(new_idx.size, bool)],
        extra_mass=np.r_[points.extra_mass, zeros], area=np.r_[points.area, zeros],
        drag_coeff=np.r_[points.drag_coeff, zeros],
        damping_b=np.vstack([points.damping_b, np.zeros((new_idx.size, 3))]),
        body=np.r_[points.body, -np.ones(new_idx.size, int)],
        tube=np.r_[points.tube, -np.ones(new_idx.size, int)])

    chain = np.hstack([segs.src[split, None], new_idx, segs.dst[split, None]])
    kept = np.setdiff1d(np.arange(len(segs)), split)
    order = np.r_[kept, np.repeat(split, n_parts)]
    part_of = lambda values: values[order]
    new_segments = Segments(
        names=[segs.names[k] for k in kept] + [f"{segs.names[k]}_{i}" for k in split
                                               for i in range(1, n_parts + 1)],
        src=np.r_[segs.src[kept], chain[:, :-1].ravel()],
        dst=np.r_[segs.dst[kept], chain[:, 1:].ravel()],
        rest_length=np.r_[segs.rest_length[kept], np.repeat(segs.rest_length[split] / n_parts,
                                                             n_parts)],
        diameter=part_of(segs.diameter), density=part_of(segs.density),
        unit_stiffness=part_of(segs.unit_stiffness), unit_damping=part_of(segs.unit_damping),
        compression_frac=part_of(segs.compression_frac),
        compression_damping_frac=part_of(segs.compression_damping_frac),
        has_drag=part_of(segs.has_drag))

    new_index = np.empty(len(segs), int)
    new_index[kept] = np.arange(len(kept))
    first_part = len(kept) + n_parts * np.arange(len(split))
    parts = {k: list(range(f, f + n_parts)) for k, f in zip(split, first_part)}
    tether_members = [sum((parts.get(k, [new_index[k]]) for k in members), [])
                      for members in system.tethers.segments]
    pulleys = replace(system.pulleys, segments=new_index[system.pulleys.segments])
    return replace(system, points=new_points, segments=new_segments, pulleys=pulleys,
                   tethers=Tethers(segments=tether_members, length=system.tethers.length))


def split_tubes(system, n_parts):
    """The system with every tube split into `n_parts` elements of equal length.

    The new bodies lie evenly on each tube's chord, turned as its first body. Each takes
    1/n_parts of the mean mass of the tube's end bodies, with the inertia of a thin rod of
    its share of the tube; the elements keep the tube's rigidities, and their Rayleigh damping
    shrinks with 1/n_parts^2, which keeps the damping ratio of an element's bending mode.
    Points riding a tube ride the element they lie on.
    """
    bodies, tubes, points = system.bodies, system.tubes, system.points
    if n_parts == 1 or not len(tubes):
        return system
    n_new = n_parts - 1
    a, b = tubes.body_a, tubes.body_b
    fraction = np.arange(1, n_parts) / n_parts
    chord = bodies.pos[b] - bodies.pos[a]
    new_pos = bodies.pos[a][:, None, :] + fraction[None, :, None] * chord[:, None, :]
    mass = 0.5 * (bodies.mass[a] + bodies.mass[b]) / n_parts
    length = np.linalg.norm(chord, axis=1) / n_parts
    inertia = mass * length**2 / 12
    new_body = len(bodies) + np.arange(len(tubes) * n_new).reshape(len(tubes), n_new)
    repeat = lambda values: np.repeat(values, n_new, axis=0)
    new_bodies = replace(
        bodies, names=bodies.names + [f"{t}_body_{i}" for t in tubes.names
                                      for i in range(1, n_parts)],
        pos=np.vstack([bodies.pos, new_pos.reshape(-1, 3)]),
        quat=np.vstack([bodies.quat, repeat(bodies.quat[a])]),
        mass=np.r_[bodies.mass, repeat(mass)],
        inertia=np.vstack([bodies.inertia, np.tile(repeat(inertia)[:, None], (1, 3))]),
        fixed=np.r_[bodies.fixed, np.zeros(new_body.size, bool)])

    ends = np.hstack([a[:, None], new_body, b[:, None]])
    part = lambda values: np.repeat(values, n_parts)
    new_tubes = replace(
        tubes, names=[f"{t}_{i}" for t in tubes.names for i in range(1, n_parts + 1)],
        body_a=ends[:, :-1].ravel(), body_b=ends[:, 1:].ravel(),
        axial_stiffness=part(tubes.axial_stiffness), shear_stiffness=part(tubes.shear_stiffness),
        torsion_stiffness=part(tubes.torsion_stiffness),
        bending_stiffness=part(tubes.bending_stiffness), shear_coeff=part(tubes.shear_coeff),
        damping=part(tubes.damping) / n_parts**2)

    riding = np.flatnonzero(points.tube >= 0)
    tube = points.tube[riding]
    along = np.einsum("ij,ij->i", points.pos[riding] - bodies.pos[a[tube]], chord[tube])
    element = np.clip((along / np.sum(chord[tube]**2, axis=1) * n_parts).astype(int), 0,
                      n_parts - 1)
    new_tube = points.tube.copy()
    new_tube[riding] = tube * n_parts + element
    return replace(system, bodies=new_bodies, tubes=new_tubes,
                   points=replace(points, tube=new_tube))
