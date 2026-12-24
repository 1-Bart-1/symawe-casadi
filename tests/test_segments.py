import numpy as np
import pytest
import yaml

from conftest import SETTINGS, system_of
from symawe_casadi import LibraryError, Model, System

G, MASS, REST_LENGTH, DAMPING = 9.81, 3.0, 2.0, 500.0
STRAIN, FORCE = [-0.05, 0.0, 0.01, 0.03], [-20.0, 0.0, 20.0, 100.0]


def hung(strain=STRAIN, force=FORCE, n_segments=1, stretch=1.0, vel=0.0):
    """A mass on a line whose force follows a law of its strain."""
    law = dict(density=0.0, strain=strain, force=force)
    system = system_of(
        materials=[dict(name="soft", law="force_over_strain", parameters=law)],
        points=[dict(name=str(k), fixed=k == 0, extra_mass=MASS if k == n_segments else 0.01,
                     pos_ENU=[0, 0, -stretch * REST_LENGTH * k]) for k in range(n_segments + 1)],
        segments=[dict(name=str(k), points=[str(k), str(k + 1)], rest_length=REST_LENGTH,
                       diameter=0.001, material="soft", unit_damping=DAMPING)
                  for k in range(n_segments)])
    return system


@pytest.mark.parametrize("strain", [-0.08, -0.02, 0.005, 0.02, 0.05])
def test_a_line_pulls_by_its_law_of_strain_and_damps_per_rest_length(strain):
    model = Model(hung(stretch=1 + strain))
    cell = np.clip(np.searchsorted(STRAIN, strain) - 1, 0, 2)
    slope = (FORCE[cell + 1] - FORCE[cell]) / (STRAIN[cell + 1] - STRAIN[cell])
    elastic = FORCE[cell] + slope * (strain - STRAIN[cell])
    for rate in (0.0, 0.7):
        x = model.state(vel=[[0, 0, -rate]])
        tension = model.evaluate(x, model.parameters(), "tension")["tension"].item()
        assert tension == pytest.approx(elastic + DAMPING / REST_LENGTH * rate)


def test_a_mass_hangs_where_the_law_gives_its_weight():
    model = Model(hung(stretch=1.02))
    x = model.find_trim(model.state(), model.parameters())
    strain = np.interp(MASS * G, FORCE, STRAIN)
    assert model.part(x, "x.pos")[0, 2] == pytest.approx(-REST_LENGTH * (1 + strain))


def test_a_line_of_a_law_is_split_and_written_with_it():
    system = hung(stretch=1.02)
    read_back = System(system.document("line"), yaml.safe_dump(SETTINGS))
    split = hung(stretch=1.02)
    split.split_lines(3)
    for one in (read_back, split):
        model = Model(one)
        tension = model.evaluate(model.state(), model.parameters(), "tension")["tension"]
        np.testing.assert_allclose(tension, np.interp(0.02, STRAIN, FORCE))


def test_a_law_whose_strains_do_not_rise_is_refused():
    with pytest.raises(LibraryError, match="rising strains"):
        hung(strain=[0.0, 0.0, 0.1], force=[0.0, 1.0, 2.0])
