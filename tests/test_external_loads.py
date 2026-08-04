"""Tests for external loads superposed on self-weight.

The fixture is the same two-block stack used by ``test_cra``: a unit support cube with
a unit free cube resting on it, at density 1. Self-weight is therefore exactly 1.0,
shared over the four interface corners as 0.25 each, which makes the arithmetic in
these tests exact.
"""

import pytest
from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Frame
from compas.geometry import Translation
from compas_assembly.datastructures import Block
from compas_cra.datastructures import CRA_Assembly
from compas_cra.equilibrium import cra_solve
from compas_cra.equilibrium import external_force_setup
from compas_cra.equilibrium import rbe_solve


def stacked_blocks():
    """A unit cube resting on a unit support cube, with one square interface."""
    support = Box(1, 1, 1)
    free = Box(1, 1, 1, frame=Frame.worldXY().transformed(Translation.from_vector([0, 0, 1])))

    assembly = CRA_Assembly()
    assembly.add_block(Block.from_shape(support), node=0)
    assembly.add_block(Block.from_shape(free), node=1)
    assembly.set_boundary_conditions([0])

    interface = Mesh()
    for i, corner in enumerate([[0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5]]):
        interface.add_vertex(key=i, x=corner[0], y=corner[1], z=corner[2])
    interface.add_face([0, 1, 2, 3])
    assembly.add_interfaces_from_meshes([interface], 0, 1)

    return assembly


def normal_forces(assembly):
    """The per-corner normal force across every interface."""
    forces = []
    for edge in assembly.graph.edges():
        for interface in assembly.graph.edge_attribute(edge, "interfaces"):
            for f in interface.forces:
                forces.append(f["c_np"] - f["c_nn"])
    return forces


# =============================================================================
# external_force_setup
# =============================================================================


def test_self_weight_only_is_unchanged_by_the_new_argument():
    """Omitting `loads` must reproduce the previous behaviour exactly."""
    assembly = stacked_blocks()
    assert (external_force_setup(assembly, 1.0) == external_force_setup(assembly, 1.0, None)).all()


def test_load_is_superposed_on_self_weight():
    assembly = stacked_blocks()
    without = external_force_setup(assembly, 1.0)
    with_load = external_force_setup(assembly, 1.0, {1: [0, 0, -1.0]})
    # Only the free block (node 1) is in the system; its fz gains the applied load.
    assert with_load[2][0] == pytest.approx(without[2][0] - 1.0)


def test_short_load_is_padded_with_zeros():
    assembly = stacked_blocks()
    three = external_force_setup(assembly, 1.0, {1: [1.0, 2.0, 3.0]})
    six = external_force_setup(assembly, 1.0, {1: [1.0, 2.0, 3.0, 0, 0, 0]})
    assert (three == six).all()


def test_load_on_a_support_block_is_ignored():
    """Supports are excluded from the system, so a load on one cannot be carried."""
    assembly = stacked_blocks()
    assert (external_force_setup(assembly, 1.0) == external_force_setup(assembly, 1.0, {0: [0, 0, -1.0]})).all()


def test_moment_components_reach_the_vector():
    assembly = stacked_blocks()
    p = external_force_setup(assembly, 1.0, {1: [0, 0, 0, 0, 5.0, 0]})
    assert p[4][0] == pytest.approx(5.0)


def test_load_on_an_unknown_node_raises():
    assembly = stacked_blocks()
    with pytest.raises(ValueError, match="not in the assembly graph"):
        external_force_setup(assembly, 1.0, {99: [0, 0, -1.0]})


def test_load_with_too_many_components_raises():
    assembly = stacked_blocks()
    with pytest.raises(ValueError, match="expected at most 6"):
        external_force_setup(assembly, 1.0, {1: [0, 0, 0, 0, 0, 0, 0]})


# =============================================================================
# End to end
# =============================================================================


@pytest.mark.parametrize("solve", [cra_solve, rbe_solve])
def test_applied_load_doubles_the_contact_forces(solve):
    """Self-weight 1.0 over four corners is 0.25 each; adding a 1.0 load makes it 0.5."""
    assembly = stacked_blocks()
    solve(assembly, density=1, loads={1: [0, 0, -1.0]})
    for force in normal_forces(assembly):
        assert force == pytest.approx(0.5, abs=1e-2)


@pytest.mark.parametrize("solve", [cra_solve, rbe_solve])
def test_no_loads_reproduces_the_self_weight_result(solve):
    assembly = stacked_blocks()
    solve(assembly, density=1)
    for force in normal_forces(assembly):
        assert force == pytest.approx(0.25, abs=1e-2)
