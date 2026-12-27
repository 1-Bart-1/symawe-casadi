/// The aerodynamic mesh of a wing from the files that give its shape and its airfoils.
#pragma once

#include <array>
#include <optional>
#include <string>

#include "system.hpp"

namespace symawe {

class Value;

/// Give the wing of `system` the mesh of its aerodynamic geometry, unless it has one or flies
/// without panels. No file is read that nothing needs.
///
/// `geometry` is the path of an awesIO aerodynamic geometry, YAML with the sections of the wing
/// and the polars of their airfoils, or of an .obj file, whose slices get polars from NeuralFoil;
/// where it is empty, the settings name it. `settings` is the path of a VortexStepMethod settings
/// file, whose wings say how panels are laid over the sections of the system's wings in turn, its
/// first for those it has none for, or empty for its defaults.
/// `networks` is the directory of NeuralFoil's networks.
///
/// The sections of a wing of points are at its struts: the points of each station furthest ahead
/// and behind. A rigid wing has its panels where the geometry has them, in the frame its row
/// gives. An .obj file also gives a rigid wing the centre and inertia of its mass, where the
/// structure does not.
void add_mesh(KiteSystem &system, const std::string &geometry, const std::string &settings,
              const std::string &networks);

/// The same with the `aero_geometry` and the `vsm_settings` that the project file at `project`
/// names, if any.
void add_project_mesh(KiteSystem &system, const std::string &project,
                      const std::string &networks);

/// The law that the `spanwise_panel_distribution` and `billowing_percentage` of a wing's
/// VortexStepMethod settings or of a mesh name, none where its sections stay as they are given.
std::optional<SectionLaw> section_law(const Value &named);

/// The offsets [m] of the leading and trailing edges of a mesh's sections from the lines between
/// its struts, whose edges are at `strut_le` and `strut_te`, as its law lays them there.
std::array<Eigen::Matrix3Xd, 2> lay_offsets(const AeroMesh &mesh, const Eigen::Matrix3Xd &strut_le,
                                            const Eigen::Matrix3Xd &strut_te);

/// Throws where the wing cannot fly by its panels as its aero mode says.
void check_mesh(const Wing &wing);

} // namespace symawe
