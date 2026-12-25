/// Turning the points and bodies of a kite system, as rigid as they stand, about a base to an
/// elevation, azimuth and heading.
#pragma once

#include <string_view>

#include "system.hpp"

namespace symawe {

using Quaternion = Eigen::Quaterniond;

/// Where the points and the bodies' frames of a system are, and how fast they move.
struct Pose {
    std::vector<Vector3d> pos, vel;           ///< of the points [m], [m/s]
    std::vector<Vector3d> body_pos, body_vel; ///< of the bodies' origins
    std::vector<Quaternion> body_quat;
    std::vector<Vector3d> body_spin; ///< [rad/s], world frame

    /// The pose and motion of the system as given.
    explicit Pose(const KiteSystem &system);
};

/// The axes [x y z] of a `wing` of points where its points are at `pos` [m].
Eigen::Matrix3d fitted_axes(const Wing &wing, const std::vector<Vector3d> &pos);

/// A rigid turn of `points` and `bodies` about a base, that puts an object, a weighted mean of
/// points or a body's centre of mass, in a direction from the base.
struct Transform {
    std::string name;
    double elevation, azimuth; ///< [rad] of the object seen from the base, from east to north
    double heading;            ///< [rad] of the body's or the wing's nose around the radial
    double elevation_vel, azimuth_vel, turn_rate; ///< [rad/s]
    std::optional<Vector3d> base_pos; ///< [m] where the base point goes as the system is placed
    int base_point = -1;
    int base_transform = -1; ///< whose object is the base, instead of a point
    WeightedPoints object;   ///< the body's centre of mass where empty
    int body = -1;           ///< whose nose takes the heading; the wing's where -1
    int wing = 0;            ///< the wing that it is, where it is one of points
    bool heads = true;       ///< whether there is a nose to turn
    std::vector<int> points, bodies;
};

/// The rotation of the frame whose x axis is along `x_dir` and whose z axis, or with
/// `ref_is_y` its y axis, is along the part of `ref` square to that.
Quaternion frame_quaternion(const Vector3d &x_dir, const Vector3d &ref, bool ref_is_y);

/// The `transforms` of a YAML or JSON document: a list of maps, angles in degrees.
///
/// Each gives `elevation` and `azimuth`, and `heading` where a nose turns. It may give the
/// rates `elevation_vel`, `azimuth_vel` and `turn_rate` [deg/s]; its `base_point`, else the one
/// the wing flies about, with a `base_pos`, or its `base_transform`; what it turns, the
/// `rot_point` or a `body`, else the wing; and the `points` and `bodies` that turn, else all
/// but the fixed points.
std::vector<Transform> read_transforms(std::string_view text, const KiteSystem &system);

/// Move the base points of `transforms` to their `base_pos` with all that turns about them, and
/// turn the system, transform by transform.
void place(KiteSystem &system, const std::vector<Transform> &transforms);

/// Turn the system in the vertical plane it stands in, until its wing, or the end of the first
/// winch's first tether where it has none, is at an `elevation` [rad] seen from the winch.
void raise(KiteSystem &system, double elevation);

/// Turn the `pose` of a system, transform by transform, each about its base where it stands,
/// velocities included.
void reposition(Pose &pose, const KiteSystem &system, const std::vector<Transform> &transforms);

/// Give what the `transforms` turn the velocities of the rigid turn about the base at their
/// rates.
void set_velocities(Pose &pose, const KiteSystem &system,
                    const std::vector<Transform> &transforms);

} // namespace symawe
