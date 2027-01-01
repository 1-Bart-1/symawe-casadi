/// A kite system as plain data, a list per kind of component.
///
/// Indices are 0-based positions in the list they point into. Positions are in the world
/// frame (east, north, up) [m].
#pragma once

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "airfoil/live_polars.hpp"
#include "airfoil/section_aero.hpp"
#include "vortex_wing.hpp"

namespace symawe {

using Eigen::Vector2d;
using Eigen::Vector3d;
using Eigen::Vector4d;
/// A symmetric matrix as xx, yy, zz, xy, xz, yz.
using Symmetric = Eigen::Vector<double, 6>;

/// A yes or no, or the number of a choice, held as the number that the kernels read.
template <typename Value>
struct Stored {
    double number;

    Stored(Value value = {}) : number(value) {}
    operator Value() const { return static_cast<Value>(number); }
};
using Flag = Stored<bool>;
using Choice = Stored<int>;

/// Where the air's velocity comes from: the ground wind along the height profile, or a wind of
/// its own at every point.
enum class WindField { PROFILE, PER_POINT };

class Document;

/// Gravity, atmosphere and wind.
struct Environment {
    double g;
    Vector3d wind_ground; ///< wind vector [m/s] at the reference height
    WindField wind_field;
    Choice profile_law; ///< 0 constant, 1 exponential, 2 logarithmic, 3 exponential-logarithmic
    double h_ref;         ///< reference height [m] of the wind profile
    double alpha;         ///< exponent of the exponential wind profile
    double z0;            ///< surface roughness [m]
    double rho_0;         ///< air density [kg/m^3] at ground level and 15 degC
    double temp_ref;      ///< temperature [degC] at the reference height
    double height_ground; ///< height [m] of the ground station above sea level
};

/// How a system is flown, unless a call says otherwise.
struct RunSettings {
    double abs_tol, rel_tol; ///< of every state
    double sample_freq;      ///< steps per second [Hz]
    double sim_time;         ///< time of a simulation [s]
    /// Steps from one solve of what a step holds of the wing's aerodynamics to the next; 0 for
    /// none after the first.
    double aero_interval = 1;
    /// Whether a step whose solve fails goes by the last that did not, with a warning.
    double aero_keep_last = 0;
    double min_wind = 0.5; ///< [m/s] from which on a wing has all its wake, below half none
    double solver = 0;     ///< the `Method` that the steps are flown by
    double fixed_step = 0.0025; ///< [s] of the steps of `Method::EULER`
};

/// Refuse the number of a wind profile that there is none of.
void require_profile_law(double law);
constexpr int CONSTANT_PROFILE = 0; ///< the profile law of a wind that is the ground's everywhere

struct Point {
    std::string name;
    Vector3d pos = Vector3d::Zero();
    Vector3d vel = Vector3d::Zero(); ///< [m/s] at the start, of one that moves on its own
    bool fixed = false;
    double extra_mass = 0;    ///< [kg] on top of half the mass of each attached line
    double apparent_mass = 0; ///< [kg] of air carried along, without weight
    double area = 0;          ///< drag area [m^2]
    double drag_coeff = 0;
    Vector3d damping_b = Vector3d::Zero(); ///< [1/s] per wing body axis against the frame
                                           ///< following the wing
    Vector3d damping_w = Vector3d::Zero(); ///< [1/s] per world axis against the ground
    Vector3d external_force = Vector3d::Zero(); ///< [N], world frame
    Vector3d wind = Vector3d::Zero(); ///< [m/s] of its own, for `WindField::PER_POINT`
    Flag fix_static = false;          ///< held where it is
    Flag fix_sphere = false;          ///< moving only towards and from the world's origin
    int body = -1; ///< body the point rides rigidly, where it is placed
    int tube = -1; ///< tube whose deflected centreline it rides, where it is placed
    int station = -1; ///< station of a rigid wing it turns with, besides riding its body
    int wing = -1;    ///< wing it is a point of, where it says so itself

    /// Whether the point moves on its own, with a state of its own.
    bool free() const { return !fixed && body < 0 && tube < 0; }
};

/// The equations a component follows, by the name a structure document gives them, and what is
/// theirs alone, by the names their kernel reads it by: their numbers, their states as they are
/// at the start, and the numbers that their kernel takes for constant.
struct LawChoice {
    std::string name;
    std::map<std::string, std::vector<double>> numbers = {}, states = {}, constants = {};

    /// The numbers, constants and states, in this order.
    auto all() { return std::array{&numbers, &constants, &states}; }
    auto all() const { return std::array{&numbers, &constants, &states}; }
};

/// Elastic force [N] of a line over its strain, straight between the rising strains and on
/// beyond them.
struct ForceLaw {
    std::vector<double> strain, force;

    double at(double strain) const;
    auto operator<=>(const ForceLaw &) const = default;
};

/// A straight spring-damper line between two points.
struct Segment {
    std::string name;
    std::string part_of; ///< the line it was split from, if any
    int src, dst;
    double rest_length; ///< [m]; replaced by the pulley or tether the segment belongs to
    double diameter;    ///< [m]
    double density;     ///< [kg/m^3]
    double unit_stiffness; ///< EA [N]
    double unit_damping;   ///< [N s]
    double compression_frac, compression_damping_frac; ///< of both, where it is slack
    double cd_tether;    ///< drag coefficient, on the diameter times the length
    double friction_coeff; ///< of the skin of one that sags, on its circumference times length
    std::optional<Vector2d> depower_lengths; ///< rest lengths [m] at 0 and 100 % depower
    Flag has_drag = true;
    Flag has_spring = true; ///< unless a rigid wing holds both its ends
    bool sags = false; ///< under the air and its weight, and bears nothing when it is slack
    LawChoice law = {}; ///< of its elastic force, instead of the stiffness; without a name none
    std::optional<ForceLaw> table; ///< that the law `force_over_strain` reads

    double cross_section() const { return 0.25 * M_PI * diameter * diameter; }
    /// Whether it is a line in the air, neither within a wing nor a rod as stiff when pushed.
    bool is_line() const { return has_drag && compression_frac < 1; }
};

/// A triangle of fabric between three points, which bears tension only.
struct Face {
    std::string name;
    std::array<int, 3> points;
    Vector3d rest_lengths; ///< [m] of its sides: first to second point, second to third, third
                           ///< to first
    double stiffness;      ///< Young's modulus times the thickness [N/m]
    double poisson_ratio;
    double damping;        ///< viscosity times the thickness [N s/m]
    double areal_density;  ///< [kg/m^2]
};

/// One rope running over a pulley. Each side of it is a chain of equal segments, in order from
/// the pulley.
struct Pulley {
    std::string name;
    std::vector<int> first, second;
    double length;       ///< rest length [m] of both sides together
    double first_length; ///< [m] of the first side at the start
    double efficiency;
    double damping;          ///< [N s/m]
    double friction_epsilon; ///< [m/s]
    Flag brake = false;
    double vel = 0; ///< [m/s] of the rope at the start, from the second segment to the first
};

/// A chain of equal segments whose total rest length is a state.
struct Tether {
    std::string name;
    int start, end; ///< points
    std::vector<int> segments;
    double length; ///< initial rest length [m]
    Vector3d damping_b = Vector3d::Zero(); ///< [1/s] of the points that it is split at
};

/// A drum reeling its tethers together.
struct Winch {
    std::string name;
    std::vector<int> tethers;
    int point;
    double drum_radius; ///< [m]
    double gear_ratio;
    double inertia;          ///< [kg m^2] seen from the motor
    double coulomb_friction; ///< [N]
    double viscous_friction; ///< [N s/m]
    double friction_epsilon; ///< [rad/s] of the motor
    double initial_vel = 0;  ///< reel-out speed [m/s] at the start
    Flag brake = false;
    Flag speed_controlled = false; ///< keeping its speed whatever pulls
    double torque = 0;       ///< [N m] of its motor
    double set_length = NAN; ///< [m] the length controller keeps, or NaN that of its tethers
    /// what it follows: `TorqueWinch` its motor torque, `CascadedLengthWinch` a set length
    /// through a position and a velocity controller, whose motor takes up the tether's force and
    /// the friction
    LawChoice law = {"TorqueWinch"};
};

/// How sections are laid over the struts of a wing: evenly or by the cosine along the quarter
/// chord or splitting each bay, as `spacing` of the vortex step method's says, their trailing
/// edges longer than straight by `billowing`.
struct SectionLaw {
    int spacing;
    double billowing;
};

/// The wing's aerodynamic panels, tied to the structural points of its struts.
///
/// Refined section `j` lies between struts `strut_left[j]` and `strut_left[j] + 1` at weight
/// `strut_weight[j]` on the left one, shifted by `le_offset_b[j]` and `te_offset_b[j]`. Panel
/// `i` lies between sections `i` and `i + 1`.
struct AeroMesh {
    std::vector<int> strut_le, strut_te; ///< points at the edges of each strut
    std::vector<int> strut_left;
    std::vector<double> strut_weight;
    Eigen::Matrix3Xd le_offset_b, te_offset_b; ///< [m]
    /// by which the sections are laid again as the struts move, where the offsets follow them
    std::optional<SectionLaw> law = {};
    double inflow_le_frac; ///< share of the leading edge in a strut's apparent wind
    std::vector<double> chord_weight; ///< per panel
    std::vector<double> alpha_grid;   ///< angles of attack [rad] the polars are tabulated at
    std::vector<double> deflections;  ///< of the trailing edge [rad], likewise, if any
    Eigen::MatrixXd cl, cd, cm;       ///< (panels, angles), all angles per deflection in turn
    Vector3d spanwise_b;
    double force_scale;
    /// of the section of each strut or of each refined one, where the wing flies by the pressure
    /// on them
    std::vector<std::shared_ptr<const vsm::SectionAero>> surfaces;
    /// that gives the polars as the wing flies, in place of tables, where they are live
    std::shared_ptr<const vsm::NeuralFoil> network;
    /// how live polars are sampled, as the `airfoil` block of its VortexStepMethod settings says:
    /// the angles [rad] about each panel's own, at most `LiveSampling::MOST` of them, and the
    /// transition
    struct LiveSampling {
        /// How many samples of a polar a model may hold: the least of these that takes them all.
        static constexpr std::array<int, 4> SIZES = {9, 17, 33, 65};
        static constexpr int MOST = SIZES.back();
        Eigen::VectorXd offsets = vsm::LivePolars::default_offsets();
        double n_crit = 9, xtr_upper = 1, xtr_lower = 1;

        /// The offsets with as many more beyond the last as make `size`, where the polar stays
        /// as it is at the last.
        Eigen::VectorXd all_offsets(int size) const {
            int given = offsets.size();
            Eigen::VectorXd all = Eigen::VectorXd::LinSpaced(size, 1 - given, size - given);
            all = offsets[given - 1] + all.array() * (offsets[given - 1] - offsets[given - 2]);
            all.head(given) = offsets;
            return all;
        }
    } live;
    /// how its circulation is solved, as the `solver_settings` of its VortexStepMethod settings
    /// say
    vsm::VortexSettings solver = {};
    /// whether LeadingFoil was trained on airfoils like those it gave polars, if any
    bool leadingfoil_knows = true;

    int n_panels() const { return chord_weight.size(); }
};

/// How the air loads a wing: not at all; by its panels, their forces following the motion or
/// held in the wing's frame over each step; by its panels likewise, each force spread over the
/// chord as the pressure on its surface is; as a whole, by coefficients that follow the flow
/// linearly over each step; by a flat plate at each of its stations; or as a whole by a law
/// that its document names.
enum class AeroMode { NONE, CONTINUOUS, DIRECT, PRESSURE, LINEARIZED, PLATE, LAW };

/// The mean of some points, each with its weight.
using WeightedPoints = std::vector<std::pair<int, double>>;

/// Lift and drag coefficients of a flat plate over its angle of attack [rad].
struct PlatePolar {
    std::vector<double> alpha, cl, cd;
};

/// A section of a wing: of a rigid one it turns about a line along the span through its leading
/// edge with the points it names, by an angle that is given or that its loads change; of a wing
/// of plates it is the plate at its one point.
struct Station {
    std::string name;
    std::vector<int> points;
    bool turns = false;    ///< whether its loads turn it
    Vector3d leading_edge; ///< [m], as the chord and span in the wing's body frame, untwisted
    Vector3d chord;        ///< [m], to the trailing edge
    Vector3d spanwise;     ///< unit vector
    double twist = 0;       ///< [rad], nose up; where it turns, at the start
    double twist_vel = 0;   ///< [rad/s] at the start, where it turns
    double moment_frac = 0; ///< place along the chord that its loads' moment is taken about
    double damping;         ///< [1/s] of its turning
    double stiffness = 0;   ///< [N m/rad] against its turning
    double mass = 0;        ///< [kg] that turns with it besides its points'
    double area = 0;        ///< [m^2] of its plate
    int wing = 0;           ///< the wing it is a section of
};

/// A hinged trailing edge of a wing of points. It deflects by the angle between two bodies, or
/// at the middle one of three points along the chord, less that angle at rest.
struct Flap {
    std::string name;
    std::vector<int> points; ///< ahead of, at and behind the hinge; or none, and
    int body_a = -1, body_b = -1; ///< the bodies ahead of and behind it
    Vector3d axis = Vector3d::UnitY(); ///< in the frame of the wing, or of the first body
    Vector3d chord_a = Vector3d::UnitX(), chord_b = Vector3d::UnitX(); ///< in each body's frame
    double rest_angle = NAN; ///< [rad], or NaN that of the system as it is placed
    int wing = 0;            ///< the wing it deflects the panels of
};

/// A wing whose body frame is that of a rigid body or fitted from weighted groups of points.
struct Wing {
    std::string name;
    Vector3d wind_disturbance = Vector3d::Zero(); ///< [m/s] on top of the wind at its origin
    Vector3d wind = Vector3d::Zero(); ///< [m/s] of its own, for `WindField::PER_POINT`
    int body = -1; ///< the body it is, or -1 for a wing of points
    WeightedPoints origin, z_from, z_to, y_from, y_to; ///< of a wing of points
    int base_point = -1; ///< point the frame following the wing turns about, or -1 for the
                         ///< world's origin
    AeroMode aero_mode = AeroMode::CONTINUOUS;
    /// that loads it as a whole with `AeroMode::LAW`, else each of its panels in place of the
    /// polars' forces; without a name none
    LawChoice law = {};
    std::optional<AeroMesh> mesh;
    std::vector<std::vector<int>> chords; ///< the points of each station of a wing of points
    std::optional<PlatePolar> plate;
    double drag_corr = 1; ///< factor on the drag of its plates
    double drag_frac = 1; ///< factor on its drag where that is linearized
    double force_scale = 1;   ///< on the forces of panels laid from its aerodynamic geometry
    double aero_z_offset = 0; ///< [m] of those panels up from there, of a rigid wing
    Eigen::Matrix3d geometry_axes_b = Eigen::Matrix3d::Identity(); ///< of the frame that geometry
    Vector3d geometry_pos_b = Vector3d::Zero(); ///< is drawn in, in the frame of a rigid wing's
                                                ///< body, and its origin [m]
    bool has_centre = true;  ///< whether the structure gives the centre of a rigid wing's mass
    bool has_inertia = true; ///< and its inertia
    Flag turned_by_stations = true; ///< whether the loads on its stations' points turn it
    bool wagner = false; ///< whether its circulation lags its angle of attack, by Wagner's law
    Vector2d wagner_gains{0.165, 0.335}, wagner_rates{0.0455, 0.3};
    double apparent_mass_share = 0; ///< of the air its panels would carry along as flat plates,
                                    ///< that its points do
    bool flow_curvature = false; ///< whether a pitching section has the moment of a curved flow

    bool flies_by_panels() const {
        return aero_mode != AeroMode::NONE && aero_mode != AeroMode::PLATE
               && aero_mode != AeroMode::LAW;
    }
    /// The mesh where the wing flies by its panels, else null.
    const AeroMesh *panels() const {
        return mesh && flies_by_panels() ? &*mesh : nullptr;
    }
};

/// A rigid body, to whose own mass the points riding it are added.
struct Body {
    std::string name;
    Vector3d pos;  ///< of its frame's origin
    Vector4d quat; ///< body-to-world rotation, scalar first
    double mass;   ///< [kg], without the points riding it
    Symmetric inertia; ///< [kg m^2] about its own centre of mass, body axes
    Vector3d vel = Vector3d::Zero();     ///< [m/s] of its origin at the start
    Vector3d omega_b = Vector3d::Zero(); ///< [rad/s] at the start, body frame
    Vector3d com_offset = Vector3d::Zero(); ///< centre of its own mass [m], body frame
    bool fixed = false;
    double apparent_mass = 0; ///< [kg] of air carried along, without weight
    Vector3d external_force = Vector3d::Zero();    ///< [N] at its centre of mass, world frame
    Vector3d external_force_b = Vector3d::Zero();  ///< [N] at its centre of mass, body frame
    Vector3d external_moment_b = Vector3d::Zero(); ///< [N m], body frame
    Vector3d angular_damping = Vector3d::Zero();   ///< [1/s] per body axis against the spin of
                                                   ///< the frame following the wing
    Vector3d damping_b = Vector3d::Zero(); ///< [1/s] per wing body axis against that frame
    Vector3d damping_w = Vector3d::Zero(); ///< [1/s] per world axis against the ground
    Flag fix_static = false;               ///< held where it is
    Flag fix_sphere = false; ///< moving only towards and from the world's origin
    int wing = -1; ///< the wing whose frame damps it, or -1 for the one it is, else the only one
};

/// How a tube's rigidity in bending or torsion softens with the moment, up to a limit: not at
/// all, or with a moment that follows an arctangent of the strain, an exponential, or a power law
/// beyond a knee.
enum class Softening { NONE, ARCTANGENT, EXPONENTIAL, POWER };

struct SofteningLaw {
    Softening softening = Softening::NONE;
    double limit = 1;      ///< [N m]; pi/2 of it for an arctangent
    double knee = 1;       ///< [N m] up to where a power law is linear
    double exponent = 1;   ///< of its curvature that the lack to the limit decays with
    double knee_slope = 1; ///< of that decay at the knee, over the knee's curvature

    /// The numbers the kernels know the law by.
    Eigen::Vector<double, 5> numbers() const {
        return {double(softening), limit, knee, exponent, knee_slope};
    }
};

/// An inflated tube joining two bodies, unstrained in the bodies' initial pose.
///
/// The stiffnesses of a Timoshenko tube are EA and GA [N], GJ and EI [N m^2]; those of springs
/// [N/m] and [N m/rad].
struct Tube {
    std::string name;
    std::string part_of; ///< the tube it was split from, if any
    int body_a, body_b;
    /// `timoshenko`, a two-node Timoshenko element, or `elastic`, six springs along the axes of
    /// its first body and about those of its second at rest; with `_energy` its loads follow
    /// from its strain energy at finite rotations, else from force laws in small ones
    LawChoice law = {"timoshenko"};
    /// Whether it is of springs, whose stiffnesses its row gives.
    bool is_of_springs() const { return law.name.starts_with("elastic"); }
    double axial_stiffness, shear_stiffness, torsion_stiffness;
    double bending_stiffness_y, bending_stiffness_z;
    double rest_length = NAN; ///< [m], or NaN that of the bodies' initial pose
    double shear_coeff;
    double damping = 0; ///< Rayleigh stiffness-proportional damping [s]
    Vector3d anchor_a = Vector3d::Zero(), anchor_b = Vector3d::Zero(); ///< of its ends from the
                                                                       ///< bodies' origins [m],
                                                                       ///< body frames
    SofteningLaw torsion_law, bending_law; ///< of a Timoshenko tube
};

/// Everything a model is assembled from.
struct KiteSystem {
    Environment environment;
    std::vector<Point> points;
    std::vector<Segment> segments;
    std::vector<Face> faces; ///< of the canopies that are of a material
    std::vector<Pulley> pulleys;
    std::vector<Tether> tethers;
    std::vector<Winch> winches;
    std::vector<Body> bodies;
    std::vector<Tube> tubes;
    std::vector<Wing> wings;
    std::vector<Station> stations; ///< of the wings, those that turn or carry a plate
    std::vector<Flap> flaps;       ///< of the wings
    RunSettings run;
    /// The structure document it was read from, for what of it is not here.
    std::shared_ptr<const Document> document;
};

/// Whether a wing flies by its panels as one rigid body: the points of its struts ride its body.
inline bool flies_rigid(const KiteSystem &system, const Wing &wing) {
    const AeroMesh *mesh = wing.panels();
    auto rides = [&](int point) { return system.points[point].body == wing.body; };
    return mesh && wing.body >= 0 && std::ranges::all_of(mesh->strut_le, rides)
           && std::ranges::all_of(mesh->strut_te, rides);
}

/// The member `member` of every one of `list`.
template <typename Component, typename Value>
auto column(const std::vector<Component> &list, Value Component::*member) {
    std::vector<Value> values;
    values.reserve(list.size());
    for (const Component &one : list) values.push_back(one.*member);
    return values;
}

/// The indices of those of `list` that meet the `condition`.
template <typename Component, typename Condition>
std::vector<int> indices_where(const std::vector<Component> &list, Condition condition) {
    std::vector<int> found;
    for (size_t k = 0; k < list.size(); k++)
        if (condition(list[k])) found.push_back(k);
    return found;
}

/// Groups of indices that are joined pair by pair.
class Groups {
public:
    explicit Groups(int count) : parents(count) { std::iota(parents.begin(), parents.end(), 0); }
    int of(int k) const { return parents[k] == k ? k : of(parents[k]); }
    void join(int a, int b) { parents[of(a)] = of(b); }

private:
    std::vector<int> parents;
};

/// The unit quaternion along the scalar-first `quat`, and back.
Eigen::Quaterniond quaternion_of(const Vector4d &quat);
Vector4d scalar_first(const Eigen::Quaterniond &quat);

/// The numbers of a symmetric matrix, and back.
inline Symmetric symmetric(const Eigen::Matrix3d &matrix) {
    return {matrix(0, 0), matrix(1, 1), matrix(2, 2), matrix(0, 1), matrix(0, 2), matrix(1, 2)};
}
inline Eigen::Matrix3d matrix_of(const Symmetric &i) {
    return Eigen::Matrix3d{{i[0], i[3], i[4]}, {i[3], i[1], i[5]}, {i[4], i[5], i[2]}};
}

/// `vector` turned by the scalar-first quaternion `quat`.
Vector3d rotated(const Vector4d &quat, const Vector3d &vector);

/// Whether a triangle can have the `sides`.
inline bool closes_triangle(const Vector3d &sides) { return 2 * sides.maxCoeff() < sides.sum(); }

/// The rest length [m] of a pulley's or a tether's `segments` together.
double rest_length(const KiteSystem &system, const std::vector<int> &segments);

/// The points between the segments of a `tether`, each as often as segments end there.
std::vector<int> inner_points(const KiteSystem &system, const Tether &tether);

/// Give the segments of the pulleys and tethers the rest lengths that these have.
void settle_rest_lengths(KiteSystem &system);

/// How finely the lines are modelled.
struct LineSettings {
    bool sag;
    std::optional<int> tether_segments; ///< of each tether that a winch reels, if not as it is
    int bridle_segments;                ///< that every other line becomes
};

/// Split each segment into its number of `parts`.
///
/// The new points lie evenly on each line and carry only the line's own mass; each part keeps
/// the line's material, so the chain is as stiff and as heavy as the line it replaces. The
/// segments of a tether share its length evenly, as those of a pulley's side do, so they must
/// have as many parts each.
void split_lines(KiteSystem &system, const std::vector<int> &parts);

/// Split every line, but no rod, into `n_parts` segments.
void split_lines(KiteSystem &system, int n_parts);

/// Split the lines as the `settings` ask.
void split_lines(KiteSystem &system, const LineSettings &settings);

/// Split every tube, each a Timoshenko one, into `n_parts` elements of equal length.
///
/// The new bodies lie evenly on each tube's chord, turned as its first body. Each takes
/// 1/n_parts of the mean mass of the tube's end bodies, with the inertia of a thin rod of its
/// share of the tube; the elements keep the tube's rigidities, and their Rayleigh damping
/// shrinks with 1/n_parts^2, which keeps the damping ratio of an element's bending mode.
/// Points riding a tube ride the element they lie on.
void split_tubes(KiteSystem &system, int n_parts);

/// Take the wings' frames and aerodynamics off, as a structure document without a wing has it:
/// their points stay, and every segment has line drag.
void remove_wing(KiteSystem &system);

/// The pairs of points that a segment, but for those `without`, or the side of a face joins.
std::vector<std::pair<int, int>> joined_points(const KiteSystem &system,
                                               const std::set<int> &without = {});

/// The points of the wing `index`: those that say so, those of its frame, stations and struts,
/// and those riding its body.
std::vector<int> wing_points(const KiteSystem &system, int index);

/// The wing whose frame damps each point, or -1 for none: the wing it is a point of or rides
/// the body of, else the one wing that the free points it is joined to by segments and faces,
/// not through a point that is held, touch. Throws for a free point with such damping that has
/// none.
std::vector<int> damping_wings(const KiteSystem &system);

/// The wing whose frame damps each body, or -1 for none: the one its row names, else the one it
/// is the body of, else the only one.
std::vector<int> damping_wings_of_bodies(const KiteSystem &system);

/// The wing whose kite each point, and after the points each body, flies with: the one nearest
/// along segments, faces, bodies and tubes, not through what is held, else the first.
std::vector<int> kites_of(const KiteSystem &system);

/// The point a wing of the points `members` flies about: that of the first winch joined to them
/// by segments, faces, bodies and tubes, else the first fixed point that is, else -1 for the
/// world's origin.
int base_point_of(const KiteSystem &system, const std::vector<int> &members);

} // namespace symawe
