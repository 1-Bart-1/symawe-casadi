#include "mesh.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <stdexcept>

#include "airfoil/leadingfoil.hpp"
#include "airfoil/polar_files.hpp"
#include "document.hpp"
#include "surface_mesh.hpp"
#include "transforms.hpp"
#include "vortex_step_method.h"
#include "vsm_airfoil.h"

namespace symawe {
namespace {

using namespace vsm;
using Path = std::filesystem::path;

constexpr double DEGREE = M_PI / 180;
constexpr double INFLOW_LE_FRAC = 0.25; ///< of a strut's apparent wind, that at 3/4 of its chord

/// A section's polar and, where its files give one, its surface.
struct Airfoil {
    PolarTable polar;
    std::shared_ptr<const SectionAero> surface;
    bool leadingfoil_knows = true; ///< whether it was trained on such airfoils, if it is used
};

/// Sections along a wing from +y to -y, each with an airfoil.
struct Sections {
    Matrix3Xd le, te; ///< [m]
    std::vector<std::shared_ptr<const Airfoil>> airfoils;
    int size() const { return airfoils.size(); }
};

VectorXd vector_of(const std::vector<double> &numbers) {
    return Eigen::Map<const VectorXd>(numbers.data(), numbers.size());
}

Document read_document(const Path &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::invalid_argument("cannot open " + path.string());
    return {std::string(std::istreambuf_iterator<char>(file), {}), path.string()};
}

void check(int status) {
    if (status) throw std::invalid_argument(vsm_last_error());
}

/// The angles from the first to the last [deg] in equal steps, in radians.
VectorXd angles(double first, double last, double step) {
    int n = std::lround((last - first) / step) + 1;
    if (!(step > 0) || n < 1) throw std::invalid_argument("a range of angles does not rise");
    return DEGREE * VectorXd::LinSpaced(n, first, first + (n - 1) * step);
}

/// How the settings of a wing lay panels over it and find its polars.
struct Settings {
    std::string geometry, obj; ///< files they name
    std::optional<SectionLaw> law = SectionLaw{VSM_UNIFORM, 0};
    int n_panels = 40;
    bool keeps_polars = false; ///< of the aerodynamic geometry, where the struts are others
    std::string model_size = "large";
    double reynolds = 1e6;
    VectorXd alpha, delta; ///< [rad] of an .obj file's polars
    SweepSettings sweep;
    int n_sections = 0, n_bins = 60; ///< of an .obj file; 0 for one at every edge of a panel
    double wingtip_distance = 0;     ///< [m]
    Matrix3d rotation = Matrix3d::Identity(); ///< of an .obj file into x aft, y left and z up
    VortexSettings solver; ///< of the wing's circulation
    VectorXd live_offsets = LivePolars::default_offsets(); ///< [rad]

    Settings() : alpha(angles(-5, 20, 1)), delta(alpha) { sweep.deflection.crease_frac = 0.75; }
};

/// What the block `airfoil` of the settings says of NeuralFoil.
void read_network(const Value &airfoil, const Value &solver, Settings &settings) {
    if (Value name = airfoil["solver"]; name.given() && name.text() != "neuralfoil")
        name.refuse("is " + name.text() + ", but the polars here are from neuralfoil");
    if (airfoil["model_size"].given()) settings.model_size = airfoil["model_size"].text();
    settings.sweep.n_crit = airfoil["n_crit"].number(settings.sweep.n_crit);
    settings.sweep.xtr_upper = airfoil["xtr_upper"].number(settings.sweep.xtr_upper);
    settings.sweep.xtr_lower = airfoil["xtr_lower"].number(settings.sweep.xtr_lower);
    if (Value given = airfoil["live_offsets"]; given.given()) {
        settings.live_offsets = DEGREE * vector_of(given.numbers());
        const VectorXd &offsets = settings.live_offsets;
        int n = offsets.size();
        if (n < 2 || n > AeroMesh::LiveSampling::MOST || offsets[0] >= 0 || offsets[n - 1] <= 0
            || !std::ranges::is_sorted(offsets, std::ranges::less_equal{}))
            given.refuse("must be 2 to " + std::to_string(AeroMesh::LiveSampling::MOST)
                         + " angles that ascend from below to above zero");
    }
    if (airfoil["va"].given())
        settings.reynolds = solver["density"].number(1.225) * airfoil["va"].number()
                            * airfoil["chord_ref"].number(1) / solver["mu"].number(1.81e-5);
    for (auto [name, range] : {std::pair("alpha_range", &settings.alpha),
                               std::pair("delta_range", &settings.delta)})
        if (Value given = airfoil[name]; given.given()) {
            std::vector<double> parts = given.numbers();
            if (parts.size() != 3) given.refuse("must be [first, step, last]");
            *range = angles(parts[0], parts[2], parts[1]);
        }
}

/// What the block `solver_settings` says of how the wing's circulation is solved, as the solver
/// package reads it.
VortexSettings read_solver(const Value &solver) {
    if (!solver.is_map()) solver.refuse("must be a map");
    std::map<std::string, std::string> block;
    for (Node entry : solver.raw().children()) {
        std::string key = key_of(entry);
        Kind kind = kind_of(entry);
        if (kind == Kind::LIST || kind == Kind::MAP) solver[key].refuse("must be a single value");
        block[key] = kind == Kind::NONE      ? "null"
                     : kind == Kind::BOOLEAN ? (solver[key].truth() ? "true" : "false")
                                             : solver[key].text();
    }
    try {
        return vsm::solver_settings(block);
    } catch (const vsm::RefusedSetting &refused) {
        solver[refused.key].refuse(refused.problem);
    }
}

/// What the block `mesh` of the settings says of slicing an .obj file.
void read_slicing(const Value &mesh, Settings &settings) {
    if (mesh["n_sections"].given()) settings.n_sections = mesh["n_sections"].integer();
    if (mesh["n_bins"].given()) settings.n_bins = mesh["n_bins"].integer();
    settings.wingtip_distance = mesh["wingtip_distance"].number(0);
    ShrinkWrap &wrap = settings.sweep.wrap;
    wrap.clearance = mesh["clearance"].number(wrap.clearance);
    wrap.min_concave_radius = mesh["min_concave_radius"].number(wrap.min_concave_radius);
    if (Value rotation = mesh["rotation"]; rotation.given()) {
        std::vector<double> numbers;
        for (const Value &row : rotation.items())
            for (double number : row.numbers()) numbers.push_back(number);
        if (numbers.size() != 9) rotation.refuse("must be three rows of three numbers");
        settings.rotation = Eigen::Map<Matrix3d>(numbers.data()).transpose();
    }
}

/// The settings at `path` of the wing `index`, or of the first where they have fewer wings.
Settings read_settings(const std::string &path, size_t index) {
    Settings settings;
    if (path.empty()) return settings;
    Document document = read_document(path);
    std::vector<Value> wings = document["wings"].given() ? document["wings"].items()
                                                         : std::vector<Value>();
    if (document["solver_settings"].given())
        settings.solver = read_solver(document["solver_settings"]);
    if (Value count = document["solver_settings"]["n_panels"]; count.given()) {
        int of_wings = 0;
        for (const Value &wing : wings)
            of_wings += wing["n_panels"].given() ? wing["n_panels"].integer() : settings.n_panels;
        if (count.integer() != of_wings)
            count.refuse("is not the " + std::to_string(of_wings) + " panels of the wings");
    }
    if (wings.empty()) return settings;
    const Value &wing = wings[index < wings.size() ? index : 0];
    auto text = [&](const char *key) { return wing[key].given() ? wing[key].text() : ""; };
    settings.geometry = text("geometry_file"), settings.obj = text("obj_file");
    if (!settings.geometry.empty() && !settings.obj.empty())
        wing["obj_file"].refuse("is given with a geometry_file");
    if (wing["n_panels"].given()) settings.n_panels = wing["n_panels"].integer();
    if (wing["spanwise_panel_distribution"].given()) settings.law = section_law(wing);
    if (Value along = wing["spanwise_direction"];
        along.given() && along.numbers() != std::vector<double>{0, 1, 0})
        along.refuse("must be [0, 1, 0]");
    if (!wing["remove_nan"].truth(true))
        wing["remove_nan"].refuse("is false, but no wing flies by polars with gaps");
    settings.keeps_polars = wing["use_prior_polar"].truth(false);
    double &crease = settings.sweep.deflection.crease_frac;
    crease = wing["crease_frac"].number(crease);
    if (wing["airfoil"].given())
        read_network(wing["airfoil"], document["solver_settings"], settings);
    if (wing["mesh"].given()) read_slicing(wing["mesh"], settings);
    return settings;
}

/// The networks of a directory, each read once.
class Networks {
public:
    explicit Networks(std::string directory) : directory(std::move(directory)) {}

    const NeuralFoil &operator[](const std::string &size) {
        auto &network = networks[size];
        if (!network) network = std::make_unique<NeuralFoil>(directory, size);
        return *network;
    }

private:
    std::string directory;
    std::map<std::string, std::unique_ptr<NeuralFoil>> networks;
};

Airfoil swept(const NeuralFoil &network, const Contour &contour, const VectorXd &alpha,
              const VectorXd &delta, double reynolds, const SweepSettings &settings) {
    SectionSweep sweep = sweep_section(network, contour, alpha, delta, reynolds, settings);
    return {{alpha, delta, sweep.cl, sweep.cd, sweep.cm},
            std::make_shared<SectionAero>(std::move(sweep.surface))};
}

/// Polynomials (powers, [cl cd cm]) of the angle of attack [rad], tabulated; beyond `stall_angle`
/// the lift and drag are those of a stalled section.
PolarTable tabulated(const Eigen::MatrixX3d &coefficients, double stall_angle,
                     const VectorXd &alpha) {
    int n = alpha.size();
    PolarTable polar{alpha, VectorXd::Zero(1), MatrixXd(n, 1), MatrixXd(n, 1), MatrixXd(n, 1)};
    check(vsm_stalling_polynomial(n, {}, coefficients.rows(), coefficients.data(), stall_angle,
                                  alpha.data(), polar.cl.data(), polar.cd.data(),
                                  polar.cm.data()));
    return polar;
}

/// Reads the airfoils of an awesIO aerodynamic geometry.
class AirfoilReader {
public:
    AirfoilReader(const Document &document, const Path &directory, Networks &networks,
                  const SweepSettings &sweep)
        : airfoils(document["wing_airfoils"]), directory(directory), networks(networks),
          sweep(sweep) {}

    Airfoil read(const Value &type, const Value &info) {
        std::string kind = type.given() ? type.text() : "";
        if (info["cl_coeffs"].given()) return {polynomial(info), {}};
        if (kind == "breukels_regression") return {breukels(info), {}};
        if (kind == "neuralfoil") return neuralfoil(info);
        if (kind == "masure_regression") return leadingfoil(info);
        if (kind == "inviscid") return {inviscid(), {}};
        PolarTable polar =
            info["cl_file_path"].given()
                ? read_polar_matrices(path(info["cl_file_path"]), path(info["cd_file_path"]),
                                      path(info["cm_file_path"]))
                : read_polar(path(info[info["polar_file_path"].given() ? "polar_file_path"
                                                                       : "csv_file_path"]));
        if (!info["cp_file"].given() || !info["cf_file"].given()) return {polar, {}};
        return {polar, std::make_shared<SectionAero>(read_surface(
                           path(info["dat_file"]), path(info["cp_file"]), path(info["cf_file"])))};
    }

private:
    static constexpr double STALL_ANGLE = 20 * DEGREE; ///< that the polynomials hold up to

    std::string path(const Value &name) const { return (directory / name.text()).string(); }

    static VectorXd fine_angles() { return angles(-180, 180, 0.25); }

    static PolarTable polynomial(const Value &info) {
        std::vector<VectorXd> columns;
        for (const char *name : {"cl_coeffs", "cd_coeffs", "cm_coeffs"})
            columns.push_back(vector_of(info[name].numbers()));
        auto size = [](const VectorXd &column) { return column.size(); };
        Eigen::MatrixX3d coefficients =
            Eigen::MatrixX3d::Zero(size(std::ranges::max(columns, {}, size)), 3);
        for (int k = 0; k < 3; k++)
            for (int power = 0; power < columns[k].size(); power++)
                coefficients(power, k) = columns[k][power] * std::pow(1 / DEGREE, power);
        return tabulated(coefficients, STALL_ANGLE, fine_angles());
    }

    static PolarTable breukels(const Value &info) {
        Eigen::Matrix<double, 4, 3> coefficients;
        check(vsm_breukels_polynomial(info["t"].number(), info["kappa"].number(),
                                      coefficients.data()));
        return tabulated(coefficients, STALL_ANGLE, fine_angles());
    }

    static PolarTable inviscid() {
        Eigen::Matrix<double, 2, 3> coefficients = Eigen::Matrix<double, 2, 3>::Zero();
        coefficients(1, 0) = 2 * M_PI;
        return tabulated(coefficients, INFINITY, Eigen::Vector2d(-M_PI, M_PI));
    }

    Airfoil neuralfoil(const Value &info) {
        SweepSettings settings = sweep;
        settings.n_crit = info["n_crit"].number(9);
        settings.xtr_upper = info["xtr_upper"].number(1);
        settings.xtr_lower = info["xtr_lower"].number(1);
        Value size = info["model_size"];
        return swept(networks[size.given() ? size.text() : "large"],
                     read_contour(path(info["dat_file_path"])), sampled_angles(),
                     VectorXd::Zero(1), reynolds(), settings);
    }

    Airfoil leadingfoil(const Value &info) const {
        VectorXd alpha = sampled_angles();
        InflatableProfile profile{
            info["t"].number(), info["eta"].number(), info["kappa"].number(),
            info["delta"].number(), info["lambda"].number(), info["phi"].number(0.65)};
        AirfoilCoefficients found = vsm::leadingfoil(profile, alpha, reynolds());
        return {{alpha, VectorXd::Zero(1), found.cl, found.cd, found.cm},
                {}, vsm::leadingfoil_knows(profile, reynolds())};
    }

    /// The angles of attack [rad] that networks are evaluated at.
    VectorXd sampled_angles() const {
        Value range = airfoils["alpha_range"];
        if (!range.given()) return angles(-180, 180, 1);
        std::vector<double> parts = range.numbers();
        if (parts.size() != 3) range.refuse("must be [first, last, step]");
        return angles(parts[0], parts[1], parts[2]);
    }

    double reynolds() const { return airfoils["reynolds"].number(1e6); }

    Value airfoils;
    Path directory;
    Networks &networks;
    SweepSettings sweep;
};

/// The rows of the table `block`, as what gives the value of a row under a header.
std::vector<std::function<Value(const char *)>> rows_of(const Document &document,
                                                        const char *block) {
    Value table = document[block];
    if (!table.given()) table.refuse("is not there");
    std::vector<std::string> headers = table["headers"].texts();
    std::vector<std::function<Value(const char *)>> rows;
    for (const Value &row : table["data"].items()) {
        std::vector<Value> values = row.items();
        if (values.size() != headers.size()) row.refuse("must have a value for every header");
        rows.push_back([=](const char *header) {
            auto found = std::ranges::find(headers, header);
            if (found == headers.end()) table.refuse(std::string("has no column ") + header);
            return values[found - headers.begin()];
        });
    }
    return rows;
}

Sections read_sections(const Path &path, Networks &networks, const Settings &settings) {
    Document document = read_document(path);
    AirfoilReader reader(document, path.parent_path(), networks, settings.sweep);
    std::map<int, std::shared_ptr<const Airfoil>> airfoils;
    for (const auto &row : rows_of(document, "wing_airfoils"))
        airfoils[row("airfoil_id").integer()] =
            std::make_shared<Airfoil>(reader.read(row("type"), row("info_dict")));
    auto rows = rows_of(document, "wing_sections");
    Sections sections{Matrix3Xd(3, rows.size()), Matrix3Xd(3, rows.size()), {}};
    for (const auto &row : rows) {
        int k = sections.size();
        sections.le.col(k) << row("LE_x").number(), row("LE_y").number(), row("LE_z").number();
        sections.te.col(k) << row("TE_x").number(), row("TE_y").number(), row("TE_z").number();
        auto found = airfoils.find(row("airfoil_id").integer());
        if (found == airfoils.end()) row("airfoil_id").refuse("is of no row of wing_airfoils");
        sections.airfoils.push_back(found->second);
    }
    return sections;
}

/// Slices of an .obj file. One much thicker than the others, as at a closing tip, has the airfoil
/// of the nearest that is not.
Sections slice(const SurfaceMesh &mesh, const NeuralFoil &network, const Settings &settings) {
    constexpr double MAX_THICKNESS = 2; ///< of a section over the median
    int n_wanted = settings.n_sections ? settings.n_sections : settings.n_panels + 1;
    std::vector<MeshSection> slices = sections_along(
        {settings.rotation * mesh.vertices, mesh.faces}, n_wanted, settings.n_bins,
        settings.wingtip_distance);
    std::vector<Contour> contours;
    std::vector<double> thickness;
    for (const MeshSection &section : slices) {
        contours.push_back(shrink_wrap(section.contour, settings.sweep.wrap));
        thickness.push_back(contours.back().y.cwiseAbs().maxCoeff());
    }
    std::vector<double> sorted = thickness;
    std::ranges::sort(sorted);
    int n = slices.size();
    double median = (sorted[(n - 1) / 2] + sorted[n / 2]) / 2;
    std::vector<int> valid;
    for (int k = 0; k < n; k++)
        if (thickness[k] <= MAX_THICKNESS * median) valid.push_back(k);
    std::map<int, std::shared_ptr<const Airfoil>> airfoils;
    Sections sections{Matrix3Xd(3, n), Matrix3Xd(3, n), {}};
    for (int k = 0; k < n; k++) {
        sections.le.col(k) = slices[k].le, sections.te.col(k) = slices[k].te;
        int own = std::ranges::min(valid, {}, [&](int other) { return std::abs(other - k); });
        auto &airfoil = airfoils[own];
        if (!airfoil)
            airfoil = std::make_shared<Airfoil>(swept(
                network, contour_of(fit_kulfan(contours[own]).parameters), settings.alpha,
                settings.delta, settings.reynolds, settings.sweep));
        sections.airfoils.push_back(airfoil);
    }
    return sections;
}

/// Put the sections in order from +y to -y.
void order(Sections &sections) {
    int last = sections.size() - 1;
    if (last < 1) throw std::invalid_argument("the aerodynamic geometry needs two sections");
    if (sections.le(1, 0) >= sections.le(1, last)) return;
    sections.le = sections.le.rowwise().reverse().eval();
    sections.te = sections.te.rowwise().reverse().eval();
    std::ranges::reverse(sections.airfoils);
}

/// The edges of panels laid over given sections, each between the one at `left` and the next, at
/// `weight` on the first.
struct Laid {
    Matrix3Xd le, te;
    std::vector<int> left;
    std::vector<double> weight;
    int size() const { return left.size(); }
};

/// The sections of `n_panels` laid by `law` over those given, or with none these themselves.
Laid lay(const Matrix3Xd &le, const Matrix3Xd &te, int n_panels,
         const std::optional<SectionLaw> &law) {
    int n = le.cols();
    if (!law) {
        Laid laid{le, te, {}, {}};
        for (int k = 0; k < n; k++)
            laid.left.push_back(std::min(k, n - 2)), laid.weight.push_back(k < n - 1 ? 1 : 0);
        return laid;
    }
    int n_sections = n_panels + 1;
    Laid laid{Matrix3Xd(3, n_sections), Matrix3Xd(3, n_sections), std::vector<int>(n_sections),
              std::vector<double>(n_sections)};
    check(vsm_refine(n, le.data(), te.data(), n_panels, law->spacing, law->billowing,
                     laid.le.data(), laid.te.data(), laid.left.data(), laid.weight.data()));
    return laid;
}

/// The law by which `settings` lay panels over `n` sections, none where each panel lies between
/// two of them.
std::optional<SectionLaw> law_of(const Settings &settings, int n) {
    return n == settings.n_panels + 1 ? std::nullopt : settings.law;
}

/// How far the edges of the sections `laid` over the struts of `mesh` are from the lines between
/// these.
std::array<Matrix3Xd, 2> off_struts(const AeroMesh &mesh, const Laid &laid,
                                    const Matrix3Xd &strut_le, const Matrix3Xd &strut_te) {
    std::array<Matrix3Xd, 2> offsets = {laid.le, laid.te};
    for (int k = 0; k < laid.size(); k++) {
        int left = mesh.strut_left[k];
        double weight = mesh.strut_weight[k];
        offsets[0].col(k) -= weight * strut_le.col(left) + (1 - weight) * strut_le.col(left + 1);
        offsets[1].col(k) -= weight * strut_te.col(left) + (1 - weight) * strut_te.col(left + 1);
    }
    return offsets;
}

/// The different ones of the values that `of` finds in the polars, rising.
template <typename Of>
VectorXd all_angles(const Sections &sections, std::vector<double> angles, Of &&of) {
    for (const auto &airfoil : sections.airfoils)
        for (double angle : of(airfoil->polar)) angles.push_back(angle);
    return vsm::different_angles(std::move(angles));
}

/// Give the panels between `laid` sections the polars and surfaces of the airfoils there.
void add_airfoils(AeroMesh &mesh, const Sections &sections, const Laid &laid) {
    VectorXd alpha = all_angles(sections, {-M_PI, M_PI},
                                [](const PolarTable &polar) { return polar.alpha; });
    VectorXd delta = all_angles(sections, {}, [](const PolarTable &polar) { return polar.delta; });
    std::map<const Airfoil *, PolarTable> polars;
    for (const auto &airfoil : sections.airfoils)
        if (!polars.contains(airfoil.get()))
            polars.emplace(airfoil.get(), airfoil->polar.at(alpha, delta));
    int n_panels = laid.size() - 1;
    for (auto [table, coefficient] : {std::pair(&mesh.cl, &PolarTable::cl),
                                      std::pair(&mesh.cd, &PolarTable::cd),
                                      std::pair(&mesh.cm, &PolarTable::cm)}) {
        MatrixXd at_sections(laid.size(), alpha.size() * delta.size());
        auto of = [&](int k) {
            return (polars.at(sections.airfoils[k].get()).*coefficient).reshaped().transpose();
        };
        for (int k = 0; k < laid.size(); k++)
            at_sections.row(k) = laid.weight[k] * of(laid.left[k])
                                 + (1 - laid.weight[k]) * of(laid.left[k] + 1);
        *table = (at_sections.topRows(n_panels) + at_sections.bottomRows(n_panels)) / 2;
    }
    mesh.alpha_grid.assign(alpha.begin(), alpha.end());
    if (delta.size() > 1) mesh.deflections.assign(delta.begin(), delta.end());
    auto has_surface = [](const auto &airfoil) { return airfoil->surface != nullptr; };
    if (!std::ranges::all_of(sections.airfoils, has_surface)) return;
    for (int k = 0; k < laid.size(); k++) {
        const auto &left = sections.airfoils[laid.left[k]]->surface;
        const auto &right = sections.airfoils[laid.left[k] + 1]->surface;
        mesh.surfaces.push_back(
            left == right ? left
                          : std::make_shared<SectionAero>(left->blended(*right, laid.weight[k])));
    }
}

/// The rotation and origin of the frame of a `wing` in the world.
std::pair<Matrix3d, Vector3d> frame_of(const KiteSystem &system, const Wing &wing) {
    std::vector<Vector3d> pos = column(system.points, &Point::pos);
    if (wing.body >= 0) {
        const Body &body = system.bodies[wing.body];
        return {quaternion_of(body.quat).toRotationMatrix(), body.pos};
    }
    Vector3d origin = Vector3d::Zero();
    for (auto [point, weight] : wing.origin) origin += weight * pos[point];
    return {fitted_axes(wing, pos), origin};
}

/// The index of the point `name` riding the body of a `wing` at `pos` [m] in its frame, which is
/// added where there is none.
int riding_point(KiteSystem &system, const Wing &wing, const std::string &name,
                 const Vector3d &pos) {
    auto found = std::ranges::find(system.points, name, &Point::name);
    if (found != system.points.end()) return found - system.points.begin();
    auto [axes, origin] = frame_of(system, wing);
    Point point{.name = name, .pos = origin + axes * pos, .wind = wing.wind};
    point.body = wing.body;
    system.points.push_back(point);
    return system.points.size() - 1;
}

/// A point of no mass that rides with `point`, the offset of the panels of a `wing` above it.
int lifted(KiteSystem &system, const Wing &wing, int point) {
    const Point &below = system.points[point];
    Vector3d up = frame_of(system, wing).first.col(2);
    Point above{.name = below.name + "_aero",
                .pos = below.pos + wing.aero_z_offset * up,
                .wind = below.wind};
    above.body = below.body, above.station = below.station;
    system.points.push_back(above);
    return system.points.size() - 1;
}

/// The points at the edges of the struts of the wing `index`: the foremost and the rearmost of
/// each station or, of a rigid wing with fewer than two of them, points of no mass at its
/// outermost sections. Where the panels of a rigid wing lie above its geometry, so do the points
/// their forces act on.
void find_struts(AeroMesh &mesh, KiteSystem &system, int index, const Sections &sections) {
    const Wing wing = system.wings[index];
    std::vector<std::vector<int>> chords = wing.chords;
    if (wing.body >= 0) {
        chords.clear();
        for (const Station &station : system.stations)
            if (station.wing == index) chords.push_back(station.points);
    }
    std::erase_if(chords, [](const std::vector<int> &chord) { return chord.size() < 2; });
    auto [axes, origin] = frame_of(system, wing);
    Vector3d chordwise = axes.col(0);
    auto along = [&](int point) { return chordwise.dot(system.points[point].pos); };
    if (chords.size() >= 2) {
        for (const std::vector<int> &chord : chords) {
            mesh.strut_le.push_back(std::ranges::min(chord, {}, along));
            mesh.strut_te.push_back(std::ranges::max(chord, {}, along));
        }
        if (wing.aero_z_offset != 0)
            for (std::vector<int> *edge : {&mesh.strut_le, &mesh.strut_te})
                for (int &point : *edge) point = lifted(system, wing, point);
        return;
    }
    const std::string &name = wing.name;
    if (wing.body < 0)
        throw std::invalid_argument("the wing " + name + " needs two stations or more, each with "
                                    "a point at its leading and its trailing edge");
    int last = sections.size() - 1;
    for (auto [end, section] : {std::pair("_first_", 0), std::pair("_last_", last)}) {
        mesh.strut_le.push_back(
            riding_point(system, wing, name + end + "le", sections.le.col(section)));
        mesh.strut_te.push_back(
            riding_point(system, wing, name + end + "te", sections.te.col(section)));
    }
}

/// The places of `points` in the frame of a `wing`.
Matrix3Xd seen(const KiteSystem &system, const Wing &wing, const std::vector<int> &points) {
    auto [axes, origin] = frame_of(system, wing);
    Matrix3Xd found(3, points.size());
    for (size_t k = 0; k < points.size(); k++)
        found.col(k) = axes.transpose() * (system.points[points[k]].pos - origin);
    return found;
}

AeroMesh lay_mesh(KiteSystem &system, int index, Sections sections, const Settings &settings) {
    const Wing wing = system.wings[index];
    bool rigid = wing.body >= 0;
    if (rigid) {
        Vector3d origin = wing.geometry_pos_b + wing.aero_z_offset * Vector3d::UnitZ();
        for (Matrix3Xd *edge : {&sections.le, &sections.te})
            *edge = (wing.geometry_axes_b * *edge).colwise() + origin;
    }
    AeroMesh mesh{.inflow_le_frac = INFLOW_LE_FRAC,
                  .spanwise_b = Vector3d::UnitY(),
                  .force_scale = wing.force_scale};
    find_struts(mesh, system, index, sections);
    Matrix3Xd strut_le = seen(system, wing, mesh.strut_le);
    Matrix3Xd strut_te = seen(system, wing, mesh.strut_te);
    int n_struts = strut_le.cols();
    if (strut_le(1, 0) < strut_le(1, n_struts - 1))
        throw std::invalid_argument("the stations of the wing " + wing.name
                                    + " must be in order from +y to -y");
    bool alike = n_struts == sections.size();
    if (!rigid && !alike && !settings.keeps_polars)
        throw std::invalid_argument(
            "the wing " + wing.name + " has " + std::to_string(n_struts) + " struts and its "
            "aerodynamic geometry " + std::to_string(sections.size()) + " sections; "
            "use_prior_polar: true lays the airfoils of these over the span");
    auto laid_over = [&](const Matrix3Xd &le, const Matrix3Xd &te) {
        return lay(le, te, settings.n_panels, law_of(settings, le.cols()));
    };
    Laid shape = rigid ? laid_over(sections.le, sections.te) : laid_over(strut_le, strut_te);
    Laid airfoils = rigid || (alike && !settings.keeps_polars)
                        ? shape
                        : laid_over(sections.le, sections.te);
    if (airfoils.size() != shape.size())
        throw std::invalid_argument("UNCHANGED panels need as many struts as sections");
    add_airfoils(mesh, sections, airfoils);
    mesh.leadingfoil_knows = std::ranges::all_of(
        sections.airfoils, [](const auto &airfoil) { return airfoil->leadingfoil_knows; });
    mesh.chord_weight.assign(shape.size() - 1, 0.5);
    mesh.strut_left.resize(shape.size()), mesh.strut_weight.resize(shape.size());
    check(vsm_follow_sections(n_struts, strut_le.data(), strut_te.data(), shape.size(),
                              shape.le.data(), shape.te.data(), mesh.strut_left.data(),
                              mesh.strut_weight.data()));
    std::array<Matrix3Xd, 2> offsets = off_struts(mesh, shape, strut_le, strut_te);
    mesh.le_offset_b = offsets[0], mesh.te_offset_b = offsets[1];
    if (!rigid) mesh.law = law_of(settings, n_struts);
    return mesh;
}

/// Give a rigid `wing` the centre and inertia of its mass, as it is spread over `mesh`, where the
/// structure leaves them open.
void weigh(KiteSystem &system, const Wing &wing, const SurfaceMesh &mesh) {
    if (wing.body < 0 || wing.has_inertia) return;
    Body &body = system.bodies[wing.body];
    UnitMass unit = unit_mass_of(mesh);
    body.inertia = symmetric(body.mass * wing.geometry_axes_b * unit.inertia
                             * wing.geometry_axes_b.transpose());
    if (!wing.has_centre)
        body.com_offset = wing.geometry_pos_b + wing.geometry_axes_b * unit.centre;
}

/// The geometry that the settings at `settings_path` name: beside them, whatever directory they
/// give, if it is not where they say.
Path named_geometry(const Settings &settings, const Path &settings_path) {
    Path name = settings.geometry.empty() ? settings.obj : settings.geometry;
    if (name.empty())
        throw std::invalid_argument("neither the project nor its VSM settings name the wing's "
                                    "aerodynamic geometry");
    Path there = settings_path.parent_path() / name;
    return std::filesystem::exists(there) ? there
                                          : settings_path.parent_path() / name.filename();
}

} // namespace

std::optional<SectionLaw> section_law(const Value &named) {
    Value name = named["spanwise_panel_distribution"];
    const std::map<std::string, int> spacings = {{"LINEAR", VSM_UNIFORM},
                                                 {"COSINE", VSM_COSINE},
                                                 {"SPLIT_PROVIDED", VSM_SPLIT},
                                                 {"BILLOWING", VSM_SPLIT}};
    std::string distribution = name.text();
    if (distribution == "UNCHANGED") return {};
    if (!spacings.contains(distribution))
        name.refuse("is " + distribution
                    + ", none of LINEAR, COSINE, SPLIT_PROVIDED, UNCHANGED, BILLOWING");
    double billowing = named["billowing_percentage"].number(0) / 100;
    return SectionLaw{spacings.at(distribution), distribution == "BILLOWING" ? billowing : 0};
}

std::array<Matrix3Xd, 2> lay_offsets(const AeroMesh &mesh, const Matrix3Xd &strut_le,
                                     const Matrix3Xd &strut_te) {
    return off_struts(mesh, lay(strut_le, strut_te, mesh.n_panels(), mesh.law), strut_le,
                      strut_te);
}

void check_mesh(const Wing &wing) {
    if (wing.aero_mode == AeroMode::PRESSURE && wing.mesh
        && (wing.body >= 0 || wing.mesh->surfaces.empty()))
        throw std::invalid_argument("the aero mode pressure needs a wing of points and the surface "
                                    "of its struts' sections");
}

void add_mesh(KiteSystem &system, const std::string &geometry, const std::string &settings_path,
              const std::string &directory) {
    Networks networks(directory);
    for (size_t index = 0; index < system.wings.size(); index++) {
        const Wing &wing = system.wings[index];
        bool needs_mesh = !wing.mesh && wing.flies_by_panels();
        if (!needs_mesh && (wing.body < 0 || wing.has_inertia)) continue;
        Settings settings = read_settings(settings_path, index);
        Path path = geometry.empty() ? named_geometry(settings, settings_path) : Path(geometry);
        std::optional<SurfaceMesh> surface;
        if (path.extension() == ".obj") {
            surface = read_obj(path.string());
            weigh(system, wing, *surface);
        }
        if (!needs_mesh) continue;
        Sections sections = surface ? slice(*surface, networks[settings.model_size], settings)
                                    : read_sections(path, networks, settings);
        order(sections);
        AeroMesh mesh = lay_mesh(system, index, std::move(sections), settings);
        mesh.solver = settings.solver;
        mesh.live = {settings.live_offsets, settings.sweep.n_crit, settings.sweep.xtr_upper,
                     settings.sweep.xtr_lower};
        system.wings[index].mesh = std::move(mesh);
        check_mesh(system.wings[index]);
    }
}

void add_project_mesh(KiteSystem &system, const std::string &project,
                      const std::string &networks) {
    Document document = read_document(project);
    Value files = document["system"];
    auto named = [&](const char *entry) {
        Value file = files[entry];
        return file.given() ? (Path(project).parent_path() / file.text()).string() : "";
    };
    std::string geometry = named("aero_geometry"), settings = named("vsm_settings");
    if (!geometry.empty() || !settings.empty()) add_mesh(system, geometry, settings, networks);
}

} // namespace symawe
