/// Holds the compiled networks to the equations they were written as: every kernel evaluated by
/// CasADi itself, and the tangents carried through by its forward mode, stage by stage.
///
///     test_equations <directory of the V3 kite> <its conditions, unzipped>
///                    <directory of NeuralFoil's networks>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>

#include "chain.hpp"
#include "integrator.hpp"
#include "kernel.hpp"
#include "live_sections.hpp"
#include "structure.hpp"
#include "wiring.hpp"

using namespace symawe;
using namespace vsm;

namespace {

int n_failed = 0;

void check(bool holds, const std::string &what) {
    if (holds) return;
    std::cerr << "FAILED: " << what << "\n";
    n_failed++;
}

template <typename Call>
void check_refused(Call call, const std::string &message, const std::string &what) {
    try {
        call();
    } catch (const std::exception &error) {
        check(std::string(error.what()).find(message) != std::string::npos,
              what + " is refused for another reason: " + error.what());
        return;
    }
    check(false, what + " is not refused");
}

/// Field values and their derivative in one direction.
struct Dual {
    std::vector<MatrixXd> value, tangent;
};

casadi::DM dm(const VectorXd &numbers) {
    return casadi::DM(std::vector<double>(numbers.begin(), numbers.end()));
}

VectorXd numbers_of(const casadi::DM &column) {
    std::vector<double> numbers = casadi::DM::densify(column).nonzeros();
    return Eigen::Map<VectorXd>(numbers.data(), numbers.size());
}

std::map<std::string, KernelFunctions> made; ///< of the kernels met, by name

const KernelFunctions &functions_of(const compiled_kernel &kernel) {
    auto found = made.find(kernel.name);
    if (found != made.end()) return found->second;
    for (const Kernel &written : registry())
        if (written.name == kernel.name)
            return made.emplace(kernel.name, KernelFunctions(written)).first->second;
    throw std::invalid_argument(std::string("no equations of ") + kernel.name);
}

void run(const Network &net, const Apply &stage, Dual &fields) {
    const casadi::Function &function = functions_of(*stage.kernel).values;
    casadi::Function forward = function.forward(1);
    for (int i = 0; i < stage.count; i++) {
        std::vector<double> in, direction, constants;
        auto append = [](std::vector<double> &to, const VectorXd &column) {
            to.insert(to.end(), column.begin(), column.end());
        };
        for (const Source &source : stage.inputs) {
            int from = net.index_of(source.field);
            append(in, fields.value[from].col(source.columns[i]));
            append(direction, fields.tangent[from].col(source.columns[i]));
        }
        for (const Constant &constant : stage.constants)
            append(constants, constant.source
                                  ? fields.value[net.index_of(constant.source->field)]
                                        .col(constant.source->columns[i])
                                        .eval()
                                  : constant.columns.col(i).eval());
        casadi::DM still = casadi::DM::zeros(constants.size(), 1);
        std::vector<casadi::DM> given{in, constants};
        casadi::DM out = function(given)[0];
        VectorXd value = numbers_of(out);
        VectorXd tangent = numbers_of(
            forward(std::vector<casadi::DM>{in, constants, out, direction, still})[0]);
        int first = 0;
        for (int k = 0; k < stage.kernel->n_outputs; k++) {
            int size = stage.kernel->outputs[k].size;
            for (const Target &target : stage.outputs[k]) {
                int to = net.index_of(target.field), column = target.columns[i];
                fields.value[to].col(column) += target.weights[i] * value.segment(first, size);
                fields.tangent[to].col(column) += target.weights[i] * tangent.segment(first, size);
            }
            first += size;
        }
    }
}

void run(const Network &, const Combine &stage, Dual &fields) {
    for (auto [source, target, weight] : stage.entries) {
        fields.value[stage.target].col(target) += weight * fields.value[stage.source].col(source);
        fields.tangent[stage.target].col(target) +=
            weight * fields.tangent[stage.source].col(source);
    }
}

/// The first grid value of the cell that holds `at`.
size_t cell_of(const std::vector<double> &grid, double at) {
    size_t cell = 0;
    while (cell + 2 < grid.size() && at >= grid[cell + 1]) cell++;
    return cell;
}

/// The coefficients of 1, u, v and u v solved for from the corners of each table's cell.
void run(const Network &, const Lookup &stage, Dual &fields) {
    const auto &[grid, tables, second] = stage.tables;
    MatrixXd &numbers = fields.value[stage.target];
    int n_corners = second.empty() ? 2 : 4;
    for (int column = 0; column < numbers.cols(); column++) {
        size_t u = cell_of(grid, fields.value[stage.sources[0]](0, column)), v = 0;
        if (!second.empty()) v = cell_of(second, fields.value[stage.sources[1]](0, column));
        MatrixXd corners(n_corners, n_corners), values(n_corners, tables.size());
        for (int corner = 0; corner < n_corners; corner++) {
            size_t i = u + corner % 2, j = v + corner / 2;
            Eigen::RowVector2d line(1, grid[i]);
            if (second.empty())
                corners.row(corner) = line;
            else
                corners.row(corner) << line, second[j] * line;
            for (size_t k = 0; k < tables.size(); k++)
                values(corner, k) = tables[k](column, j * grid.size() + i);
        }
        numbers.col(column) += corners.fullPivLu().solve(values).reshaped();
    }
}

/// The network at the state `x` and parameters `p`, side by side in `given`, and its derivative
/// in the `direction` of both.
Dual run(const Network &net, const VectorXd &given, const VectorXd &direction) {
    Dual fields;
    for (const Field &field : net.fields) {
        bool is_given = field.offset + field.extent() <= given.size();
        fields.value.push_back(is_given ? field.read(given.data()) : field.base);
        fields.tangent.push_back(is_given ? field.read(direction.data())
                                          : MatrixXd::Zero(field.size, field.count));
    }
    for (const Stage &stage : net.stages)
        std::visit([&](const auto &one) { run(net, one, fields); }, stage);
    return fields;
}

VectorXd stacked(const Network &net, const std::vector<std::string> &names,
                 const std::vector<MatrixXd> &fields) {
    std::vector<double> all;
    for (const std::string &name : names) {
        const MatrixXd &field = fields[net.index_of(name)];
        all.insert(all.end(), field.data(), field.data() + field.size());
    }
    return Eigen::Map<VectorXd>(all.data(), all.size());
}

double gap(const VectorXd &found, const VectorXd &expected) {
    double scale = expected.cwiseAbs().maxCoeff();
    return scale ? (found - expected).cwiseAbs().maxCoeff() / scale : found.norm();
}

VectorXd noise(int n, unsigned seed) {
    std::mt19937 generator(seed);
    std::normal_distribution<double> normal;
    return VectorXd::NullaryExpr(n, [&] { return normal(generator); });
}

/// The compiled rate at `x`, `p` and its derivatives against the equations, and the same
/// without any of the kinds of idle stages that add nothing there, `resting`.
void check_network(const std::string &name, const Network &net, const VectorXd &x,
                   const VectorXd &p, const std::vector<std::vector<std::string>> &others = {},
                   Resting resting = 0) {
    SteppingPlan plan(net);
    VectorXd given(x.size() + p.size()), direction = noise(given.size(), 1);
    given << x, p;
    direction.tail(p.size()).array() *= p.array().abs() + 1;
    std::vector<std::string> state = net.names_of("x."), parameters = net.names_of("p."),
                             rate = net.names_of("d."), all = state;
    all.insert(all.end(), parameters.begin(), parameters.end());

    Integrator flight(std::make_shared<SteppingPlan>(net));
    flight.use(p.data());
    VectorXd found = Eigen::Map<const VectorXd>(flight.rate(x.data()), x.size());
    Dual expected = run(net, given, direction);
    check(gap(found, stacked(net, rate, expected.value)) < 1e-8, name + ": rate");

    // the rate leaves out the stages that lead to nothing but outputs
    plan.network.reset(flight.values());
    plan.network.run(range(net.stages.size()), flight.values());
    std::vector<std::vector<std::string>> targets = {rate};
    targets.insert(targets.end(), others.begin(), others.end());
    for (const std::vector<std::string> &to : targets) {
        Derivative derivative(net, all, to);
        Numbers pool = derivative.pool();
        derivative.evaluate(plan.network, flight.values(), pool.data());
        VectorXd slope = derivative.matrix(pool.data()) * direction;
        double off = gap(slope, stacked(net, to, expected.tangent));
        check(off < 1e-11, name + ": derivative of " + to[0] + ", by " + std::to_string(off * 1e12)
                               + "e-12");
    }
    VectorXd by_state = flight.jacobian() * direction.head(x.size());
    direction.tail(p.size()).setZero();
    check(gap(by_state, stacked(net, rate, run(net, given, direction).tangent)) < 1e-11,
          name + ": Jacobian");
    for (Resting left_out = 1; left_out <= resting; left_out++) {
        if (left_out & ~resting) continue;
        flight.resting = left_out;
        std::string without = " without the idle stages " + std::to_string(left_out);
        check(Eigen::Map<const VectorXd>(flight.rate(x.data()), x.size()) == found,
              name + ": rate" + without);
        check(gap(flight.jacobian() * direction.head(x.size()), by_state) < 1e-14,
              name + ": Jacobian" + without);
    }
}

void check_system(const std::string &name, const KiteSystem &system) {
    Network net = wire(system);
    auto [x0, p0] = initial_values(system, net);
    VectorXd x = Eigen::Map<VectorXd>(x0.data(), x0.size());
    VectorXd p = Eigen::Map<VectorXd>(p0.data(), p0.size());
    x += 1e-3 * noise(x.size(), 0);
    const Field &vel = net.field("x.vel");
    x.segment(vel.offset, vel.extent()) += noise(vel.extent(), 3);
    std::vector<std::vector<std::string>> others;
    if (!section_fields(system).empty()) {
        std::vector<std::string> solved = net.names_of("p.live_");
        solved.push_back("p.induced_vel");
        for (const std::string &name : net.names_of("p.aero_")) solved.push_back(name);
        for (const std::string &name : solved) {
            const Field &field = net.field(name);
            p.segment(field.offset - x.size(), field.extent()) += noise(field.extent(), 2);
        }
        others.push_back(section_fields(system));
        others.push_back({"aero_force_b"});
        std::vector<std::string> held;
        for (const auto &[field, parameter] : held_fields(system)) held.push_back(field);
        if (!held.empty()) others.push_back(held);
    }
    if (!system.wings.empty()) {
        others.push_back({"acc"});
        others.push_back({"course", "turn_acc", "angle_of_attack"});
    }
    const Environment &air = system.environment;
    bool uniform = air.wind_field == WindField::PROFILE
                   && air.profile_law.number == CONSTANT_PROFILE;
    bool confined = std::ranges::any_of(system.points, [](const Point &point) {
        return point.fix_static.number > 0.5 || point.fix_sphere.number > 0.5;
    });
    check_network(name, net, x, p, others, uniform << WIND_PROFILE | !confined << CONFINEMENT);
}

/// The V3 with what else its points, winches and air can do.
void check_choices(const KiteSystem &v3) {
    for (int law = 0; law <= 3; law++) {
        KiteSystem system = v3;
        system.environment.profile_law = law;
        check_system("V3 in the wind of law " + std::to_string(law), system);
    }
    KiteSystem system = v3;
    system.environment.wind_field = WindField::PER_POINT;
    for (size_t k = 0; k < system.points.size(); k++) {
        system.points[k].wind = noise(3, k);
        system.points[k].fix_sphere = k % 5 == 0;
    }
    for (size_t k = 0; k < system.segments.size(); k += 3) {
        system.segments[k].law = {"force_over_strain"};
        system.segments[k].table = {{-1, 0, 0.01, 0.02 + 0.001 * k}, {-1, 0, 200, 900}};
    }
    for (size_t k = 1; k < system.segments.size(); k += 3) system.segments[k].sags = true;
    for (Winch &winch : system.winches) {
        winch.law = {"CascadedLengthWinch",
                     {{"v_max", {5}}, {"position_gain", {2}}, {"velocity_gain", {30}}}};
        winch.brake = false;
    }
    check_system("V3 in a wind per point, its winches cascaded, some lines by a law and some "
                 "sagging", system);
}

/// The V3 with its aerodynamics held, and with the corrections for its motion.
void check_aerodynamics(const KiteSystem &v3) {
    KiteSystem held = v3, unsteady = v3;
    held.wings[0].aero_mode = AeroMode::DIRECT;
    check_system("V3 with held forces", held);
    unsteady.wings[0].wagner = unsteady.wings[0].flow_curvature = true;
    unsteady.wings[0].apparent_mass_share = 1;
    check_system("V3 in unsteady flow", unsteady);
    KiteSystem loaded = v3;
    loaded.wings[0].mesh->solver.leg_force = true;
    loaded.wings[0].mesh->solver.span_friction = 1.81e-5;
    check_system("V3 with forces on its vortices' legs and friction along its span", loaded);
}

/// The V3 with polars over the deflection of flaps, some of points and some of bodies.
void check_flaps(const KiteSystem &v3, const std::string &networks) {
    KiteSystem system = v3;
    AeroMesh &mesh = *system.wings[0].mesh;
    mesh.deflections = {-0.3, 0, 0.2};
    for (MatrixXd *table : {&mesh.cl, &mesh.cd, &mesh.cm}) {
        MatrixXd plain = *table;
        table->resize(plain.rows(), 3 * plain.cols());
        *table << 0.8 * plain, plain, 1.1 * plain;
    }
    for (int k = 0; k < 2; k++)
        system.bodies.push_back({.name = std::to_string(k), .pos = system.points[k + 1].pos,
                                 .quat = Vector4d(1, 0.1 * k, 0.2, 0).normalized(), .mass = 1,
                                 .inertia = {1, 1, 1, 0, 0, 0}});
    int hinge = mesh.strut_te[2];
    system.flaps = {{.name = "points", .points = {mesh.strut_le[2], hinge, mesh.strut_te[3]}},
                    {.name = "bodies", .points = {}, .body_a = 0, .body_b = 1}};
    check_system("V3 with flaps", system);
    system.wings[0].aero_mode = AeroMode::PRESSURE;
    system.wings[0].chords = {{mesh.strut_le[1], hinge, mesh.strut_te[1]}};
    VectorXd alpha{{-1, 0, 0.3, 1}}, delta{{-0.2, 0.1}};
    MatrixXd x(6, 2), y(6, 2);
    x << 1, 1, 0.6, 0.6, 0.2, 0.2, 0, 0, 0.3, 0.3, 0.7, 0.7;
    y << 0, 0.01, 0.05, 0.05, 0.08, 0.08, 0, 0, -0.03, -0.03, -0.02, -0.01;
    for (size_t strut = 0; strut < mesh.strut_le.size(); strut++)
        mesh.surfaces.push_back(std::make_shared<SectionAero>(
            alpha, delta, x, y, noise(48, strut).reshaped(6, 8), 0.01 * MatrixXd::Ones(6, 8)));
    mesh.solver.leg_force = true;
    check_system("V3 flown by the pressure on its surface", system);
    use_live_polars(system, networks, "xxsmall");
    check_system("V3 with live polars", system);
    for (int n_samples : {17, 33, 65}) {
        mesh.live.offsets = VectorXd::LinSpaced(n_samples, -0.3, 0.3);
        check_system("V3 with live polars of " + std::to_string(n_samples) + " samples", system);
    }
}

/// The V3's struts as stations: of a rigid wing, every second one turning, or a plate each.
void check_stations(const KiteSystem &v3) {
    const AeroMesh &mesh = *v3.wings[0].mesh;
    KiteSystem rigid = v3, plates = v3;
    rigid.wings[0].body = 0;
    Vector3d middle = v3.points[mesh.strut_le[mesh.strut_le.size() / 2]].pos;
    rigid.bodies.push_back({.name = "wing", .pos = middle, .quat = {1, 0, 0, 0}, .mass = 12,
                            .inertia = {10, 4, 12, 0, 1, 0}, .com_offset = {0.1, 0, 0.2}});
    for (size_t strut = 0; strut < mesh.strut_le.size(); strut++) {
        std::vector<int> points = {mesh.strut_le[strut], mesh.strut_te[strut]};
        Vector3d le = v3.points[points[0]].pos, te = v3.points[points[1]].pos;
        Station station{.name = std::to_string(strut), .points = points, .turns = strut % 2 == 0,
                        .leading_edge = le - middle, .chord = te - le,
                        .spanwise = Vector3d::UnitY(), .twist = 0.05, .moment_frac = 0.25,
                        .stiffness = 30, .mass = 0.1, .area = 2};
        for (int k : points) rigid.points[k].body = 0, rigid.points[k].station = strut;
        rigid.stations.push_back(station);
        station.turns = false, station.points.resize(1);
        plates.stations.push_back(station);
    }
    check_system("V3 as a rigid wing", rigid);
    rigid.wings[0].aero_mode = AeroMode::DIRECT;
    rigid.wings[0].drag_frac = 0.7;
    check_system("V3 as a rigid wing that holds its forces", rigid);
    rigid.wings[0].aero_mode = AeroMode::LINEARIZED;
    check_system("V3 as a linearized wing", rigid);
    plates.wings[0].aero_mode = AeroMode::PLATE;
    plates.wings[0].plate = {{-4, -0.2, 0.3, 4}, {0, -0.5, 1.2, 0}, {1, 0.1, 0.2, 1}};
    check_system("V3 of plates", plates);
}

/// The V3 of tubes with every model of a tube, and soft ones.
void check_tubes(const KiteSystem &v3) {
    for (const char *model : {"timoshenko", "timoshenko_energy", "elastic", "elastic_energy"})
        for (Softening softening : {Softening::NONE, Softening::ARCTANGENT,
                                    Softening::EXPONENTIAL, Softening::POWER}) {
            KiteSystem system = v3;
            for (Tube &tube : system.tubes) {
                tube.law = {model};
                tube.torsion_law = tube.bending_law = {softening, 40, 10, 2, 1};
            }
            check_system(std::string("V3 of tubes, model ") + model + ", softening "
                             + std::to_string(int(softening)),
                         system);
        }
}

/// The V3 with fabric between its struts, cut too small in one bay and too large in the next.
void check_fabric(const KiteSystem &v3) {
    KiteSystem system = v3;
    const AeroMesh &mesh = *v3.wings[0].mesh;
    for (size_t strut = 0; strut + 1 < mesh.strut_le.size(); strut++) {
        std::array<int, 3> corners = {mesh.strut_le[strut], mesh.strut_te[strut],
                                      mesh.strut_te[strut + 1]};
        auto side = [&](int from, int to) {
            return (v3.points[corners[to]].pos - v3.points[corners[from]].pos).norm();
        };
        system.faces.push_back({.name = std::to_string(strut),
                                .points = corners,
                                .rest_lengths = (strut % 2 ? 1.03 : 0.97)
                                                * Vector3d(side(0, 1), side(1, 2), side(2, 0)),
                                .stiffness = 1e4,
                                .poisson_ratio = 0.3,
                                .damping = 5,
                                .areal_density = 0.2});
    }
    check_system("V3 with fabric", system);
}

/// No kernel with derivatives was left out of the systems above.
void check_all_kernels_met() {
    for (const Kernel &kernel : registry())
        if (kernel.derivatives != Derivatives::NEVER_TAKEN)
            check(made.contains(kernel.name), "the kernel " + kernel.name + " is in no system");
}

/// `n` links hanging from the anchor, a little shaken.
void check_chain(int n) {
    VectorXd x = 0.1 * noise(6 * n, 0);
    for (int k = 0; k < n; k++) x[3 * k + 2] -= k + 1;
    check_network("a kernel of its own", chain(n), x, VectorXd(0));
}

/// Numbers in the Jacobian of a chain of `n` links and the products that find them, per link.
std::pair<double, double> work_per_link(int n) {
    Network net = chain(n);
    Program program = differentiate(net, net.names_of("x."), net.names_of("d."));
    return {program.entries.size() / double(n), program.products[0].count() / double(n)};
}

void check_work_grows_linearly() {
    auto [few_entries, few_products] = work_per_link(100);
    auto [many_entries, many_products] = work_per_link(1000);
    check(many_entries < 1.05 * few_entries, "the Jacobian grows with the number of links");
    check(many_products < 1.05 * few_products, "its products grow with the number of links");
}

/// Sums of columns, in each arrangement that the engine takes in runs and in none, against the
/// sums themselves.
void check_sums() {
    int n = 21;
    std::mt19937 random(1);
    std::uniform_real_distribution<double> weight(-1, 1);
    std::map<std::string, Combination> arrangements;
    for (int k = 0; k < n; k++) {
        arrangements["one column to every column"].push_back({3, k, weight(random)});
        arrangements["every column to its own"].push_back({k, k, weight(random)});
        arrangements["every column to one"].push_back({k, 5, weight(random)});
        arrangements["every other column"].push_back({(2 * k) % n, k, weight(random)});
        arrangements["columns in no order"].push_back({(7 * k + 2) % n, (5 * k) % n, 1});
        arrangements["columns of several"].push_back({k, k / 4, weight(random)});
        arrangements["columns of several"].push_back({(k + 1) % n, k / 4, weight(random)});
    }
    MatrixXd from = MatrixXd::Random(3, n);
    Network net;
    net.add_field("from", 3, n, from);
    for (const auto &[name, entries] : arrangements) {
        net.add_field(name, 3, n);
        net.combine(name, "from", entries);
    }
    CompiledNetwork compiled(net, net.field("from").extent());
    Numbers values = compiled.values();
    compiled.run(range(net.stages.size()), values.data());
    for (const auto &[name, entries] : arrangements) {
        MatrixXd sums = MatrixXd::Zero(3, n);
        for (const Entry &entry : entries)
            sums.col(entry.target) += entry.weight * from.col(entry.source);
        double gap = (net.field(name).read(values.data()) - sums).cwiseAbs().maxCoeff();
        check(gap < 1e-14, "sums of " + name + ", off by " + std::to_string(gap));
    }
}

void check_refusals() {
    const Kernel again = registry().front();
    check_refused([&] { Define{again}; }, again.name, "a second kernel of one name");
    Network net;
    for (const char *name : {"x.pos", "x.vel", "d.vel", "d.pos"})
        net.add_field(name, 3, 2, {}, Order::COLUMNS);
    check_refused([&] { SteppingPlan{net}; }, "in the order of x",
                  "a network with its rates out of order");
}

std::string read_text(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

} // namespace

int main(int, char **arguments) {
    std::string directory = arguments[1], conditions = read_text(arguments[2]);
    std::string settings = read_text(directory + "/v3_settings.yml");
    std::string points = read_text(directory + "/v3_structure.yml");
    KiteSystem v3 = read_system(points, settings, conditions);
    check_system("V3", v3);
    check_choices(v3);
    check_aerodynamics(v3);
    check_flaps(v3, arguments[3]);
    check_stations(v3);
    check_fabric(v3);
    check_system("V3 reeling, without a mesh", read_system(points, settings, ""));
    check_tubes(read_system(read_text(directory + "/v3_beam_structure.yml"), settings, ""));
    check_chain(5);
    check_all_kernels_met();
    check_work_grows_linearly();
    check_sums();
    check_refusals();
    return n_failed != 0;
}
