/// Holds the compiled networks to the equations they were written as: every kernel evaluated by
/// CasADi itself, and the tangents carried through by its forward mode, stage by stage.
///
///     test_equations <directory of the V3 kite> <its conditions, unzipped>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

#include "chain.hpp"
#include "integrator.hpp"
#include "kernel.hpp"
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
        for (const MatrixXd &constant : stage.constants) append(constants, constant.col(i));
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

void run(const Network &, const Lookup &stage, Dual &fields) {
    const std::vector<double> &grid = stage.tables.grid;
    MatrixXd &lines = fields.value[stage.target];
    for (int column = 0; column < lines.cols(); column++) {
        double at = fields.value[stage.source](0, column);
        size_t cell = 0;
        while (cell + 2 < grid.size() && at >= grid[cell + 1]) cell++;
        for (size_t k = 0; k < stage.tables.values.size(); k++) {
            const MatrixXd &table = stage.tables.values[k];
            double slope = (table(column, cell + 1) - table(column, cell))
                           / (grid[cell + 1] - grid[cell]);
            lines(2 * k, column) += table(column, cell) - slope * grid[cell];
            lines(2 * k + 1, column) += slope;
        }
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

/// The compiled rate at `x`, `p` and its derivatives against the equations.
void check_network(const std::string &name, const Network &net, const VectorXd &x,
                   const VectorXd &p, const std::vector<std::vector<std::string>> &others = {}) {
    SteppingPlan plan(net);
    VectorXd given(x.size() + p.size()), direction = noise(given.size(), 1);
    given << x, p;
    direction.tail(p.size()).array() *= p.array().abs() + 1;
    std::vector<std::string> state = net.names_of("x."), parameters = net.names_of("p."),
                             rate = net.names_of("d."), all = state;
    all.insert(all.end(), parameters.begin(), parameters.end());

    Integrator flight(std::make_shared<SteppingPlan>(net));
    flight.set_parameters(p.data());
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
    if (system.wing && system.wing->panels()) {
        const Field &induced = net.field("p.induced_vel");
        p.segment(induced.offset - x.size(), induced.extent()) += noise(induced.extent(), 2);
        others.push_back(SECTION_FIELDS);
        others.push_back(STRUT_FORCES);
    }
    if (system.wing) {
        others.push_back({"acc"});
        others.push_back({"course", "turn_acc", "angle_of_attack"});
    }
    check_network(name, net, x, p, others);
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
    for (size_t k = 0; k < system.segments.size(); k += 3)
        system.segments[k].law = {{-1, 0, 0.01, 0.02 + 0.001 * k}, {-1, 0, 200, 900}};
    for (Winch &winch : system.winches) {
        winch.model = WinchModel::CASCADED_LENGTH;
        winch.brake = false;
        winch.max_vel = 5, winch.position_gain = 2, winch.velocity_gain = 30;
    }
    check_system("V3 in a wind per point, its winches cascaded, some lines by a law", system);
}

/// The V3 with its aerodynamics held, and with the corrections for its motion.
void check_aerodynamics(const KiteSystem &v3) {
    KiteSystem held = v3, unsteady = v3;
    held.wing->aero_mode = AeroMode::DIRECT;
    check_system("V3 with held forces", held);
    unsteady.wing->wagner = unsteady.wing->flow_curvature = true;
    unsteady.wing->apparent_mass_share = 1;
    check_system("V3 in unsteady flow", unsteady);
}

/// The V3's struts as stations: of a rigid wing, every second one turning, or a plate each.
void check_stations(const KiteSystem &v3) {
    const AeroMesh &mesh = *v3.wing->mesh;
    KiteSystem rigid = v3, plates = v3;
    rigid.wing->body = 0;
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
    plates.wing->aero_mode = AeroMode::PLATE;
    plates.wing->plate = {{-4, -0.2, 0.3, 4}, {0, -0.5, 1.2, 0}, {1, 0.1, 0.2, 1}};
    check_system("V3 of plates", plates);
}

/// The V3 of tubes with every model of a tube, and soft ones.
void check_tubes(const KiteSystem &v3) {
    for (TubeModel model : {TubeModel::TIMOSHENKO, TubeModel::TIMOSHENKO_ENERGY,
                            TubeModel::ELASTIC, TubeModel::ELASTIC_ENERGY})
        for (Softening softening : {Softening::NONE, Softening::ARCTANGENT,
                                    Softening::EXPONENTIAL, Softening::POWER}) {
            KiteSystem system = v3;
            for (Tube &tube : system.tubes) {
                tube.model = model;
                tube.torsion_law = tube.bending_law = {softening, 40, 10, 2, 1};
            }
            check_system("V3 of tubes, model " + std::to_string(int(model)) + ", softening "
                             + std::to_string(int(softening)),
                         system);
        }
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
    double products = 0;
    for (const Program::Phase &phase : program.phases)
        products += BATCH * (phase.in_a_row + phase.sharing_b) + phase.single;
    return {program.entries.size() / double(n), products / n};
}

void check_work_grows_linearly() {
    auto [few_entries, few_products] = work_per_link(100);
    auto [many_entries, many_products] = work_per_link(1000);
    check(many_entries < 1.05 * few_entries, "the Jacobian grows with the number of links");
    check(many_products < 1.05 * few_products, "its products grow with the number of links");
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
    check_stations(v3);
    check_system("V3 reeling, without a mesh", read_system(points, settings, ""));
    check_tubes(read_system(read_text(directory + "/v3_beam_structure.yml"), settings, ""));
    check_chain(5);
    check_all_kernels_met();
    check_work_grows_linearly();
    check_refusals();
    return n_failed != 0;
}
