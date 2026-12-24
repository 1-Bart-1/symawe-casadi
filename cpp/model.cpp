#include "model.hpp"

#include <Eigen/Geometry>
#include <Eigen/SparseLU>
#include <stdexcept>

namespace symawe {

const Derivative &Model::Planned::get(const Network &network,
                                      const std::vector<std::string> &from,
                                      const std::vector<std::string> &to) const {
    std::call_once(once, [&] { derivative = std::make_unique<Derivative>(network, from, to); });
    return *derivative;
}

Model::Plan::Plan(const KiteSystem &system, std::optional<VortexSettings> settings)
    : network(wire(system)), stepping(std::make_shared<SteppingPlan>(network)),
      initial_state(symawe::initial_state(system, network)),
      initial_parameters(symawe::initial_parameters(system, network)),
      free_points(symawe::free_points(system)) {
    for (const Segment &segment : system.segments)
        segment_points.insert(segment_points.end(), {segment.src, segment.dst});
    segment_winches.assign(system.segments.size(), -1);
    for (size_t k = 0; k < system.winches.size(); k++)
        for (int segment : system.tethers[system.winches[k].tether].segments)
            segment_winches[segment] = k;
    for (const Tube &tube : system.tubes)
        tube_bodies.insert(tube_bodies.end(), {tube.body_a, tube.body_b});
    for (size_t k = 0; k < system.bodies.size(); k++)
        if (!system.bodies[k].fixed) moving_bodies.push_back(k);
    if (!settings) return;
    if (!system.wing || !system.wing->mesh)
        throw std::invalid_argument("a system without an aerodynamic mesh has no circulation");
    const AeroMesh &mesh = *system.wing->mesh;
    vortex = std::make_shared<VortexPlan>(Polars{mesh.alpha_grid, mesh.cl, mesh.cd, mesh.cm},
                                          *settings);
    section_stages = stages_leading_to(network, SECTION_FIELDS);
}

Model::Model(const KiteSystem &system, std::optional<VortexSettings> vortex)
    : plan(std::make_shared<Plan>(system, vortex)), flight(plan->stepping) {
    if (plan->vortex) {
        vortex_wing.emplace(plan->vortex);
        flown_circulation = vortex_wing->circulation;
    }
    start(Eigen::Map<const VectorXd>(initial_state().data(), n_states()), {});
}

void Model::check(const VectorXd &x, const VectorXd &p) const {
    if (x.size() != n_states() || p.size() != n_parameters())
        throw std::invalid_argument("the model has " + std::to_string(n_states()) + " states and "
                                    + std::to_string(n_parameters()) + " parameters, not "
                                    + std::to_string(x.size()) + " and "
                                    + std::to_string(p.size()));
}

/// Take `x` and `p`, with the circulation that belongs to them.
void Model::set(const VectorXd &x, const VectorXd &p) {
    check(x, p);
    flight.set_parameters(p.data());
    if (vortex_wing) solve_circulation(x.data());
}

/// Put the induced velocity and chord weights at the state `x` in the parameters.
void Model::solve_circulation(const double *x) {
    double since = flight.now();
    double *values = flight.values();
    std::copy_n(x, n_states(), values);
    plan->stepping->network.reset(values);
    plan->stepping->network.run(plan->section_stages, values);
    vortex_wing->solve({read("le_b"), read("te_b"), read("inflow_b")});
    network().field("p.induced_vel").write(vortex_wing->induced_velocity(), values);
    network().field("p.chord_weight").write(vortex_wing->chord_weights(), values);
    flight.add_time(Part::CIRCULATION, since);
}

void Model::evaluate(const VectorXd &x, const VectorXd &p) {
    set(x, p);
    double *values = flight.values();
    std::copy_n(x.data(), n_states(), values);
    plan->stepping->network.reset(values);
    plan->stepping->network.run(range(network().stages.size()), values);
}

SparseMatrix Model::evaluated(const Derivative &derivative) {
    Numbers pool = derivative.pool();
    derivative.evaluate(plan->stepping->network, flight.values(), pool.data());
    return derivative.matrix(pool.data());
}

Linearization Model::linearize(const VectorXd &x, const VectorXd &p) {
    evaluate(x, p);
    std::vector<std::string> states = network().names_of("x.");
    Linearization linear{
        evaluated(plan->stepping->jacobian),
        evaluated(plan->rate_by_parameters.get(network(), network().names_of("p."),
                                               network().names_of("d.")))};
    if (!vortex_wing) return linear;
    SparseMatrix sections_by_state =
        evaluated(plan->sections_by_state.get(network(), states, SECTION_FIELDS));
    MatrixXd circulation_by_state = vortex_wing->sensitivity() * sections_by_state;
    // the circulation's parameters lie at the end of them
    int n_solved = circulation_by_state.rows(), n_kept = n_parameters() - n_solved;
    SparseMatrix solved = circulation_by_state.sparseView();
    SparseMatrix response = SparseMatrix(linear.by_parameters.rightCols(n_solved)) * solved;
    linear.by_state += response;
    linear.by_parameters.prune([&](int, int parameter, double) { return parameter < n_kept; });
    return linear;
}

VectorXd Model::find_trim(const VectorXd &x_guess, const VectorXd &p, double tolerance) {
    constexpr int MAX_ITERATIONS = 200;
    check(x_guess, p);
    auto places = [&](const char *name, const Indices &columns) {
        const Field &field = network().field(name);
        Indices found;
        for (int column : columns)
            for (int number = 0; number < field.size; number++)
                found.push_back(field.at(number, column));
        return found;
    };
    auto all = [&](const char *name) { return places(name, range(network().field(name).count)); };
    auto join = [](std::initializer_list<Indices> parts) {
        Indices joined;
        for (const Indices &part : parts) joined.insert(joined.end(), part.begin(), part.end());
        return joined;
    };
    const Indices &bodies = plan->moving_bodies;
    Indices unknown = join({all("x.pos"), all("x.pulley_len"), places("x.body_pos", bodies)});
    Indices balance = join({all("x.vel"), all("x.pulley_vel"), places("x.body_vel", bodies),
                            places("x.body_omega", bodies)});
    Indices attitude = places("x.body_quat", bodies);
    auto quat_of = [&](const VectorXd &x, int k) {
        return Eigen::Quaterniond(x[attitude[4 * k]], x[attitude[4 * k + 1]],
                                  x[attitude[4 * k + 2]], x[attitude[4 * k + 3]]);
    };
    auto set_quat = [&](VectorXd &x, int k, const Eigen::Quaterniond &quat) {
        x[attitude[4 * k]] = quat.w();
        for (int axis = 0; axis < 3; axis++) x[attitude[4 * k + 1 + axis]] = quat.vec()[axis];
    };

    VectorXd x = x_guess;
    for (int place : join({balance, all("x.winch_vel"), all("x.body_vel"), all("x.body_omega")}))
        x[place] = 0;
    int n_turned = bodies.size();
    for (int k = 0; k < n_turned; k++) set_quat(x, k, quat_of(x, k).normalized());
    int n = balance.size();
    Indices row_of(n_states(), -1);
    for (int k = 0; k < n; k++) row_of[balance[k]] = k;
    double left = INFINITY; ///< the largest acceleration
    for (int iteration = 0; iteration <= MAX_ITERATIONS; iteration++) {
        // each column of `motion` is what one unknown does to the state
        std::vector<Eigen::Triplet<double>> motion, kept;
        for (size_t k = 0; k < unknown.size(); k++) motion.emplace_back(unknown[k], k, 1.0);
        for (int k = 0; k < n_turned; k++)
            for (int axis = 0; axis < 3; axis++) {
                Eigen::Quaterniond half(0, 0, 0, 0);
                half.vec()[axis] = 0.5;
                Eigen::Quaterniond turn = quat_of(x, k) * half;
                int column = unknown.size() + 3 * k + axis;
                motion.emplace_back(attitude[4 * k], column, turn.w());
                for (int i = 0; i < 3; i++)
                    motion.emplace_back(attitude[4 * k + 1 + i], column, turn.vec()[i]);
            }
        for (int place = 0; place < n_states(); place++)
            if (row_of[place] >= 0) kept.emplace_back(row_of[place], place, 1.0);
        SparseMatrix unknowns_to_state(n_states(), n), balance_rows(n, n_states());
        unknowns_to_state.setFromTriplets(motion.begin(), motion.end());
        balance_rows.setFromTriplets(kept.begin(), kept.end());

        SparseMatrix by_state = linearize(x, p).by_state;
        VectorXd rate = Eigen::Map<const VectorXd>(
            flight.values() + plan->stepping->rate_offset, n_states());
        VectorXd residual = balance_rows * rate;
        if (!residual.allFinite()) break;
        left = residual.size() ? residual.cwiseAbs().maxCoeff() : 0;
        if (left < tolerance) return x;
        SparseMatrix system = balance_rows * by_state * unknowns_to_state;
        system.makeCompressed();
        Eigen::SparseLU<SparseMatrix> lu(system);
        if (lu.info() != Eigen::Success) break;
        VectorXd move = -lu.solve(residual);
        for (size_t k = 0; k < unknown.size(); k++) x[unknown[k]] += move[k];
        for (int k = 0; k < n_turned; k++) {
            Vector3d turn = 0.5 * move.segment<3>(unknown.size() + 3 * k);
            Eigen::Quaterniond further(1, turn.x(), turn.y(), turn.z());
            set_quat(x, k, (quat_of(x, k) * further).normalized());
        }
    }
    throw std::runtime_error("no equilibrium found: an acceleration of " + std::to_string(left)
                             + " m/s^2 is left");
}

void Model::start(const VectorXd &x, Tolerances tolerances) {
    if (x.size() != n_states())
        throw std::invalid_argument("the model has " + std::to_string(n_states()) + " states, not "
                                    + std::to_string(x.size()));
    state = x;
    flown_circulation.setZero();
    flight.start(tolerances);
}

const VectorXd &Model::step(const VectorXd &p, double duration) {
    double since = flight.now();
    if (vortex_wing) vortex_wing->circulation = flown_circulation;
    set(state, p);
    if (vortex_wing) flown_circulation = vortex_wing->circulation;
    flight.advance(state.data(), duration);
    flight.add_time(Part::FLIGHT, since);
    return state;
}

} // namespace symawe
