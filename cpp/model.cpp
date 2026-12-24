#include "model.hpp"

#include <Eigen/Geometry>
#include <Eigen/SparseLU>
#include <stdexcept>

namespace symawe {

constexpr double MIN_WIND = 0.5; ///< [m/s] below which a wing that holds its forces has none

const Derivative &Model::Derivatives::get(const Network &network,
                                          const std::vector<std::string> &from,
                                          const std::vector<std::string> &to) const {
    std::lock_guard lock(planning);
    auto &derivative = planned[{from, to}];
    if (!derivative) derivative = std::make_unique<Derivative>(network, from, to);
    return *derivative;
}

Model::Plan::Plan(const KiteSystem &system, std::optional<VortexSettings> settings)
    : system(system), network(wire(system)), stepping(std::make_shared<SteppingPlan>(network)),
      initial(initial_values(system, network)),
      free_points(symawe::free_points(system)) {
    for (size_t k = 0; k < system.bodies.size(); k++)
        if (!system.bodies[k].fixed) moving_bodies.push_back(k);
    const AeroMesh *mesh = system.wing ? system.wing->panels() : nullptr;
    holds_forces = mesh && system.wing->aero_mode == AeroMode::DIRECT;
    if (settings && !mesh)
        throw std::invalid_argument("a system without an aerodynamic mesh has no circulation");
    if (!mesh) return;
    section_stages = stages_leading_to(network, SECTION_FIELDS);
    force_stages = stages_leading_to(network, STRUT_FORCES);
    if (!settings) return;
    vortex = std::make_shared<VortexPlan>(
        Polars{mesh->alpha_grid, mesh->cl, mesh->cd, mesh->cm}, *settings);
}

Model::Model(const KiteSystem &system, std::optional<VortexSettings> vortex)
    : plan(std::make_shared<Plan>(system, vortex)), flight(plan->stepping) {
    if (plan->vortex) {
        vortex_wing.emplace(plan->vortex);
        flown_circulation = vortex_wing->circulation;
    }
    start(Eigen::Map<const VectorXd>(initial_state().data(), n_states()), {});
}

void Model::check_state(const VectorXd &x) const {
    if (x.size() != n_states())
        throw std::invalid_argument("the model has " + std::to_string(n_states()) + " states, not "
                                    + std::to_string(x.size()));
}

void Model::check(const VectorXd &x, const VectorXd &p) const {
    if (x.size() != n_states() || p.size() != n_parameters())
        throw std::invalid_argument("the model has " + std::to_string(n_states()) + " states and "
                                    + std::to_string(n_parameters()) + " parameters, not "
                                    + std::to_string(x.size()) + " and "
                                    + std::to_string(p.size()));
}

/// Take `x` and `p`, with the circulation and the held forces that belong to them.
void Model::set(const VectorXd &x, const VectorXd &p) {
    check(x, p);
    flight.set_parameters(p.data());
    if (!vortex_wing && !plan->holds_forces) return;
    double since = flight.now();
    run(plan->section_stages, x.data());
    becalmed = plan->holds_forces && read("inflow_b").rowwise().mean().norm() < MIN_WIND;
    if (vortex_wing && !becalmed) solve_circulation();
    if (plan->holds_forces) hold_forces(x.data());
    flight.add_time(Part::CIRCULATION, since);
}

void Model::run(const Indices &stages, const double *x) {
    double *values = flight.values();
    std::copy_n(x, n_states(), values);
    plan->stepping->network.reset(values);
    plan->stepping->network.run(stages, values);
}

/// Put the induced velocity and chord weights of the wing's flow in the parameters.
void Model::solve_circulation() {
    vortex_wing->solve({read("le_b"), read("te_b"), read("inflow_b")});
    double *values = flight.values();
    network().field("p.induced_vel").write(vortex_wing->induced_velocity(), values);
    network().field("p.chord_weight").write(vortex_wing->chord_weights(), values);
}

/// Put the panels' forces at the state `x`, none in a calm, in the parameters that hold them.
void Model::hold_forces(const double *x) {
    run(plan->force_stages, x);
    for (size_t edge = 0; edge < HELD_FORCES.size(); edge++)
        network().field(HELD_FORCES[edge]).write(becalmed ? 0.0 * read(STRUT_FORCES[edge])
                                                          : read(STRUT_FORCES[edge]),
                                                 flight.values());
}

void Model::evaluate(const VectorXd &x, const VectorXd &p) {
    set(x, p);
    run(range(network().stages.size()), x.data());
}

void Model::evaluate_only(const std::vector<std::string> &fields, const VectorXd &x,
                          const VectorXd &p) {
    check(x, p);
    flight.set_parameters(p.data());
    run(stages_leading_to(network(), fields), x.data());
}

SparseMatrix Model::derivative(const std::vector<std::string> &from,
                               const std::vector<std::string> &to) {
    const Derivative &planned = plan->derivatives.get(network(), from, to);
    Numbers pool = planned.pool();
    planned.evaluate(plan->stepping->network, flight.values(), pool.data());
    return planned.matrix(pool.data());
}

/// The `blocks` on top of each other.
SparseMatrix stacked(const std::vector<SparseMatrix> &blocks) {
    std::vector<Eigen::Triplet<double>> entries;
    int n_rows = 0;
    for (const SparseMatrix &block : blocks) {
        for (int k = 0; k < block.outerSize(); k++)
            for (SparseMatrix::InnerIterator entry(block, k); entry; ++entry)
                entries.emplace_back(n_rows + entry.row(), entry.col(), entry.value());
        n_rows += block.rows();
    }
    SparseMatrix all(n_rows, blocks.front().cols());
    all.setFromTriplets(entries.begin(), entries.end());
    return all;
}

/// The rows of `block` at the parameters from `first` on, in as many rows as there are.
SparseMatrix parameter_rows(const SparseMatrix &block, int first, int n_parameters) {
    std::vector<Eigen::Triplet<double>> entries;
    for (int k = 0; k < block.outerSize(); k++)
        for (SparseMatrix::InnerIterator entry(block, k); entry; ++entry)
            entries.emplace_back(first + entry.row(), entry.col(), entry.value());
    SparseMatrix rows(n_parameters, block.cols());
    rows.setFromTriplets(entries.begin(), entries.end());
    return rows;
}

Linearization Model::response() {
    const std::vector<std::string> parameters = network().names_of("p.");
    int n = n_parameters();
    auto first = [&](const std::string &field) {
        return network().field(field).offset - n_states();
    };
    auto of = [&](const std::vector<std::string> &from) {
        SparseMatrix found(n, from == parameters ? n : n_states());
        if (becalmed) return found;
        if (vortex_wing) {
            MatrixXd solved = vortex_wing->sensitivity() * derivative(from, SECTION_FIELDS);
            found = parameter_rows(solved.sparseView(), first("p.induced_vel"), n);
        }
        if (plan->holds_forces) {
            SparseMatrix forces = derivative(from, STRUT_FORCES);
            forces += derivative(parameters, STRUT_FORCES) * found;
            found += parameter_rows(forces, first(HELD_FORCES[0]), n);
        }
        return found;
    };
    return {of(network().names_of("x.")), of(parameters)};
}

Linearization Model::linearize(const VectorXd &x, const VectorXd &p,
                               const std::vector<std::string> &fields) {
    evaluate(x, p);
    // one field may lead to another, so each is differentiated for itself
    auto to_all = [&](const std::vector<std::string> &from) {
        if (fields.empty()) return derivative(from, network().names_of("d."));
        std::vector<SparseMatrix> blocks;
        for (const std::string &field : fields) blocks.push_back(derivative(from, {field}));
        return stacked(blocks);
    };
    Linearization linear{to_all(network().names_of("x.")), to_all(network().names_of("p."))};
    if (!vortex_wing && !plan->holds_forces) return linear;
    Linearization followed = response();
    linear.by_state += linear.by_parameters * followed.by_state;
    linear.by_parameters += SparseMatrix(linear.by_parameters * followed.by_parameters);
    // the parameters that follow lie at the end of them, the circulation's last
    int solved = network().field("p.induced_vel").offset - n_states();
    int held = plan->holds_forces ? network().field(HELD_FORCES[0]).offset - n_states() : solved;
    linear.by_parameters.prune([&](int, int parameter, double) {
        return parameter < held || (parameter >= solved && !vortex_wing);
    });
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
    Indices lag;
    if (system().wing && system().wing->panels() && system().wing->wagner) lag = all("x.wake_lag");
    Indices unknown = join({all("x.pos"), all("x.pulley_len"), lag, all("x.station_twist"),
                            places("x.body_pos", bodies)});
    Indices balance = join({all("x.vel"), all("x.pulley_vel"), lag,
                            all("x.station_twist_vel"), places("x.body_vel", bodies),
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
    for (int place : join({all("x.vel"), all("x.pulley_vel"), all("x.winch_vel"),
                           all("x.station_twist_vel"), all("x.body_vel"), all("x.body_omega")}))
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

Pose Model::pose_at(const VectorXd &x) {
    check_state(x);
    run(stages_leading_to(network(), {"pos", "vel"}), x.data());
    Pose pose(system());
    for (auto [field, vectors] :
         {std::pair("pos", &pose.pos), std::pair("vel", &pose.vel),
          std::pair("x.body_pos", &pose.body_pos), std::pair("x.body_vel", &pose.body_vel),
          std::pair("x.body_omega", &pose.body_spin)}) {
        MatrixXd columns = read(field);
        for (size_t k = 0; k < vectors->size(); k++) (*vectors)[k] = columns.col(k);
    }
    MatrixXd quats = read("x.body_quat");
    for (size_t k = 0; k < pose.body_quat.size(); k++) {
        pose.body_quat[k] = quaternion_of(quats.col(k));
        pose.body_spin[k] = pose.body_quat[k] * pose.body_spin[k];
    }
    return pose;
}

VectorXd Model::reposition(const VectorXd &x, const std::vector<Transform> &transforms,
                           bool update_vel) {
    for (const Transform &transform : transforms)
        for (int k : transform.points)
            if (system().points[k].fixed)
                throw std::invalid_argument("transform " + transform.name + " turns the point "
                                            + system().points[k].name
                                            + ", which is fixed in the model");
    Pose pose = pose_at(x);
    symawe::reposition(pose, system(), transforms);
    if (update_vel) set_velocities(pose, system(), transforms);

    VectorXd turned = x;
    MatrixXd quats(4, pose.body_quat.size());
    for (size_t k = 0; k < pose.body_quat.size(); k++) {
        quats.col(k) = scalar_first(pose.body_quat[k]);
        pose.body_spin[k] = pose.body_quat[k].conjugate() * pose.body_spin[k];
    }
    network().field("x.body_quat").write(quats, turned.data());
    Indices bodies = range(pose.body_pos.size());
    for (auto [field, vectors, which] :
         {std::tuple("x.pos", &pose.pos, &free_points()),
          std::tuple("x.vel", &pose.vel, &free_points()),
          std::tuple("x.body_pos", &pose.body_pos, &std::as_const(bodies)),
          std::tuple("x.body_vel", &pose.body_vel, &std::as_const(bodies)),
          std::tuple("x.body_omega", &pose.body_spin, &std::as_const(bodies))}) {
        MatrixXd columns(3, which->size());
        for (size_t k = 0; k < which->size(); k++) columns.col(k) = (*vectors)[(*which)[k]];
        network().field(field).write(columns, turned.data());
    }
    return turned;
}

void Model::start(const VectorXd &x, Tolerances tolerances) {
    check_state(x);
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
