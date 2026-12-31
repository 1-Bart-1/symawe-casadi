#include "model.hpp"

#include <Eigen/Geometry>
#include <cfenv>
#include <condition_variable>
#include <exception>
#include <ranges>
#include <set>
#include <stdexcept>
#include <thread>

#include "mesh.hpp"

namespace symawe {

/// The parameters that a wing's solved circulation gives, as its sensitivity has them in rows.
const std::vector<std::string> SOLVED = {"p.induced_vel", "p.chord_weight", "p.induced_gap",
                                         "p.leg_force"};

/// The share of its wake that a wing has in a mean inflow of `speed`, all of it from `min_wind`
/// on and none up to half of that, and the slope of the share.
std::pair<double, double> wake_share(double speed, double min_wind) {
    if (speed >= min_wind) return {1, 0};
    double rise = std::max(2 * speed / min_wind - 1, 0.0);
    return {rise * rise * (3 - 2 * rise), 12 * rise * (1 - rise) / min_wind};
}

const Derivative &Model::Derivatives::get(const Network &network,
                                          const std::vector<std::string> &from,
                                          const std::vector<std::string> &to) const {
    std::lock_guard lock(planning);
    auto &derivative = planned[{from, to}];
    if (!derivative) derivative = std::make_unique<Derivative>(network, from, to);
    return *derivative;
}

/// The `system`, the circulation of its wings' meshes solved as `settings` say where there are
/// any: one for all of them, or one for each wing of the system in turn.
KiteSystem solved_as(KiteSystem system, const std::vector<VortexSettings> &settings) {
    size_t n_wings = system.wings.size();
    if (settings.size() > 1 && settings.size() != n_wings)
        throw std::invalid_argument("the system has " + std::to_string(n_wings) + " wings, not "
                                    + std::to_string(settings.size())
                                    + ", for each to have settings of its circulation");
    for (size_t wing = 0; wing < n_wings && !settings.empty(); wing++)
        if (system.wings[wing].mesh)
            system.wings[wing].mesh->solver = settings[settings.size() > 1 ? wing : 0];
    return system;
}

Model::Plan::Plan(const KiteSystem &given, const std::vector<VortexSettings> &vortex_settings)
    : system(solved_as(given, vortex_settings)), network(wire(system)),
      stepping(std::make_shared<SteppingPlan>(network)), initial(initial_values(system, network)),
      free_points(symawe::free_points(system)) {
    bool settings = !vortex_settings.empty();
    has_effect = numbers_read(network);
    profile_law = network.field("c.profile_law").offset;
    for (const char *name : {"p.fix_static", "p.fix_sphere"}) {
        const Field &flags = network.field(name);
        for (int k = 0; k < flags.extent(); k++)
            confining.push_back(flags.offset + k - stepping->n_states);
    }
    for (size_t wing = 0; wing < system.wings.size(); wing++)
        if (system.wings[wing].panels()) paneled.push_back(wing);
    for (const auto &[field, parameter] : symawe::held_fields(system)) {
        held_fields.push_back(field);
        holding_parameters.push_back(parameter);
    }
    for (int turning = 0; const Station &station : system.stations) {
        if (!station.turns) continue;
        const Wing &wing = system.wings[station.wing];
        bool held = wing.aero_mode == AeroMode::LINEARIZED || wing.aero_mode == AeroMode::DIRECT;
        if (held && flies_rigid(system, wing))
            still_places.push_back(network.field("x.station_twist_vel").at(0, turning));
        turning++;
    }
    if (settings && paneled.empty())
        throw std::invalid_argument("a system without an aerodynamic mesh has no circulation");
    if (paneled.empty()) return;
    auto has_network = [&](int wing) { return system.wings[wing].mesh->network != nullptr; };
    bool is_live = std::ranges::any_of(paneled, has_network);
    section_fields = symawe::section_fields(system);
    std::vector<std::string> flow_fields = section_fields;
    if (is_live) flow_fields.push_back("panel_rho");
    section_stages = stages_leading_to(network, flow_fields);
    held_stages = stages_leading_to(network, held_fields);
    if (is_live && !settings)
        throw std::invalid_argument("live polars need the wings' circulation to be solved");
    if (!settings) return;
    auto is_laid = [&](int wing) { return system.wings[wing].mesh->law.has_value(); };
    if (std::ranges::any_of(paneled, is_laid)) laid_parameters = {"p.le_offset", "p.te_offset"};
    solved_parameters = laid_parameters;
    solved_parameters.insert(solved_parameters.end(), SOLVED.begin(), SOLVED.end());
    for (const std::string &solved : solved_parameters)
        std::fill_n(has_effect.begin() + network.field(solved).offset,
                    network.field(solved).extent(), 0);
    for (int wing : paneled) {
        const AeroMesh &mesh = *system.wings[wing].mesh;
        live.emplace_back();
        if (has_network(wing)) live.back().emplace(system, wing);
        vortex.push_back(std::make_shared<VortexPlan>(
            LiftTable{mesh.alpha_grid, mesh.cl, mesh.deflections}, mesh.solver));
    }
}

/// Solves what a model's steps hold in memory of its own: on a thread of its own where it is
/// `threaded`, else on the thread that asks for what it found. The snapshot it starts from and
/// what it finds are handed over under a lock, and are the solve's alone while it runs.
class Model::Solver {
public:
    Solver(const Model &model, bool threaded) : shadow(model), found(model.n_solved()) {
        if (threaded) thread = std::thread([this] { work(); });
    }
    ~Solver() {
        {
            std::lock_guard lock(handover);
            closing = true;
        }
        changed.notify_all();
        if (thread.joinable()) thread.join();
    }

    /// Solve from `from`, once a solve that still runs is through.
    void begin(const Snapshot &from, bool timed) {
        std::unique_lock lock(handover);
        changed.wait(lock, [&] { return !thread.joinable() || stage != Stage::ASKED; });
        start = from;
        shadow.flight.timed = timed;
        fegetenv(&arithmetic);
        stage = Stage::ASKED;
        changed.notify_all();
    }
    /// What the solve found, once it is through; throws what it threw.
    const VectorXd &result() {
        std::unique_lock lock(handover);
        if (!thread.joinable() && stage == Stage::ASKED) {
            error = solve();
            stage = Stage::DONE;
        }
        changed.wait(lock, [&] { return stage == Stage::DONE; });
        if (error) std::rethrow_exception(error);
        return found;
    }
    /// The CPU seconds of the solves that are through and were not yet asked for.
    double seconds_spent() {
        std::lock_guard lock(handover);
        return std::exchange(shadow.flight.seconds[int(Part::CIRCULATION)], 0.0);
    }

private:
    enum class Stage { IDLE, ASKED, DONE };

    std::exception_ptr solve() {
        try {
            shadow.solve_at(start, found.data());
        } catch (...) {
            return std::current_exception();
        }
        return nullptr;
    }
    void work() {
        std::unique_lock lock(handover);
        while (true) {
            changed.wait(lock, [&] { return closing || stage == Stage::ASKED; });
            if (closing) return;
            lock.unlock();
            fesetenv(&arithmetic); // of the thread that asked, so that it finds the same
            std::exception_ptr thrown = solve();
            lock.lock();
            error = thrown;
            stage = Stage::DONE;
            changed.notify_all();
        }
    }

    Model shadow;
    Snapshot start;
    VectorXd found;
    std::exception_ptr error;
    std::fenv_t arithmetic;
    Stage stage = Stage::IDLE;
    bool closing = false;
    std::mutex handover;
    std::condition_variable changed;
    std::thread thread;
};

Model::Model(const KiteSystem &system, const std::vector<VortexSettings> &vortex)
    : run_settings(system.run), plan(std::make_shared<Plan>(system, vortex)),
      flight(plan->stepping), wakes(system.wings.size()) {
    for (const auto &of_wing : plan->vortex) vortex_wings.emplace_back(of_wing);
    flown_circulation = circulation();
    for (const auto &of_wing : plan->live) live.emplace_back(of_wing);
    std::vector<std::string> found = plan->holding_parameters;
    found.insert(found.end(), plan->solved_parameters.begin(), plan->solved_parameters.end());
    for (const Field &field : network().fields)
        if (field.name.starts_with("p.live_") || field.name == "p.aero_jacobian"
            || std::ranges::find(found, field.name) != found.end())
            for (int k = 0; k < field.extent(); k++) solved_places.push_back(field.offset + k);
    std::ranges::copy(plan->initial.parameters, flight.own_numbers());
    start(Eigen::Map<const VectorXd>(initial_state().data(), n_states()));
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

VectorXd Model::parameters() const {
    return Eigen::Map<const VectorXd>(flight.own_numbers(), n_parameters());
}

double *Model::own_number(int place) {
    return place < n_states() ? state.data() + place : flight.own_numbers() + place - n_states();
}

/// Go by the parameters `p`, or where that is null the model's own.
void Model::use(const double *p) {
    double profile_law = *own_number(plan->profile_law);
    require_profile_law(profile_law);
    const double *used = p ? p : flight.own_numbers();
    bool confined = std::ranges::any_of(plan->confining, [&](int k) { return used[k] > 0.5; });
    flight.resting = (profile_law == CONSTANT_PROFILE) << WIND_PROFILE | !confined << CONFINEMENT;
    if (!p) read_at.clear();
    flight.use(p);
}

/// The state `x` with the stations of the wings that hold their loads still, as these wings
/// are solved.
VectorXd Model::solved_at(const VectorXd &x) const {
    VectorXd still = x;
    still(plan->still_places).setZero();
    return still;
}

/// Take `x` and `p`, or where that is null the model's own, with the circulation and the held
/// forces that belong to them.
void Model::set(const VectorXd &flown, const double *p) {
    use(p);
    bool holds = !plan->held_fields.empty();
    if (!solves() && !holds) return;
    double since = flight.now();
    VectorXd x = solved_at(flown);
    run(plan->section_stages, x.data());
    MatrixXd inflow = read("inflow_b");
    wakes.assign(system().wings.size(), {});
    for (int wing : plan->paneled) {
        const Indices &panels = network().wings[wing].panels;
        Vector3d mean = inflow(Eigen::all, panels).rowwise().mean();
        auto [share, slope] = wake_share(mean.norm(), run_settings.min_wind);
        wakes[wing] = {share, slope / panels.size() * mean.stableNormalized()};
    }
    if (solves()) solve_circulation();
    if (holds) hold(x.data());
    flight.add_time(Part::CIRCULATION, since);
}

VectorXd Model::circulation() const {
    VectorXd of_all(network().field("p.induced_vel").count * int(solves()));
    for (size_t k = 0; k < vortex_wings.size(); k++)
        of_all(network().wings[plan->paneled[k]].panels) = vortex_wings[k].circulation;
    return of_all;
}

void Model::set_circulation(const VectorXd &of_all) {
    for (size_t k = 0; k < vortex_wings.size(); k++)
        vortex_wings[k].circulation = of_all(network().wings[plan->paneled[k]].panels);
}

void Model::run(const Indices &stages, const double *x) {
    double *values = flight.values();
    std::copy_n(x, n_states(), values);
    plan->stepping->network.reset(values);
    plan->stepping->network.run(stages, values);
}

/// The flow of the wing `wing` where its sections were last found.
WingFlow Model::wing_flow(int wing) {
    const WingPart &part = network().wings[wing];
    auto all = Eigen::all;
    WingFlow flow{read("le_b")(all, part.sections), read("te_b")(all, part.sections),
                  read("inflow_b")(all, part.panels)};
    if (!system().wings[wing].mesh->deflections.empty())
        flow.deflection = read("panel_deflection")(0, part.panels).transpose();
    return flow;
}

void Model::solve(int paneled, const WingFlow &flow) {
    if (live[paneled]) solve_live(paneled, flow);
    else vortex_wings[paneled].solve(flow);
}

void Model::solve_from(std::optional<Branch> branch) {
    solve_from_last();
    if (branch && !solves())
        throw std::invalid_argument("a wing whose circulation is given has no branches of it");
    if (!branch) return;
    constexpr double NORMAL = 5 * M_PI / 180, PAST_STALL = 20 * M_PI / 180;
    double alpha = *branch == Branch::ATTACHED ? NORMAL : PAST_STALL;
    use(plan->initial.parameters.data());
    run(plan->section_stages, initial_state().data());
    for (size_t k = 0; k < vortex_wings.size(); k++) {
        vortex_wings[k].circulation.setZero();
        WingFlow flow = wing_flow(plan->paneled[k]);
        flow.inflow.colwise() = Vector3d(std::cos(alpha), 0, std::sin(alpha));
        solve(k, flow);
    }
    branch_circulation = circulation();
}

/// The chord weights that the mesh of the wing `wing` gives its panels.
Eigen::RowVectorXd Model::given_weights(int wing) const {
    const std::vector<double> &given = system().wings[wing].mesh->chord_weight;
    return Eigen::Map<const Eigen::RowVectorXd>(given.data(), given.size());
}

/// Lay the sections of the wings whose mesh has a law for it over their struts as they are, but
/// for a wing without any of its wake: put their offsets from these in the parameters, and find
/// the wings' flow with them.
void Model::lay_sections() {
    double *values = flight.values();
    const Field &le_offset = network().field("p.le_offset");
    const Field &te_offset = network().field("p.te_offset");
    MatrixXd strut_le = read("strut_le"), strut_te = read("strut_te");
    MatrixXd le = le_offset.read(values), te = te_offset.read(values);
    auto all = Eigen::all;
    for (int wing : plan->paneled) {
        const AeroMesh &mesh = *system().wings[wing].mesh;
        if (!mesh.law || !wakes[wing].share) continue;
        const WingPart &part = network().wings[wing];
        auto [own_le, own_te] =
            lay_offsets(mesh, strut_le(all, part.struts), strut_te(all, part.struts));
        le(all, part.sections) = own_le;
        te(all, part.sections) = own_te;
    }
    le_offset.write(le, values);
    te_offset.write(te, values);
    plan->stepping->network.reset(values);
    plan->stepping->network.run(plan->section_stages, values);
}

/// The derivatives of the offsets that `lay_sections` finds, leading before trailing edges, to
/// the edges of the struts likewise: nothing of a wing to another's struts.
MatrixXd Model::offset_slopes() {
    constexpr double STEP = 1e-6; ///< [m]
    int n_struts = 3 * network().field("strut_le").count;
    int n_offsets = 3 * network().field("p.le_offset").count;
    MatrixXd slopes = MatrixXd::Zero(2 * n_offsets, 2 * n_struts);
    std::array<MatrixXd, 2> of_all = {read("strut_le"), read("strut_te")};
    for (int wing : plan->paneled) {
        const AeroMesh &mesh = *system().wings[wing].mesh;
        if (!mesh.law || !wakes[wing].share) continue;
        const WingPart &part = network().wings[wing];
        std::array<Eigen::Matrix3Xd, 2> struts = {of_all[0](Eigen::all, part.struts),
                                                  of_all[1](Eigen::all, part.struts)};
        for (int k = 0; k < 2 * struts[0].size(); k++) {
            int edge = k / struts[0].size(), place = k % struts[0].size();
            double &moved = struts[edge].data()[place];
            auto column = slopes.col(edge * n_struts + 3 * part.struts[place / 3] + place % 3);
            for (double step : {STEP, -STEP}) {
                moved += step;
                auto [le, te] = lay_offsets(mesh, struts[0], struts[1]);
                for (size_t section = 0; section < part.sections.size(); section++) {
                    int row = 3 * part.sections[section];
                    column.segment(row, 3) += le.col(section) / (2 * step);
                    column.segment(n_offsets + row, 3) += te.col(section) / (2 * step);
                }
                moved -= step;
            }
        }
    }
    return slopes;
}

/// Put the induced velocity, its gap to the aerodynamic centres, the chord weights and the
/// force on the legs of the wings' flows in the parameters: of each wing the share of its wake,
/// the weights for the rest those of its mesh. With them go the offsets of the sections they are
/// solved on, where these are laid over the struts as they are.
void Model::solve_circulation() {
    if (!plan->laid_parameters.empty()) lay_sections();
    double *values = flight.values();
    const Field &induced_vel = network().field("p.induced_vel");
    const Field &chord_weight = network().field("p.chord_weight");
    const Field &induced_gap = network().field("p.induced_gap");
    const Field &leg_force = network().field("p.leg_force");
    MatrixXd induced = MatrixXd::Zero(3, induced_vel.count), weights = chord_weight.read(values);
    bool has_legs = std::ranges::any_of(
        vortex_wings, [](const VortexWing &wing) { return wing.plan->settings.leg_force; });
    MatrixXd gap = induced, on_legs = MatrixXd::Zero(3, has_legs ? leg_force.count : 0);
    for (size_t k = 0; k < vortex_wings.size(); k++) {
        int wing = plan->paneled[k];
        const Indices &panels = network().wings[wing].panels;
        const Indices &sections = network().wings[wing].sections;
        double share = wakes[wing].share;
        weights(Eigen::all, panels) = given_weights(wing);
        if (!share) continue;
        WingFlow flow = wing_flow(wing);
        if (branch_circulation.size())
            vortex_wings[k].circulation =
                flow.inflow.rowwise().mean().norm() * branch_circulation(panels);
        else if (!vortex_wings[k].plan->settings.from_last)
            vortex_wings[k].circulation.setZero();
        solve(k, flow);
        induced(Eigen::all, panels) = share * vortex_wings[k].induced_velocity();
        weights(Eigen::all, panels) +=
            share * (vortex_wings[k].chord_weights() - given_weights(wing));
        gap(Eigen::all, panels) = share * vortex_wings[k].induced_gap();
        if (has_legs) on_legs(Eigen::all, sections) = share * vortex_wings[k].leg_force();
    }
    induced_vel.write(induced, values);
    chord_weight.write(weights, values);
    induced_gap.write(gap, values);
    if (has_legs) leg_force.write(on_legs, values);
}

/// The places from `first` on of the `columns` of a field of `size` numbers each.
Indices places(const Indices &columns, int size, int first) {
    Indices found;
    for (int column : columns)
        for (int k = 0; k < size; k++) found.push_back(first + size * column + k);
    return found;
}

/// The derivative of each wing's share of its wake, a row each, to the section fields.
MatrixXd Model::wake_slopes() const {
    int n_panels = network().field("alpha").count, n_sections = network().field("le_b").count;
    bool deflected = plan->section_fields.size() > 3;
    MatrixXd slopes =
        MatrixXd::Zero(wakes.size(), 6 * n_sections + (deflected ? 4 : 3) * n_panels);
    for (int wing : plan->paneled) {
        const Indices &panels = network().wings[wing].panels;
        slopes(wing, places(panels, 3, 6 * n_sections)) =
            wakes[wing].by_inflow.transpose().replicate(1, panels.size());
    }
    return slopes;
}

/// The derivative of what is `SOLVED` of all wings, one below the other, to the section fields,
/// each column by column: of each wing at the share of its wake, nothing of one to another.
MatrixXd Model::sensitivity() {
    int n_panels = network().field("p.induced_vel").count;
    int n_sections = network().field("le_b").count;
    MatrixXd by_share = wake_slopes();
    MatrixXd of_all = MatrixXd::Zero(7 * n_panels + 3 * n_sections, by_share.cols());
    auto join = [](std::initializer_list<Indices> lists) {
        Indices joined;
        for (const Indices &list : lists) joined.insert(joined.end(), list.begin(), list.end());
        return joined;
    };
    for (size_t k = 0; k < vortex_wings.size(); k++) {
        int wing = plan->paneled[k];
        if (!wakes[wing].share) continue;
        const WingPart &part = network().wings[wing];
        Indices rows = join({places(part.panels, 3, 0), places(part.panels, 1, 3 * n_panels),
                             places(part.panels, 3, 4 * n_panels),
                             places(part.sections, 3, 7 * n_panels)});
        Indices columns = join({places(part.sections, 3, 0),
                                places(part.sections, 3, 3 * n_sections),
                                places(part.panels, 3, 6 * n_sections)});
        if (!system().wings[wing].mesh->deflections.empty())
            columns = join({columns, places(part.panels, 1, 6 * n_sections + 3 * n_panels)});
        of_all(rows, columns) = wakes[wing].share * vortex_wings[k].sensitivity();
        VectorXd of_whole(rows.size());
        of_whole << vortex_wings[k].induced_velocity().reshaped(),
            (vortex_wings[k].chord_weights() - given_weights(wing)).transpose(),
            vortex_wings[k].induced_gap().reshaped(), vortex_wings[k].leg_force().reshaped();
        of_all(rows, Eigen::all) += of_whole * by_share.row(wing);
    }
    return of_all;
}

/// Solve the circulation with the polars of the sections as they are bent, sampled about its
/// angles of attack: those at the circulation as it was, or where that was not solved in a like
/// state, once more about those found.
void Model::solve_live(int paneled, const WingFlow &flow) {
    int index = plan->paneled[paneled];
    const WingPart &part = network().wings[index];
    Eigen::Matrix3d axes = read("axes").col(index).reshaped(3, 3);
    Vector3d origin = read("wing_pos").col(index);
    VortexWing &wing = vortex_wings[paneled];
    LiveSections &sections = *live[paneled];
    sections.bend({flow.le, flow.te, system().wings[index].mesh->chord_weight},
                  axes.transpose() * (read("pos").colwise() - origin), flow.inflow,
                  read("panel_rho")(0, part.panels));
    auto sample = [&](const VectorXd &alpha) { return sections.lift_about(alpha); };
    bool from_rest = wing.circulation.isZero(0) || branch_circulation.size();
    wing.solve(flow, sample);
    if (from_rest) wing.solve(flow, sample);
    int n_kept = network().field("p.live_polars").size / 3;
    for (const auto &[parameter, columns] : sections.parameters(wing.angle_of_attack(), n_kept)) {
        const Field &field = network().field(parameter);
        MatrixXd all = field.read(flight.values());
        all(Eigen::all, parameter == "p.live_traction" ? part.pairs
                        : parameter == "p.live_drift"  ? Indices{index}
                                                       : part.panels) = columns;
        field.write(all, flight.values());
    }
}

/// Put what the wings hold at the state `x`, of each the share of its wake, in the parameters
/// that hold it.
void Model::hold(const double *x) {
    run(plan->held_stages, x);
    for (size_t k = 0; k < plan->held_fields.size(); k++) {
        const std::string &field = plan->held_fields[k];
        MatrixXd held = read(field);
        for (int wing : plan->paneled)
            held(Eigen::all, network().wings[wing].held(field)) *= wakes[wing].share;
        network().field(plan->holding_parameters[k]).write(held, flight.values());
    }
    auto jacobian = std::ranges::find(network().fields, "p.aero_jacobian", &Field::name);
    if (jacobian != network().fields.end())
        jacobian->write(coefficient_slopes(), flight.values());
}

/// The derivatives of the coefficients that linearized wings hold to their inputs, each wing's to
/// each of its inputs in turn, the circulation following, at the share of its wake as it is.
MatrixXd Model::coefficient_slopes() {
    const std::vector<std::string> causes = {"x.body_vel", "x.body_omega", "x.station_twist",
                                             "p.station_twist"};
    const std::vector<std::string> coefficients = {"solved_coefficients"};
    MatrixXd by_cause = derivative(causes, coefficients);
    if (solves())
        by_cause += derivative(SOLVED, coefficients)
                    * (sensitivity() * derivative(causes, plan->section_fields));
    const KiteSystem &system = plan->system;
    int n_bodies = system.bodies.size(), twists = 6 * n_bodies;
    int given_twists = twists + network().field("x.station_twist").count;
    Indices twist_of; ///< the place of each station's twist among the causes
    for (int n_turning = 0; const Station &station : system.stations)
        twist_of.push_back(station.turns ? twists + n_turning++ : given_twists + twist_of.size());

    MatrixXd all_axes = read("axes"), angles = read("aero_inputs"), inflow = read("wing_inflow_b");
    MatrixXd slopes = MatrixXd::Zero(1, network().field("p.aero_jacobian").count);
    for (int wing : plan->paneled) {
        const WingPart &part = network().wings[wing];
        if (part.slopes.empty() || !wakes[wing].share) continue;
        MatrixXd own = by_cause(part.coefficients, Eigen::all);
        int body = 3 * system.wings[wing].body;
        Eigen::Matrix3d axes = all_axes.col(wing).reshaped(3, 3);
        double speed = inflow.col(wing).norm();
        double alpha = angles(part.inputs[0]), beta = angles(part.inputs[1]);
        Eigen::Matrix<double, 3, 2> inflow_by_angles;
        inflow_by_angles << -sin(alpha) * cos(beta), -cos(alpha) * sin(beta), //
            0, cos(beta),                                                    //
            cos(alpha) * cos(beta), -sin(alpha) * sin(beta);
        MatrixXd of_wing(own.rows(), part.inputs.size());
        of_wing.leftCols(2) = -speed * own.middleCols(body, 3) * axes * inflow_by_angles;
        of_wing.middleCols(2, 3) = own.middleCols(3 * n_bodies + body, 3);
        for (size_t k = 0; k < part.stations.size(); k++)
            of_wing.col(N_FLOW_INPUTS + k) = own.col(twist_of[part.stations[k]]);
        slopes(0, part.slopes) = wakes[wing].share * of_wing.reshaped().transpose();
    }
    return slopes;
}

/// The rows of the wing `wing` in the derivatives of the fields that are held.
Indices Model::held_rows(int wing) const {
    Indices rows;
    for (int first = 0; const std::string &name : plan->held_fields) {
        const Field &field = network().field(name);
        for (int column : network().wings[wing].held(name))
            for (int k = 0; k < field.size; k++) rows.push_back(first + field.size * column + k);
        first += field.size * field.count;
    }
    return rows;
}

void Model::evaluate(const VectorXd &x, const VectorXd &p) {
    check(x, p);
    for (size_t k = 0; k < live.size(); k++)
        if (live[k]) vortex_wings[k].circulation.setZero();
    set(x, p.data());
    run(range(network().stages.size()), x.data());
}

MatrixXd Model::read_present(const std::string &name) {
    struct Restored {
        Integrator &flight;
        bool before = flight.uses_given();
        ~Restored() { flight.go_on(before); }
    } restored{flight};
    int n_numbers = n_parameters() + plan->stepping->n_constants;
    const double *own = flight.own_numbers();
    bool is_fresh = !read_at.empty()
                    && std::equal(state.begin(), state.end(), read_at.begin())
                    && std::equal(own, own + n_numbers, read_at.begin() + n_states());
    if (!is_fresh) {
        VectorXd held = parameters();
        set_circulation(flown_circulation);
        set(state, nullptr);
        run(range(network().stages.size()), state.data());
        std::ranges::copy(held, flight.own_numbers());
        read_at.assign(state.begin(), state.end());
        read_at.insert(read_at.end(), own, own + n_numbers);
    }
    flight.go_on(false);
    return read(name);
}

void Model::evaluate_only(const std::vector<std::string> &fields, const VectorXd &x,
                          const VectorXd &p) {
    check(x, p);
    use(p.data());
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

SparseMatrix Model::response(const std::vector<std::string> &from) {
    const std::vector<std::string> parameters = network().names_of("p.");
    int n = n_parameters();
    auto first = [&](const std::string &field) {
        return network().field(field).offset - n_states();
    };
    SparseMatrix found(n, from == parameters ? n : n_states());
    if (solves()) {
        SparseMatrix sections = derivative(from, plan->section_fields);
        if (!plan->laid_parameters.empty()) {
            MatrixXd laid = offset_slopes() * derivative(from, {"strut_le", "strut_te"});
            found = parameter_rows(laid.sparseView(), first("p.le_offset"), n);
            sections += derivative(parameters, plan->section_fields) * found;
        }
        MatrixXd solved = sensitivity() * sections;
        found += parameter_rows(solved.sparseView(), first("p.induced_vel"), n);
    }
    if (const std::vector<std::string> &fields = plan->held_fields; !fields.empty()) {
        SparseMatrix of_whole = derivative(from, fields);
        of_whole += derivative(parameters, fields) * found;
        MatrixXd held = of_whole;
        MatrixXd by_share = wake_slopes() * derivative(from, plan->section_fields);
        VectorXd whole(held.rows());
        for (int first = 0; const std::string &field : fields) {
            MatrixXd of_field = read(field);
            whole.segment(first, of_field.size()) = of_field.reshaped();
            first += of_field.size();
        }
        for (int wing : plan->paneled) {
            Indices rows = held_rows(wing);
            held(rows, Eigen::all) *= wakes[wing].share;
            held(rows, Eigen::all) += whole(rows) * by_share.row(wing);
        }
        found += parameter_rows(held.sparseView(), first(plan->holding_parameters[0]), n);
    }
    return found;
}

SparseMatrix Model::response_at(const VectorXd &x, const std::vector<std::string> &from) {
    const Indices &still = plan->still_places;
    if (still.empty()) return response(from);
    Indices all = range(network().stages.size());
    run(all, solved_at(x).data());
    SparseMatrix found = response(from);
    run(all, x.data());
    if (from == network().names_of("x."))
        found.prune([&](int, int state, double) {
            return !std::ranges::binary_search(still, state);
        });
    return found;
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
    const std::vector<std::string> &holding = plan->holding_parameters;
    if (!solves() && holding.empty()) return linear;
    linear.by_state += linear.by_parameters * response_at(x, network().names_of("x."));
    linear.by_parameters +=
        SparseMatrix(linear.by_parameters * response_at(x, network().names_of("p.")));
    // the parameters that follow lie at the end of them, the circulation's last, but for the
    // offsets of sections that are laid with it
    int solved = network().field("p.induced_vel").offset - n_states();
    int held = holding.empty() ? solved : network().field(holding[0]).offset - n_states();
    bool lays = !plan->laid_parameters.empty();
    int laid = lays ? network().field("p.le_offset").offset - n_states() : 0;
    int n_laid = lays ? 2 * network().field("p.le_offset").extent() : 0;
    linear.by_parameters.prune([&](int, int parameter, double) {
        bool is_laid = parameter >= laid && parameter < laid + n_laid;
        return !is_laid && (parameter < held || (parameter >= solved && !solves()));
    });
    return linear;
}

Pose Model::pose_at(const VectorXd &x) {
    check_state(x);
    use(nullptr);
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
    Pose pose = pose_at(x);
    symawe::reposition(pose, system(), transforms);
    if (update_vel) set_velocities(pose, system(), transforms);
    const Field &fixed_pos = network().field("c.fixed_pos");
    for (const Transform &transform : transforms)
        for (int k : transform.points)
            if (system().points[k].fixed)
                for (int axis = 0; axis < 3; axis++)
                    *own_number(fixed_pos.at(axis, k)) = pose.pos[k][axis];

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

void Model::start(const VectorXd &x, Tolerances tolerances, bool warm) {
    check_state(x);
    state = x;
    flown_circulation.setZero();
    awaited.reset();
    given_aero.reset();
    if (warm) flown_circulation = circulation();
    flight.start(tolerances);
    last_solved.reset();
    warned.clear();
    flown_time = 0;
    flown_steps = 0;
    held_torque.reset();
    kept.time.clear();
    kept.numbers.clear();
}

void Model::go_on_from(const VectorXd &x) {
    FlightLog log = std::move(kept);
    std::vector<std::string> told = std::move(warned);
    double time = flown_time;
    long steps = flown_steps;
    std::optional<VectorXd> held = std::move(held_torque);
    start(x, flight.tolerances);
    kept = std::move(log);
    warned = std::move(told);
    flown_time = time;
    flown_steps = steps;
    held_torque = std::move(held);
}

int FlightLog::first_of(const std::string &name) const {
    int first = 0;
    for (const Kept &kept : fields) {
        if (kept.name == name) return first;
        first += kept.size * kept.count;
    }
    throw std::invalid_argument("the log has no field " + name);
}

const FlightLog::Kept &FlightLog::field(const std::string &name) const {
    first_of(name);
    return *std::ranges::find(fields, name, &Kept::name);
}

void Model::keep_log(const std::vector<std::string> &fields) {
    std::vector<std::string> all = network().names_of("x.");
    for (const std::string &name : fields)
        if (std::ranges::find(all, name) == all.end()) all.push_back(name);
    FlightLog log;
    for (const std::string &name : all) {
        const Field &field = network().field(name);
        auto names = network().names.find(name);
        log.fields.push_back({name, field.size, field.count,
                              names == network().names.end() ? std::vector<std::string>()
                                                             : names->second});
    }
    kept_stages = stages_leading_to(network(), all);
    kept = std::move(log);
}

/// Add the time and the log's fields, as they are at the state with what the last step held.
void Model::record() {
    run(kept_stages, state.data());
    read_at.clear();
    kept.time.push_back(flown_time);
    for (const FlightLog::Kept &field : kept.fields) {
        MatrixXd columns = read(field.name);
        kept.numbers.insert(kept.numbers.end(), columns.data(), columns.data() + columns.size());
    }
}

FlightState Model::flight_state() const {
    int n_numbers = n_parameters() + plan->stepping->n_constants;
    Method method = method_of(run_settings.solver);
    History::Place history = flight.history.place();
    if (method != flight.stepped_by()) history.order = 0;
    return {flown_time, flown_steps, flight.tolerances, flight.step_size,
            history, when_solved, method, run_settings.fixed_step, state,
            Eigen::Map<const VectorXd>(flight.own_numbers(), n_numbers), flown_circulation,
            branch_circulation, awaited, given_aero, last_solved, steps_since_solve,
            held_torque};
}

void Model::resume(const FlightState &from) {
    check_state(from.state);
    auto check_size = [](const VectorXd &numbers, long size, const char *what) {
        if (numbers.size() != size)
            throw std::invalid_argument(std::string("the flight is of another model: its ")
                                        + what + " are " + std::to_string(numbers.size())
                                        + ", not " + std::to_string(size));
    };
    long n_numbers = n_parameters() + plan->stepping->n_constants;
    check_size(from.numbers, n_numbers, "parameters and constants");
    check_size(from.circulation, flown_circulation.size(), "circulations");
    if (from.branch.size()) check_size(from.branch, flown_circulation.size(), "circulations");
    for (const auto *solved : {&from.given_aero, &from.last_solved})
        if (*solved) check_size(**solved, n_solved(), "solved numbers");
    if (from.holding) check_size(*from.holding, system().winches.size(), "winches");
    check_size(Eigen::Map<const VectorXd>(from.history.array.data(), from.history.array.size()),
               long(MAX_ORDER + 1) * n_states(), "numbers of its history");
    if (from.history.order < 0 || from.history.order > MAX_ORDER)
        throw std::invalid_argument("the flight's history is of no order there is");
    auto positive = [](double step) { return step > 0; };
    if (from.history.order
        && !(positive(from.history.step) && std::ranges::all_of(from.history.past_steps, positive)))
        throw std::invalid_argument("the flight's history has a step that is not above 0");
    if (from.awaited) {
        check_size(from.awaited->state, n_states(), "states");
        check_size(from.awaited->numbers, n_numbers, "parameters and constants");
    }
    set_aero_solve(from.aero_solve);
    run_settings.solver = double(from.solver);
    run_settings.fixed_step = from.fixed_step;
    flight.step_by(from.solver);
    solver.reset();
    state = from.state;
    std::ranges::copy(from.numbers, flight.own_numbers());
    flown_circulation = from.circulation;
    branch_circulation = from.branch;
    awaited = from.awaited;
    given_aero = from.given_aero;
    last_solved = from.last_solved;
    held_torque = from.holding;
    steps_since_solve = from.steps_since_solve;
    flight.tolerances = from.tolerances;
    flight.step_size = from.step_size;
    flight.history.go_on_from(from.history);
    flown_time = from.time;
    flown_steps = from.steps;
    read_at.clear();
}

const VectorXd &Model::step(const VectorXd &p, double duration) {
    check(state, p);
    return step_with(p.data(), duration);
}

void Model::warn_once(const std::string &kind, const std::string &warning) {
    if (std::ranges::count(warned, kind)) return;
    warned.push_back(kind);
    warnings += warning + "\n";
}

/// Warn once for each wing of live polars of shapes their network does not know, and once of
/// its flying outside the angles they were sampled at.
void Model::look_at_live_polars() {
    auto rounded = [](double number) {
        std::string text = std::to_string(std::round(100 * number) / 100);
        return text.substr(0, text.find('.') + 3);
    };
    for (size_t k = 0; k < live.size(); k++) {
        if (!live[k]) continue;
        int wing = plan->paneled[k];
        std::string name = "\"" + system().wings[wing].name + "\"";
        double confidence = read("p.live_confidence")(0, network().wings[wing].panels).minCoeff();
        double drift = read("p.live_drift")(0, wing);
        if (confidence < vsm::TRUSTED)
            warn_once("live confidence of " + name,
                      "the live polars of the wing " + name + " are of a section far from those "
                      "their network was trained on: it trusts them by " + rounded(confidence)
                      + " of 1");
        if (drift > 1)
            warn_once("live range of " + name,
                      "the wing " + name + " is solved outside the angles its live polars were "
                      "sampled at, by " + rounded(drift) + " of their reach, where it flies "
                      "their last value");
    }
}

LivePanel Model::live_panel(int panel) const {
    if (!flies_live()) throw std::invalid_argument("the wing does not fly by live polars");
    Model solved(*this);
    solved.refresh(state.data());
    std::optional<LivePanel> found;
    for (size_t k = 0; k < live.size(); k++) {
        const Indices &panels = network().wings[plan->paneled[k]].panels;
        if (!live[k] || (panel >= 0 && !std::ranges::count(panels, panel))) continue;
        LivePanel own = solved.live[k]->panel(panel < 0 ? -1 : panel - panels.front(),
                                              solved.vortex_wings[k].angle_of_attack());
        own.panel += panels.front();
        if (!found || own.confidence < found->confidence) found = own;
    }
    if (!found)
        throw std::out_of_range("no wing on live polars has the panel " + std::to_string(panel));
    return *found;
}

/// The numbers that a solve of what a step holds found, with its `circulation`.
void Model::gather(const VectorXd &circulation, double *solved) const {
    const double *values = const_cast<Integrator &>(flight).values();
    for (int place : solved_places) *solved++ = values[place];
    std::ranges::copy(circulation, solved);
}

/// Go by the parameters `p` and by what a step holds: solved where the step is due a solve, else
/// as the last solve found it.
void Model::solve_for_step(const double *p) {
    int interval = run_settings.aero_interval;
    bool due = !last_solved || (interval > 0 && steps_since_solve >= interval);
    try {
        if (when_solved != AeroSolve::NOW) {
            use(p);
            take_lagged(due);
        } else if (due) {
            set_circulation(flown_circulation);
            set(state, p);
            flown_circulation = circulation();
        } else {
            use(p);
            take(last_solved->data());
        }
    } catch (const std::runtime_error &failure) {
        if (!run_settings.aero_keep_last || !last_solved) throw;
        warn_once("solve", std::string("a solve of the wing's aerodynamics failed, and the step "
                                       "goes by the last that did not: ") + failure.what());
        use(p);
        take(last_solved->data());
        return;
    }
    if (!due) return;
    if (!last_solved) last_solved.emplace(n_solved());
    gather(flown_circulation, last_solved->data());
    steps_since_solve = 0;
}

const VectorXd &Model::step_with(const double *p, double duration) {
    double since = flight.now();
    Method method = method_of(run_settings.solver);
    if (method == Method::EULER && !(run_settings.fixed_step > 0))
        throw std::invalid_argument("fixed_step is not above 0");
    flight.step_by(method);
    flight.fixed_step = run_settings.fixed_step;
    if (given_aero) {
        use(p);
        last_solved = std::exchange(given_aero, {});
        take(last_solved->data());
        steps_since_solve = 0;
    } else if (holds_anything()) {
        solve_for_step(p);
    } else {
        use(p);
    }
    if (flies_live()) look_at_live_polars();
    step_start = state;
    try {
        flight.advance(state.data(), duration);
    } catch (...) {
        state = step_start;
        throw;
    }
    steps_since_solve++;
    flown_time += duration;
    flown_steps++;
    if (!kept.fields.empty()) record();
    flight.add_time(Part::FLIGHT, since);
    return state;
}

void Model::set_aero_solve(AeroSolve when) {
    if (when == when_solved) return;
    when_solved = when;
    awaited.reset();
    solver.reset();
}

Model::Snapshot Model::snapshot() {
    Snapshot now{state, VectorXd(n_parameters() + plan->stepping->n_constants),
                 flown_circulation, branch_circulation, run_settings.min_wind};
    auto constants = std::copy_n(flight.values() + n_states(), n_parameters(), now.numbers.data());
    std::copy_n(flight.own_numbers() + n_parameters(), plan->stepping->n_constants, constants);
    return now;
}

/// Solve what a step holds from `from` in this model's memory, whatever its own flight is at.
void Model::solve_at(const Snapshot &from, double *solved) {
    branch_circulation = from.branch;
    run_settings.min_wind = from.min_wind;
    std::ranges::copy(from.numbers, flight.own_numbers());
    set_circulation(from.circulation);
    set(from.state, nullptr);
    gather(circulation(), solved);
}

/// Put what a solve found in the numbers the flight goes by.
void Model::take(const double *solved) {
    for (int place : solved_places) flight.values()[place] = *solved++;
    std::copy_n(solved, flown_circulation.size(), flown_circulation.data());
}

Model::Solver &Model::own_solver() {
    if (!solver) solver = std::make_shared<Solver>(*this, when_solved == AeroSolve::THREADED);
    return *solver;
}

/// Where the step is `due` a solve, take what the one begun for it found, or with none one from
/// here; else what the last solve found. Begin the solve for the next step where that is due
/// one, which after a solve from here is that same one.
void Model::take_lagged(bool due) {
    bool is_new = !solver;
    Solver &solving = own_solver();
    bool begins = due && !awaited;
    if (due) {
        if (begins) awaited = snapshot();
        if (begins || is_new) solving.begin(*awaited, flight.timed);
        try {
            take(solving.result().data());
        } catch (...) {
            awaited.reset();
            throw;
        }
        flight.seconds[int(Part::CIRCULATION)] += solving.seconds_spent();
    } else {
        take(last_solved->data());
    }
    int interval = run_settings.aero_interval;
    bool next_is_due = interval > 0 && (due ? 1 : steps_since_solve + 1) >= interval;
    if (!next_is_due) {
        awaited.reset();
    } else if (!begins) {
        awaited = snapshot();
        solving.begin(*awaited, flight.timed);
    }
}

void Model::snapshot_aero() {
    use(nullptr);
    own_solver().begin(snapshot(), flight.timed);
}

void Model::solve_aero(double *solved) {
    if (!solver) throw std::logic_error("a solve starts from a snapshot");
    std::ranges::copy(solver->result(), solved);
}

void Model::use_aero(const double *solved) {
    given_aero = Eigen::Map<const VectorXd>(solved, n_solved());
    use(nullptr);
    take(solved); // so that a snapshot before that step starts from it as well
}

void Model::refresh(const double *x) {
    awaited.reset();
    set_circulation(flown_circulation);
    set(Eigen::Map<const VectorXd>(x, n_states()), nullptr);
    flown_circulation = circulation();
}

void Model::rate(const double *x, bool solved, double *rate) {
    if (solved) refresh(x);
    else use(nullptr);
    std::copy_n(flight.rate(x), n_states(), rate);
}

void Model::jacobian(const double *x, bool solved, double *values) {
    const JacobianPattern &pattern = jacobian_pattern(solved);
    if (solved) refresh(x);
    else use(nullptr);
    std::fill_n(values, pattern.row.size(), 0.0);
    if (!solved || !holds_anything()) {
        flight.rate(x);
        return flight.add_jacobian(pattern.slots, values);
    }
    run(range(network().stages.size()), x);
    flight.add_jacobian(pattern.slots, values);
    const std::vector<std::string> states = network().names_of("x."),
                                   parameters = network().names_of("p.");
    SparseMatrix followed = derivative(parameters, network().names_of("d."))
                            * response_at(Eigen::Map<const VectorXd>(x, n_states()), states);
    for (int column = 0; column < followed.outerSize(); column++) {
        auto place = pattern.row.begin() + pattern.column_start[column];
        auto end = pattern.row.begin() + pattern.column_start[column + 1];
        for (SparseMatrix::InnerIterator entry(followed, column); entry; ++entry) {
            place = std::find(place, end, entry.row());
            if (place == end) throw std::logic_error("an entry lies outside of the pattern");
            values[place - pattern.row.begin()] += entry.value();
        }
    }
}

const JacobianPattern &Model::jacobian_pattern(bool solved) {
    std::optional<JacobianPattern> &pattern = patterns[solved && holds_anything()];
    if (pattern) return *pattern;
    const Derivative &planned = plan->stepping->jacobian;
    std::vector<std::set<int>> rows(n_states());
    for (size_t k = 0; k < planned.rows.size(); k++)
        rows[planned.columns[k]].insert(planned.rows[k]);
    if (solved && holds_anything()) {
        // every state that the flow or what is held follows may change every rate that they do
        const std::vector<std::string> states = network().names_of("x.");
        std::set<int> causes, effects;
        for (const auto *fields : {&plan->section_fields, &plan->held_fields})
            if (!fields->empty()) {
                const Derivative &cause = plan->derivatives.get(network(), states, *fields);
                causes.insert(cause.columns.begin(), cause.columns.end());
            }
        std::vector<std::string> following = plan->holding_parameters;
        following.insert(following.end(), plan->solved_parameters.begin(),
                         plan->solved_parameters.end());
        const Derivative &effect =
            plan->derivatives.get(network(), following, network().names_of("d."));
        effects.insert(effect.rows.begin(), effect.rows.end());
        for (int cause : causes) rows[cause].insert(effects.begin(), effects.end());
    }
    pattern.emplace();
    for (const std::set<int> &column : rows) {
        pattern->column_start.push_back(pattern->row.size());
        pattern->row.insert(pattern->row.end(), column.begin(), column.end());
    }
    pattern->column_start.push_back(pattern->row.size());
    for (size_t k = 0; k < planned.rows.size(); k++) {
        auto start = pattern->row.begin() + pattern->column_start[planned.columns[k]];
        pattern->slots.push_back(std::find(start, pattern->row.end(), planned.rows[k])
                                 - pattern->row.begin());
    }
    return *pattern;
}

} // namespace symawe
