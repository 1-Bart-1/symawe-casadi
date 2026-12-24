/// The C interface: handles around the library's objects, exceptions turned into messages.
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "model.hpp"
#include "structure.hpp"
#include "symawe_casadi.h"

using namespace symawe;
using Eigen::Map;

struct symawe_system {
    KiteSystem system;
};

struct symawe_model {
    Model model;
    Linearization linearization;
};

struct symawe_wing {
    VortexWing wing;
    std::optional<WingFlow> solved; ///< the flow last solved, where that succeeded
};

namespace {

thread_local std::string last_error;

/// The result of `call`, or `failed` where it throws.
template <typename Call>
auto guarded(Call call, std::invoke_result_t<Call> failed) -> std::invoke_result_t<Call> {
    try {
        return call();
    } catch (const std::exception &error) {
        last_error = error.what();
        return failed;
    }
}

/// 0, or -1 where `call` throws.
template <typename Call>
int succeeds(Call call) {
    return guarded([&] { return call(), 0; }, -1);
}

VectorXd vector(const double *from, int n) { return Map<const VectorXd>(from, n); }

template <typename Matrix>
void store(const Matrix &matrix, double *to) {
    MatrixXd columns = matrix;
    std::copy_n(columns.data(), columns.size(), to);
}

VortexSettings settings_of(const symawe_vortex_settings &given) {
    return {given.relaxation, given.rtol, given.max_iterations, given.core_fraction};
}

const WingFlow &solved_flow(const symawe_wing *wing) {
    if (!wing->solved) throw std::logic_error("the wing has not been solved in a flow");
    return *wing->solved;
}

/// Call `with` the system's list of the components of a `kind`.
template <typename With>
auto with_list(const KiteSystem &system, const std::string &kind, With with) {
    if (kind == "points") return with(system.points);
    if (kind == "segments") return with(system.segments);
    if (kind == "pulleys") return with(system.pulleys);
    if (kind == "tethers") return with(system.tethers);
    if (kind == "winches") return with(system.winches);
    if (kind == "bodies") return with(system.bodies);
    if (kind == "tubes") return with(system.tubes);
    throw std::invalid_argument("there is no kind of component named " + kind);
}

symawe_sparse_matrix view(SparseMatrix &matrix) {
    matrix.makeCompressed();
    return {int(matrix.rows()),       int(matrix.cols()),      matrix.outerIndexPtr(),
            matrix.innerIndexPtr(), matrix.valuePtr()};
}

} // namespace

const char *symawe_last_error(void) { return last_error.c_str(); }

symawe_system *symawe_read_system(const char *structure, const char *settings,
                                  const char *conditions) {
    return guarded([&] {
        return new symawe_system{read_system(structure, settings, conditions ? conditions : "")};
    }, nullptr);
}

void symawe_free_system(symawe_system *system) { delete system; }

char *symawe_write_system(const symawe_system *system, const char *name) {
    return guarded([&] { return strdup(write_system(system->system, name).c_str()); }, nullptr);
}

void symawe_free_text(char *text) { free(text); }

int symawe_split_lines(symawe_system *system, int n_parts) {
    return succeeds([&] { split_lines(system->system, n_parts); });
}

int symawe_split_tubes(symawe_system *system, int n_parts) {
    return succeeds([&] { split_tubes(system->system, n_parts); });
}

int symawe_remove_wing(symawe_system *system) {
    return succeeds([&] { remove_wing(system->system); });
}

int symawe_count(const symawe_system *system, const char *kind) {
    return guarded([&] {
        return with_list(system->system, kind, [](const auto &list) { return int(list.size()); });
    }, -1);
}

const char *symawe_name(const symawe_system *system, const char *kind, int index) {
    return guarded([&] {
        return with_list(system->system, kind,
                         [&](const auto &list) { return list.at(index).name.c_str(); });
    }, nullptr);
}

symawe_vortex_settings symawe_default_vortex_settings(void) {
    VortexSettings settings;
    return {settings.relaxation, settings.rtol, settings.max_iterations, settings.core_fraction};
}

symawe_model *symawe_build_model(const symawe_system *system,
                                 const symawe_vortex_settings *vortex) {
    return guarded([&] {
        std::optional<VortexSettings> settings;
        if (vortex) settings = settings_of(*vortex);
        return new symawe_model{Model(system->system, settings), {}};
    }, nullptr);
}

symawe_model *symawe_copy_model(const symawe_model *model) {
    return guarded([&] { return new symawe_model{model->model, {}}; }, nullptr);
}

void symawe_free_model(symawe_model *model) { delete model; }

int symawe_n_states(const symawe_model *model) { return model->model.n_states(); }

int symawe_n_parameters(const symawe_model *model) { return model->model.n_parameters(); }

int symawe_initial_state(const symawe_model *model, double *x) {
    std::ranges::copy(model->model.initial_state(), x);
    return 0;
}

int symawe_initial_parameters(const symawe_model *model, double *p) {
    std::ranges::copy(model->model.initial_parameters(), p);
    return 0;
}

int symawe_n_fields(const symawe_model *model) { return model->model.network().fields.size(); }

const char *symawe_field_name(const symawe_model *model, int index) {
    return guarded([&] { return model->model.network().fields.at(index).name.c_str(); }, nullptr);
}

int symawe_field_shape(const symawe_model *model, const char *name, int *size, int *count,
                       int *first) {
    return succeeds([&] {
        const Field &field = model->model.network().field(name);
        *size = field.size, *count = field.count, *first = -1;
        if (field.name.starts_with("x.")) *first = field.offset;
        if (field.name.starts_with("p.")) *first = field.offset - model->model.n_states();
    });
}

int symawe_free_points(const symawe_model *model, int *points) {
    std::ranges::copy(model->model.free_points(), points);
    return 0;
}

int symawe_n_tubes(const symawe_model *model) { return model->model.tube_bodies().size() / 2; }

int symawe_segment_points(const symawe_model *model, int *points) {
    std::ranges::copy(model->model.segment_points(), points);
    return 0;
}

int symawe_segment_winches(const symawe_model *model, int *winches) {
    std::ranges::copy(model->model.segment_winches(), winches);
    return 0;
}

int symawe_tube_bodies(const symawe_model *model, int *bodies) {
    std::ranges::copy(model->model.tube_bodies(), bodies);
    return 0;
}

int symawe_evaluate(symawe_model *model, const double *x, const double *p) {
    return succeeds([&] {
        Model &of = model->model;
        of.evaluate(vector(x, of.n_states()), vector(p, of.n_parameters()));
    });
}

int symawe_read_field(symawe_model *model, const char *name, double *columns) {
    return succeeds([&] { store(model->model.read(name), columns); });
}

int symawe_linearize(symawe_model *model, const double *x, const double *p,
                     symawe_sparse_matrix *by_state, symawe_sparse_matrix *by_parameters) {
    return succeeds([&] {
        Model &of = model->model;
        model->linearization =
            of.linearize(vector(x, of.n_states()), vector(p, of.n_parameters()));
        *by_state = view(model->linearization.by_state);
        *by_parameters = view(model->linearization.by_parameters);
    });
}

int symawe_find_trim(symawe_model *model, const double *x_guess, const double *p,
                     double tolerance, double *x) {
    return succeeds([&] {
        Model &of = model->model;
        store(of.find_trim(vector(x_guess, of.n_states()), vector(p, of.n_parameters()),
                           tolerance), x);
    });
}

int symawe_start(symawe_model *model, const double *x, double abstol, double reltol) {
    return succeeds([&] {
        model->model.start(vector(x, model->model.n_states()), {abstol, reltol});
    });
}

int symawe_fly(symawe_model *model, int n_steps, double duration, const double *parameters,
               double *states) {
    return succeeds([&] {
        Model &of = model->model;
        for (int k = 0; k < n_steps; k++)
            store(of.step(vector(parameters + long(k) * of.n_parameters(), of.n_parameters()),
                          duration),
                  states + long(k) * of.n_states());
    });
}

void symawe_set_timed(symawe_model *model, int timed) { model->model.set_timed(timed); }

symawe_statistics symawe_flight_statistics(const symawe_model *model) {
    const Integrator &flight = model->model.integrator();
    auto seconds = [&](Part part) { return flight.seconds[int(part)]; };
    return {.rates = flight.evaluations.rates,
            .jacobians = flight.evaluations.jacobians,
            .factorizations = flight.evaluations.factorizations,
            .steps = flight.evaluations.steps,
            .rejected = flight.evaluations.rejected,
            .right_hand_side_seconds = seconds(Part::RIGHT_HAND_SIDE),
            .jacobian_seconds = seconds(Part::JACOBIAN),
            .factorization_seconds = seconds(Part::FACTORIZATION),
            .solve_seconds = seconds(Part::SOLVE),
            .circulation_seconds = seconds(Part::CIRCULATION),
            .total_seconds = seconds(Part::FLIGHT)};
}

symawe_wing *symawe_build_wing(int n_panels, int n_angles, const double *alpha, const double *cl,
                               const double *cd, const double *cm,
                               const symawe_vortex_settings *settings) {
    return guarded([&] {
        auto table = [&](const double *values) {
            return MatrixXd(Map<const MatrixXd>(values, n_panels, n_angles));
        };
        Polars polars{{alpha, alpha + n_angles}, table(cl), table(cd), table(cm)};
        return new symawe_wing{
            VortexWing(std::make_shared<VortexPlan>(std::move(polars), settings_of(*settings))),
            {}};
    }, nullptr);
}

void symawe_free_wing(symawe_wing *wing) { delete wing; }

int symawe_solve_wing(symawe_wing *wing, const double *le, const double *te,
                      const double *inflow, double *circulation, double *induced_vel,
                      double *chord_weight) {
    return succeeds([&] {
        int n = wing->wing.plan->n_panels();
        auto columns = [](const double *values, int count) {
            return Matrix3Xd(Map<const Matrix3Xd>(values, 3, count));
        };
        WingFlow flow{columns(le, n + 1), columns(te, n + 1), columns(inflow, n)};
        wing->solved.reset();
        wing->wing.circulation = vector(circulation, n);
        wing->wing.solve(flow);
        wing->solved = flow;
        store(wing->wing.circulation, circulation);
        store(wing->wing.induced_velocity(), induced_vel);
        store(wing->wing.chord_weights(), chord_weight);
    });
}

int symawe_wing_sensitivity(symawe_wing *wing, double *sensitivity) {
    return succeeds([&] {
        solved_flow(wing);
        store(wing->wing.sensitivity(), sensitivity);
    });
}

int symawe_wing_coefficients(const symawe_wing *wing, double rho, const double *reference_point,
                             double area, const double *spanwise, double *into) {
    return succeeds([&] {
        WingCoefficients found = coefficients(wing->wing, solved_flow(wing), rho,
                                              Vector3d(reference_point), area,
                                              Vector3d(spanwise));
        into[0] = found.lift, into[1] = found.drag, into[2] = found.side;
        store(found.moment, into + 3);
    });
}
