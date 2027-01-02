/// The C interface: handles around the library's objects, exceptions turned into messages.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>

#include "convert_settings.hpp"
#include "equilibrium.hpp"
#include "laws.hpp"
#include "run.hpp"
#include "mesh.hpp"
#include "model.hpp"
#include "properties.hpp"
#include "structure.hpp"
#include "symawe_casadi.h"
#include "tube_laws.hpp"

using namespace symawe;
using Eigen::Map;

/// A system, or that of a `model`, whose numbers are then the model's.
struct symawe_system {
    KiteSystem own;
    Model *model = nullptr;
    std::optional<KiteNetwork> network; ///< of the system, once it was asked for a property
    Property property;                  ///< asked for last

    const KiteSystem &system() const { return model ? model->system() : own; }
    /// The system to change as a whole, refused where it is a model's.
    KiteSystem &whole() {
        if (model)
            throw std::invalid_argument("the system of a model changes only by its numbers");
        network.reset();
        return own;
    }
};

/// A log, or that of a `model`.
struct symawe_log {
    FlightLog own;
    const Model *model = nullptr;

    const FlightLog &log() const { return model ? model->log() : own; }
};

struct symawe_model {
    explicit symawe_model(Model built) : model(std::move(built)) {
        system.model = &model;
        log.model = &model;
    }

    Model model;
    Linearization linearization;
    symawe_system system;
    symawe_log log;
    int n_stored = 0; ///< states that the last flight of several steps stored
    std::optional<LivePanel> live_panel; ///< that `symawe_check_live_polar` last looked at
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

/// The state `x`, or the one the model is in where that is null, and likewise its parameters.
VectorXd state_of(const Model &model, const double *x) {
    return x ? vector(x, model.n_states()) : model.present_state();
}
VectorXd parameters_of(const Model &model, const double *p) {
    return p ? vector(p, model.n_parameters()) : model.parameters();
}

template <typename Matrix>
void store(const Matrix &matrix, double *to) {
    MatrixXd columns = matrix;
    std::copy_n(columns.data(), columns.size(), to);
}

VortexSettings settings_of(const symawe_vortex_settings &given) {
    return {given.relaxation, given.rtol, given.max_iterations, given.core_fraction, given.loop,
            given.viscosity, bool(given.elliptic_start), bool(given.lifting_line),
            bool(given.correct_aoa), given.smallest_circulation, given.patience,
            given.improvement, given.anderson_depth, given.anderson_mixing,
            bool(given.anderson_falls_back), given.newton_iterations, given.pseudo_time_step,
            bool(given.newton_falls_back), given.atol, bool(given.from_last),
            bool(given.leg_force), given.span_friction};
}

symawe_vortex_settings given_as(const VortexSettings &settings) {
    return {settings.relaxation, settings.rtol, settings.max_iterations, settings.core_fraction,
            settings.loop, settings.viscosity, settings.elliptic_start, settings.lifting_line,
            settings.correct_aoa, settings.smallest_circulation, settings.patience,
            settings.improvement, settings.anderson_depth, settings.anderson_mixing,
            settings.anderson_falls_back, settings.newton_iterations, settings.pseudo_time_step,
            settings.newton_falls_back, settings.atol, settings.from_last, settings.leg_force,
            settings.span_friction};
}

/// Call `with` the system's list of the components of a `kind`.
template <typename With>
auto with_list(const KiteSystem &system, const std::string &kind, With with) {
    if (kind == "points") return with(system.points);
    if (kind == "segments") return with(system.segments);
    if (kind == "faces") return with(system.faces);
    if (kind == "pulleys") return with(system.pulleys);
    if (kind == "tethers") return with(system.tethers);
    if (kind == "winches") return with(system.winches);
    if (kind == "bodies") return with(system.bodies);
    if (kind == "tubes") return with(system.tubes);
    if (kind == "stations") return with(system.stations);
    if (kind == "flaps") return with(system.flaps);
    if (kind == "wing") return with(system.wings);
    throw std::invalid_argument("there is no kind of component named " + kind);
}

int count_of(const KiteSystem &system, const std::string &kind) {
    return with_list(system, kind, [](const auto &list) { return int(list.size()); });
}

void require_component(const KiteSystem &system, const std::string &kind, int index) {
    int count = count_of(system, kind);
    if (index < 0 || index >= count)
        throw std::out_of_range("there is no " + kind + " number " + std::to_string(index)
                                + " of " + std::to_string(count));
}

/// The system that a document can be written of.
const KiteSystem &document_of(const symawe_system &system) {
    if (system.model)
        throw std::invalid_argument("a document is written of a system, not of a model's");
    return system.own;
}

/// For each wing, or once without one, the point named `base_point`, else the one the wing
/// flies about.
Indices bases_of(const KiteSystem &system, const char *base_point) {
    Indices bases = column(system.wings, &Wing::base_point);
    if (base_point) {
        auto named = std::ranges::find(system.points, base_point, &Point::name);
        if (named == system.points.end())
            throw std::invalid_argument(std::string("no point named ") + base_point);
        bases.assign(std::max<size_t>(bases.size(), 1), named - system.points.begin());
    }
    if (bases.empty() || std::ranges::count(bases, -1))
        throw std::invalid_argument("a system without a wing that hangs from a point needs the "
                                    "base point named that its pose is held about");
    return bases;
}

Branch branch_named(const std::string &name) {
    if (name == "attached") return Branch::ATTACHED;
    if (name == "stalled") return Branch::STALLED;
    throw std::invalid_argument("the branch is attached or stalled, not " + name);
}

symawe_sparse_matrix view(SparseMatrix &matrix) {
    matrix.makeCompressed();
    return {int(matrix.rows()),       int(matrix.cols()),      matrix.outerIndexPtr(),
            matrix.innerIndexPtr(), matrix.valuePtr()};
}

} // namespace

const char *symawe_last_error(void) { return last_error.c_str(); }

const char *symawe_definition(const char *name) {
    return guarded([&] { return definition_text(name); }, nullptr);
}

int symawe_add_laws(const symawe_law *laws) {
    return succeeds([&] {
        for (const symawe_law *one = laws; one->kind; one++)
            add_law(one->kind, one->name, *one->kernel);
    });
}

symawe_system *symawe_read_system(const char *structure, const char *settings,
                                  const char *conditions, int strict) {
    return guarded([&] {
        return new symawe_system{
            .own = read_system(structure, settings, conditions ? conditions : "", strict)};
    }, nullptr);
}

void symawe_free_system(symawe_system *system) { delete system; }

char *symawe_write_system(const symawe_system *system, const char *name) {
    return guarded([&] {
        return strdup(write_system(document_of(*system), name).c_str());
    }, nullptr);
}

void symawe_free_text(char *text) { free(text); }

int symawe_add_mesh(symawe_system *system, const char *aero_geometry, const char *vsm_settings,
                    const char *directory) {
    return succeeds([&] {
        add_mesh(system->whole(), aero_geometry ? aero_geometry : "",
                 vsm_settings ? vsm_settings : "", directory);
    });
}

int symawe_add_project_mesh(symawe_system *system, const char *project, const char *directory) {
    return succeeds([&] { add_project_mesh(system->whole(), project, directory); });
}

int symawe_split_lines(symawe_system *system, int n_parts) {
    return succeeds([&] { split_lines(system->whole(), n_parts); });
}

int symawe_split_tubes(symawe_system *system, int n_parts) {
    return succeeds([&] { split_tubes(system->whole(), n_parts); });
}

int symawe_remove_wing(symawe_system *system) {
    return succeeds([&] { remove_wing(system->whole()); });
}

int symawe_use_live_polars(symawe_system *system, const char *directory,
                           const char *model_size) {
    return succeeds([&] { use_live_polars(system->whole(), directory, model_size); });
}

int symawe_place(symawe_system *system, const char *transforms) {
    return succeeds([&] { place(system->whole(), read_transforms(transforms, system->system())); });
}

int symawe_count(const symawe_system *system, const char *kind) {
    return guarded([&] {
        return count_of(system->system(), kind);
    }, -1);
}

const char *symawe_name(const symawe_system *system, const char *kind, int index) {
    return guarded([&] {
        require_component(system->system(), kind, index);
        return with_list(system->system(), kind,
                         [&](const auto &list) { return list[index].name.c_str(); });
    }, nullptr);
}

int symawe_ends(const symawe_system *system, const char *kind, int index, int *ends) {
    return succeeds([&] {
        const KiteSystem &joined = system->system();
        require_component(joined, kind, index);
        if (kind == std::string("segments"))
            ends[0] = joined.segments[index].src, ends[1] = joined.segments[index].dst;
        else if (kind == std::string("tubes"))
            ends[0] = joined.tubes[index].body_a, ends[1] = joined.tubes[index].body_b;
        else if (kind == std::string("faces"))
            std::ranges::copy(joined.faces[index].points, ends);
        else
            throw std::invalid_argument("only segments, tubes and faces have ends");
    });
}

int symawe_n_properties(const char *kind) {
    return guarded([&] { return int(property_names(kind).size()); }, -1);
}

char *symawe_property_name(const char *kind, int index) {
    return guarded([&] { return strdup(property_names(kind).at(index).c_str()); }, nullptr);
}

namespace {

std::vector<std::string> own_names_of(const symawe_system &system, const std::string &kind,
                                      int index) {
    if (kind != "environment") require_component(system.system(), kind, index);
    return own_property_names(system.system(), kind, index);
}

} // namespace

int symawe_n_own_properties(const symawe_system *system, const char *kind, int index) {
    return guarded([&] { return int(own_names_of(*system, kind, index).size()); }, -1);
}

char *symawe_own_property_name(const symawe_system *system, const char *kind, int index,
                               int number) {
    return guarded([&] {
        return strdup(own_names_of(*system, kind, index).at(number).c_str());
    }, nullptr);
}

int symawe_find_property(symawe_system *system, const char *kind, int index, const char *name,
                         symawe_property *property) {
    return succeeds([&] {
        if (kind != std::string("environment"))
            require_component(system->system(), kind, index);
        Property &found = system->property;
        if (system->model) {
            found = model_property(*system->model, kind, index, name);
        } else {
            if (!system->network) system->network = wire(system->own);
            found = system_property(system->own, *system->network, kind, index, name);
        }
        *property = {found.numbers ? found.numbers : found.worked_out.data(), found.size,
                     found.count, symawe_property_kind(found.kind),
                     found.refusal.empty() ? nullptr : found.refusal.c_str()};
    });
}

symawe_vortex_settings symawe_default_vortex_settings(void) { return given_as({}); }

symawe_vortex_settings symawe_vortex_settings_of(const symawe_system *system, int wing) {
    const std::vector<Wing> &wings = system->system().wings;
    auto has_mesh = [](const Wing &one) { return one.mesh.has_value(); };
    auto found = wing < 0 ? std::ranges::find_if(wings, has_mesh)
                          : wings.begin() + std::min<size_t>(wing, wings.size());
    return given_as(found != wings.end() && found->mesh ? found->mesh->solver : VortexSettings{});
}

symawe_model *symawe_build_model(const symawe_system *system,
                                 const symawe_vortex_settings *vortex, int n_vortex) {
    return guarded([&] {
        std::vector<VortexSettings> settings;
        for (int k = 0; k < n_vortex; k++) settings.push_back(settings_of(vortex[k]));
        return new symawe_model(Model(document_of(*system), settings));
    }, nullptr);
}

symawe_model *symawe_copy_model(const symawe_model *model) {
    return guarded([&] { return new symawe_model(model->model); }, nullptr);
}

void symawe_free_model(symawe_model *model) { delete model; }

symawe_system *symawe_model_system(symawe_model *model) { return &model->system; }

int symawe_n_states(const symawe_model *model) { return model->model.n_states(); }

int symawe_n_parameters(const symawe_model *model) { return model->model.n_parameters(); }

int symawe_initial_state(const symawe_model *model, double *x) {
    std::ranges::copy(model->model.initial_state(), x);
    return 0;
}

int symawe_present_state(const symawe_model *model, double *x) {
    std::ranges::copy(model->model.present_state(), x);
    return 0;
}

int symawe_parameters(const symawe_model *model, double *p) {
    std::ranges::copy(model->model.parameters(), p);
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

const char *symawe_column_name(const symawe_model *model, const char *name, int column) {
    return guarded([&] { return model->model.network().component(name, column).c_str(); },
                   nullptr);
}

int symawe_wing_columns(const symawe_model *model, int wing, const char *part, int *first) {
    return guarded([&] {
        static const std::map<std::string, Indices WingPart::*> PARTS = {
            {"panels", &WingPart::panels}, {"sections", &WingPart::sections},
            {"struts", &WingPart::struts}, {"pairs", &WingPart::pairs}};
        require_component(model->model.system(), "wing", wing);
        auto found = PARTS.find(part);
        if (found == PARTS.end())
            throw std::invalid_argument(std::string("a wing has panels, sections, struts and "
                                                    "pairs, not ") + part);
        const Indices &columns = model->model.network().wings[wing].*found->second;
        *first = columns.empty() ? 0 : columns.front();
        return int(columns.size());
    }, -1);
}

int symawe_free_points(const symawe_model *model, int *points) {
    std::ranges::copy(model->model.free_points(), points);
    return 0;
}

int symawe_evaluate(symawe_model *model, const double *x, const double *p) {
    return succeeds([&] {
        Model &of = model->model;
        of.evaluate(state_of(of, x), parameters_of(of, p));
    });
}

int symawe_read_field(symawe_model *model, const char *name, double *columns) {
    return succeeds([&] { store(model->model.read(name), columns); });
}

int symawe_linearize(symawe_model *model, const double *x, const double *p,
                     const char *const *fields, int n_fields, symawe_sparse_matrix *by_state,
                     symawe_sparse_matrix *by_parameters) {
    return succeeds([&] {
        Model &of = model->model;
        model->linearization =
            of.linearize(state_of(of, x), parameters_of(of, p),
                         {fields, fields + n_fields});
        *by_state = view(model->linearization.by_state);
        *by_parameters = view(model->linearization.by_parameters);
    });
}

int symawe_rate(symawe_model *model, const double *x, int solved, double *rate) {
    return succeeds([&] { model->model.rate(x, solved, rate); });
}

int symawe_refresh(symawe_model *model, const double *x) {
    return succeeds([&] { model->model.refresh(x); });
}

int symawe_holds_anything(const symawe_model *model) { return model->model.holds_anything(); }

int symawe_jacobian_pattern(symawe_model *model, int solved, symawe_sparse_matrix *pattern) {
    return succeeds([&] {
        const JacobianPattern &found = model->model.jacobian_pattern(solved);
        int n = model->model.n_states();
        *pattern = {n, n, found.column_start.data(), found.row.data(), nullptr};
    });
}

int symawe_jacobian(symawe_model *model, const double *x, int solved, double *values) {
    return succeeds([&] { model->model.jacobian(x, solved, values); });
}

symawe_equilibrium_settings symawe_default_equilibrium_settings(void) {
    EquilibriumSettings defaults;
    return {1, nullptr, 0, 0, nullptr, defaults.rtol, defaults.max_iterations};
}

int symawe_find_equilibrium(symawe_model *model, const double *x_guess, const double *p,
                            const symawe_equilibrium_settings *settings, double *x,
                            symawe_equilibrium *found) {
    return succeeds([&] {
        Model &of = model->model;
        EquilibriumSettings given{.flying = bool(settings->flying),
                                  .turn_rate = settings->turn_rate,
                                  .rtol = settings->rtol,
                                  .max_iterations = settings->max_iterations};
        if (settings->hold_pose) given.bases = bases_of(of.system(), settings->base_point);
        if (settings->branch) given.branch = branch_named(settings->branch);
        Equilibrium state =
            find_equilibrium(of, state_of(of, x_guess), parameters_of(of, p), given);
        store(state.x, x);
        for (const KiteBalance &kite : state.kites) {
            *found = {.converged = state.converged,
                      .iterations = state.iterations,
                      .residual = state.residual,
                      .steering_moment = kite.steering_moment,
                      .sideslip = kite.sideslip};
            store(kite.moment, found->moment);
            store(kite.velocity, found++->velocity);
        }
    });
}

int symawe_steer(symawe_model *model, const double *x, const char *base_point, int wing,
                 double moment, double *p) {
    return succeeds([&] {
        Model &of = model->model;
        Indices bases = bases_of(of.system(), base_point);
        if (wing < 0 || wing >= int(bases.size())) require_component(of.system(), "wing", wing);
        store(steer(of, state_of(of, x), vector(p, of.n_parameters()), bases, wing, moment), p);
    });
}

int symawe_find_steady_state(symawe_model *model, const double *x_start, const double *p,
                             double duration, double dt, double *x) {
    return succeeds([&] {
        Model &of = model->model;
        store(find_steady_state(of, state_of(of, x_start),
                                parameters_of(of, p), duration, dt), x);
    });
}

int symawe_reposition(symawe_model *model, const char *transforms, int update_vel, double *x) {
    return succeeds([&] {
        Model &of = model->model;
        store(of.reposition(state_of(of, x), read_transforms(transforms, of.system()),
                            update_vel), x);
    });
}

int symawe_simulate(symawe_model *model, const double *x, const double *p, int n_steps, double dt,
                    const double *torque, double torque_damp, int reposition_every,
                    const char *transforms, int go_on, double *states) {
    return succeeds([&] {
        Model &of = model->model;
        int n_winches = of.system().winches.size();
        Simulation simulation{.dt = dt,
                              .torque = Map<const MatrixXd>(torque, n_winches, n_steps),
                              .torque_damp = torque_damp,
                              .reposition_every = reposition_every,
                              .transforms = {},
                              .goes_on = bool(go_on)};
        if (reposition_every) simulation.transforms = read_transforms(transforms, of.system());
        model->n_stored = 0;
        simulate(of, state_of(of, x), parameters_of(of, p), simulation,
                 [&](const VectorXd &state) {
                     store(state, states + long(model->n_stored++) * of.n_states());
                 });
    });
}

char *symawe_check_run(symawe_model *model, const double *x, const double *p) {
    return guarded(
        [&] {
            Model &of = model->model;
            return strdup(check_run(of, state_of(of, x), parameters_of(of, p))
                              .c_str());
        },
        nullptr);
}

int symawe_segment_stretch_stats(symawe_model *model, const double *x, const double *p,
                                 double *stretch, int *segment) {
    return succeeds([&] {
        Model &of = model->model;
        StretchStats stats = segment_stretch_stats(of, state_of(of, x), parameters_of(of, p));
        stretch[0] = stats.largest, stretch[1] = stats.mean, *segment = stats.segment;
    });
}

char *symawe_write_state(const symawe_model *model, const double *x, const double *p) {
    return guarded(
        [&] {
            const Model &of = model->model;
            return strdup(write_state(of, state_of(of, x), parameters_of(of, p))
                              .c_str());
        },
        nullptr);
}

int symawe_read_state(const symawe_model *model, const char *text, double *x, double *p) {
    return succeeds([&] {
        auto [state, parameters] = read_state(model->model, text);
        store(state, x);
        store(parameters, p);
    });
}

int symawe_tube_lines(const symawe_system *system, const double *body_pos,
                      const double *body_quat, int n_parts, double *places) {
    return succeeds([&] {
        const KiteSystem &joined = system->system();
        if (n_parts < 1) throw std::invalid_argument("a tube's line has at least one part");
        int n = joined.bodies.size();
        store(tube_lines(joined, Eigen::Map<const MatrixXd>(body_pos, 3, n),
                         Eigen::Map<const MatrixXd>(body_quat, 4, n), n_parts),
              places);
    });
}

double symawe_tube_mass(double radius, double length, double areal_density) {
    return guarded([&] { return tube_mass(radius, length, areal_density); }, -1.0);
}

namespace {

InflatedTube inflated(double radius, double pressure, const double *constants) {
    return {radius, pressure, constants ? std::vector(constants, constants + 19)
                                        : std::vector<double>()};
}

/// EA, GA, GJ and EI of a tube as it begins to deform, by its fabric where that is given.
TubeStiffness first_stiffness(const InflatedTube &tube, double of_membrane) {
    return std::isnan(of_membrane) ? breukels_stiffness(tube)
                                   : membrane_stiffness(tube, of_membrane);
}

} // namespace

int symawe_tube_stiffness(double radius, double pressure, const double *constants,
                          double membrane_stiffness, double *stiffness) {
    return succeeds([&] {
        TubeStiffness first =
            first_stiffness(inflated(radius, pressure, constants), membrane_stiffness);
        store(Vector4d(first.axial, first.shear, first.torsion, first.bending), stiffness);
    });
}

int symawe_tube_law(const char *name, int torsion, double radius, double pressure,
                    const double *constants, double membrane_stiffness,
                    struct symawe_tube_law *law) {
    return succeeds([&] {
        InflatedTube tube = inflated(radius, pressure, constants);
        double bending = constants || std::isnan(membrane_stiffness)
                             ? first_stiffness(tube, membrane_stiffness).bending
                             : fabric_bending_stiffness(tube, membrane_stiffness);
        auto laws = torsion ? torsion_laws() : bending_laws(bending);
        if (!laws.contains(name)) {
            std::string known;
            for (const auto &[one, law_of] : laws) known += (known.empty() ? "" : ", ") + one;
            throw std::invalid_argument(std::string("a tube has no law ") + name + " of its "
                                        + (torsion ? "torsion" : "bending") + ", but " + known);
        }
        SofteningLaw found = laws.at(name)(tube);
        *law = {torsion ? breukels_stiffness(tube).torsion : bending, int(found.softening),
                found.limit, found.knee, found.exponent, found.knee_slope};
    });
}

int symawe_tube_law_moment(const struct symawe_tube_law *law, int n, const double *strain,
                           double *moment) {
    return succeeds([&] {
        SofteningLaw softening{Softening(law->softening), law->limit, law->knee, law->exponent,
                               law->knee_slope};
        store(law_moment(law->rigidity, softening, Map<const Eigen::ArrayXd>(strain, n)),
              moment);
    });
}

int symawe_breukels_tip_force(double radius, double pressure, const double *constants, int n,
                              const double *deflection, double *force) {
    return succeeds([&] {
        store(breukels_tip_force(inflated(radius, pressure, constants),
                                 Map<const Eigen::ArrayXd>(deflection, n)), force);
    });
}

double symawe_breukels_collapse(double radius, double pressure, const double *constants) {
    return guarded([&] { return breukels_collapse(inflated(radius, pressure, constants)); },
                   -1.0);
}

int symawe_plate_polar(const char *polar, int n, const double *alpha, double *cl, double *cd) {
    return succeeds([&] {
        PlatePolar plate = plate_polar(polar);
        double first = plate.alpha.front(), step = plate.alpha[1] - first;
        for (int k = 0; k < n; k++) {
            double place = std::clamp((alpha[k] * M_PI / 180 - first) / step, 0.0,
                                      plate.alpha.size() - 1.0);
            int before = std::min<int>(place, plate.alpha.size() - 2);
            cl[k] = std::lerp(plate.cl[before], plate.cl[before + 1], place - before);
            cd[k] = std::lerp(plate.cd[before], plate.cd[before + 1], place - before);
        }
    });
}

int symawe_frame_quaternion(const double *x_dir, const double *ref, int ref_is_y,
                            double *quat) {
    return succeeds([&] {
        store(scalar_first(frame_quaternion(Map<const Vector3d>(x_dir),
                                            Map<const Vector3d>(ref), ref_is_y)), quat);
    });
}

int symawe_convert_settings(const char *settings, const char *structure, const char *tape,
                            const double *tape_lengths, char **new_settings,
                            char **new_structure, char **told) {
    return succeeds([&] {
        std::optional<DepowerTape> given;
        if (tape) given = {tape, tape_lengths[0], tape_lengths[1]};
        Converted converted = convert_settings(settings, structure, given);
        *new_settings = strdup(converted.settings.c_str());
        *new_structure = strdup(converted.structure.c_str());
        *told = strdup(converted.told.c_str());
    });
}

char *symawe_project_file(const char *text, const char *entry) {
    return guarded([&] { return strdup(project_file(text, entry).c_str()); }, nullptr);
}

symawe_run_settings *symawe_run(symawe_model *model) {
    static_assert(sizeof(RunSettings) == sizeof(symawe_run_settings));
    return reinterpret_cast<symawe_run_settings *>(&model->model.run_settings);
}

int symawe_start(symawe_model *model, const double *x, double abstol, double reltol,
                 int warm) {
    return succeeds([&] {
        model->model.start(state_of(model->model, x), {abstol, reltol}, warm);
    });
}

int symawe_fly(symawe_model *model, int n_steps, double duration, const double *parameters,
               double *states) {
    return succeeds([&] {
        Model &of = model->model;
        for (int &k = model->n_stored = 0; k < n_steps; k++) {
            const double *p = parameters + long(k) * of.n_parameters();
            store(parameters ? of.step(vector(p, of.n_parameters()), duration)
                             : of.step(duration),
                  states + long(k) * of.n_states());
        }
    });
}

char *symawe_warnings(symawe_model *model) {
    return strdup(model->model.take_warnings().c_str());
}

int symawe_check_live_polar(symawe_model *model, int panel, symawe_live_panel *found) {
    return succeeds([&] {
        const LivePanel &live = model->live_panel.emplace(model->model.live_panel(panel));
        *found = {live.panel, live.alpha, live.reynolds, live.confidence, live.flow.n_crit,
                  live.flow.xtr_upper, live.flow.xtr_lower, live.contour.size(),
                  int(live.sampled.size())};
    });
}

namespace {

const LivePanel &live_panel_of(const symawe_model *model) {
    if (!model->live_panel) throw std::logic_error("no panel was looked at");
    return *model->live_panel;
}

} // namespace

int symawe_live_contour(const symawe_model *model, double *x, double *y) {
    return succeeds([&] {
        const Contour &contour = live_panel_of(model).contour;
        std::ranges::copy(contour.x, x);
        std::ranges::copy(contour.y, y);
    });
}

int symawe_live_coefficients(const symawe_model *model, const double *alpha, int n,
                             double *coefficients) {
    return succeeds([&] {
        const LivePanel &live = live_panel_of(model);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>> rows(coefficients,
                                                                                    n, 3);
        for (int k = 0; k < n; k++) rows.row(k) = live.coefficients(alpha[k]);
    });
}

int symawe_n_stored(const symawe_model *model) { return model->n_stored; }

long symawe_steps_flown(const symawe_model *model) { return model->model.steps_flown(); }

double symawe_flight_time(const symawe_model *model) { return model->model.time(); }

char *symawe_write_flight(const symawe_model *model) {
    return guarded([&] { return strdup(write_flight(model->model).c_str()); }, nullptr);
}

int symawe_read_flight(symawe_model *model, const char *text) {
    return succeeds([&] { read_flight(model->model, text); });
}

int symawe_keep_log(symawe_model *model, const char *const *fields, int n_fields) {
    return succeeds([&] {
        Model &of = model->model;
        of.keep_log(fields ? std::vector<std::string>(fields, fields + n_fields)
                           : worked_out_fields(of.network()));
    });
}

symawe_log *symawe_log_of(symawe_model *model) { return &model->log; }

int symawe_log_n_steps(const symawe_log *log) { return log->log().n_steps(); }

int symawe_log_n_fields(const symawe_log *log) { return log->log().fields.size(); }

const char *symawe_log_field_name(const symawe_log *log, int index) {
    return guarded([&] { return log->log().fields.at(index).name.c_str(); }, nullptr);
}

int symawe_log_field_shape(const symawe_log *log, const char *name, int *size, int *count) {
    return succeeds([&] {
        const FlightLog::Kept &field = log->log().field(name);
        *size = field.size;
        *count = field.count;
    });
}

const char *symawe_log_column_name(const symawe_log *log, const char *name, int column) {
    return guarded([&] { return log->log().field(name).names.at(column).c_str(); }, nullptr);
}

int symawe_log_time(const symawe_log *log, double *time) {
    return succeeds([&] { std::ranges::copy(log->log().time, time); });
}

int symawe_log_read(const symawe_log *log, const char *name, double *numbers) {
    return succeeds([&] {
        const FlightLog &of = log->log();
        const FlightLog::Kept &field = of.field(name);
        int first = of.first_of(name), extent = field.size * field.count;
        long width = of.n_steps() ? of.numbers.size() / of.n_steps() : 0;
        for (int step = 0; step < of.n_steps(); step++)
            std::copy_n(of.numbers.data() + step * width + first, extent,
                        numbers + long(step) * extent);
    });
}

char *symawe_write_log(const symawe_log *log) {
    return guarded([&] { return strdup(write_log(log->log()).c_str()); }, nullptr);
}

symawe_log *symawe_read_log(const char *text) {
    return guarded([&] { return new symawe_log{read_log(text)}; }, nullptr);
}

void symawe_free_log(symawe_log *log) { delete log; }

int symawe_set_aero_solve(symawe_model *model, int when) {
    return succeeds([&] {
        if (when < SYMAWE_AERO_NOW || when > SYMAWE_AERO_THREADED)
            throw std::invalid_argument("there is no such time of the aerodynamic solve");
        model->model.set_aero_solve(AeroSolve(when));
    });
}

int symawe_aero_solve_of(const symawe_model *model) { return int(model->model.aero_solve()); }

int symawe_n_solved(const symawe_model *model) { return model->model.n_solved(); }

int symawe_snapshot_aero(symawe_model *model) {
    return succeeds([&] { model->model.snapshot_aero(); });
}

int symawe_solve_aero(symawe_model *model, double *solved) {
    return succeeds([&] { model->model.solve_aero(solved); });
}

int symawe_use_aero(symawe_model *model, const double *solved) {
    return succeeds([&] { model->model.use_aero(solved); });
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
