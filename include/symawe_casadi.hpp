/// Kite systems in C++: read, flown, linearized and put in balance. A header alone over the C
/// functions of `symawe_casadi.h`, which do all the work, so that any compiler of C++20 goes with
/// the library as it is shipped. What is not wrapped here is there, and `System::get` and
/// `Model::get` give the handles it takes.
///
///     namespace sc = symawe_casadi;
///     sc::System system = sc::System::read_files("structure.yml", "settings.yml");
///     sc::Model model(system);
///     model.start();
///     sc::Numbers x = model.step(0.05);
///
/// Quantities are SI units unless said otherwise, and indices count from 0. A system or model is
/// used by one thread at a time.
#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "symawe_casadi.h"

namespace symawe_casadi {

using Numbers = std::vector<double>;

/// What the library refuses, with its reason.
struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// Throw where a C function returned the `status` of a failure; else that status.
inline int check(int status) {
    if (status < 0) throw Error(symawe_last_error());
    return status;
}

/// Throw where a C function returned no handle or text; else what it returned.
template <typename Kind>
Kind *check(Kind *found) {
    if (!found) throw Error(symawe_last_error());
    return found;
}

/// A text that the library made, which is freed.
inline std::string taken(char *text) {
    std::unique_ptr<char, void (*)(char *)> own(check(text), symawe_free_text);
    return text;
}

inline std::string read_text(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw Error("cannot read " + path);
    return {std::istreambuf_iterator<char>(file), {}};
}

inline void write_text(const std::string &path, const std::string &text) {
    std::ofstream file(path, std::ios::binary);
    if (!(file << text << std::flush)) throw Error("cannot write " + path);
}

/// Columns of `size` numbers each, one after the other.
struct Table {
    int size, count;
    Numbers numbers;

    Table(int size, int count) : size(size), count(count), numbers(size_t(size) * count) {}
    double &operator()(int row, int column) { return numbers[size_t(size) * column + row]; }
    double operator()(int row, int column) const { return numbers[size_t(size) * column + row]; }
    Numbers column(int k) const {
        return {numbers.begin() + size_t(size) * k, numbers.begin() + size_t(size) * (k + 1)};
    }
};

/// A flight that fails, with the states after its steps until then, a column each.
struct FlightFailed : Error {
    FlightFailed(const std::string &why, Table states) : Error(why), states(std::move(states)) {}
    Table states;
};

/// A sparse matrix by columns, as `symawe_sparse_matrix`.
struct SparseMatrix {
    int n_rows, n_columns;
    std::vector<int> column_start, row;
    Numbers value;

    /// A copy of what the library holds, zeros where that is a pattern alone.
    explicit SparseMatrix(const symawe_sparse_matrix &held)
        : n_rows(held.n_rows), n_columns(held.n_columns),
          column_start(held.column_start, held.column_start + held.n_columns + 1),
          row(held.row, held.row + column_start.back()), value(row.size()) {
        if (held.value) std::copy_n(held.value, value.size(), value.begin());
    }
};

/// One component of a system, whose numbers are read and changed where the library holds them.
/// It is not to outlive its system.
class Component {
public:
    Component(symawe_system *system, std::string kind, int index)
        : system(system), kind(std::move(kind)), index(index) {}

    std::string name() const { return check(symawe_name(system, kind.c_str(), index)); }

    /// The property `name`: where its numbers are and why they may not be changed, if so.
    symawe_property find(const std::string &name) const {
        symawe_property found;
        check(symawe_find_property(system, kind.c_str(), index, name.c_str(), &found));
        return found;
    }

    /// The numbers of a property, column by column.
    Numbers numbers(const std::string &name) const {
        symawe_property found = find(name);
        return {found.numbers, found.numbers + size_t(found.size) * found.count};
    }

    /// The one number of a property.
    double number(const std::string &name) const {
        Numbers found = numbers(name);
        if (found.size() != 1) throw Error(name + " is of several numbers");
        return found[0];
    }

    void set(const std::string &name, const Numbers &given) const {
        symawe_property found = find(name);
        if (found.refusal) throw Error(found.refusal);
        if (given.size() != size_t(found.size) * found.count)
            throw Error(name + " takes " + std::to_string(found.size * found.count) + " numbers");
        std::copy(given.begin(), given.end(), found.numbers);
    }
    void set(const std::string &name, double number) const { set(name, Numbers{number}); }

    /// The names of the properties, those of the own of the law that it follows last.
    std::vector<std::string> properties() const {
        std::vector<std::string> names;
        for (int k = 0; k < check(symawe_n_properties(kind.c_str())); k++)
            names.push_back(taken(symawe_property_name(kind.c_str(), k)));
        for (int k = 0; k < check(symawe_n_own_properties(system, kind.c_str(), index)); k++)
            names.push_back(taken(symawe_own_property_name(system, kind.c_str(), index, k)));
        return names;
    }

private:
    symawe_system *system;
    std::string kind;
    int index;
};

/// A kite system. A copy is the same system.
class System {
public:
    /// The system of the texts of documents, as `symawe_read_system` reads them, `conditions`
    /// empty for none.
    System(const std::string &structure, const std::string &settings,
           const std::string &conditions = "", bool strict = true)
        : handle(check(symawe_read_system(structure.c_str(), settings.c_str(),
                                          conditions.empty() ? nullptr : conditions.c_str(),
                                          strict)),
                 symawe_free_system) {}

    /// One that something else holds, such as a model.
    explicit System(std::shared_ptr<symawe_system> held) : handle(std::move(held)) {}

    /// The system of the documents at these paths.
    static System read_files(const std::string &structure, const std::string &settings,
                             const std::string &conditions = "", bool strict = true) {
        return {read_text(structure), read_text(settings),
                conditions.empty() ? "" : read_text(conditions), strict};
    }

    /// The system of the files that the project file at `path` names, with their aerodynamic mesh
    /// where the `conditions` give none; `networks` is the directory of NeuralFoil's.
    static System read_project(const std::string &path, const std::string &networks,
                               const std::string &conditions = "") {
        std::string project = read_text(path);
        std::string folder = path.substr(0, path.find_last_of("/\\") + 1);
        auto file = [&](const char *entry) {
            return folder + taken(symawe_project_file(project.c_str(), entry));
        };
        System found = read_files(file("structural_geometry"), file("sim_settings"), conditions);
        check(symawe_add_project_mesh(found.get(), path.c_str(), networks.c_str()));
        return found;
    }

    /// How many components of a `kind` there are, as `symawe_count` names them.
    int count(const std::string &kind) const { return check(symawe_count(get(), kind.c_str())); }

    std::vector<std::string> names(const std::string &kind) const {
        std::vector<std::string> found;
        for (int k = 0; k < count(kind); k++)
            found.push_back(check(symawe_name(get(), kind.c_str(), k)));
        return found;
    }

    Component component(const std::string &kind, int index) const {
        if (index < 0 || index >= count(kind))
            throw Error("no number " + std::to_string(index) + " of the " + kind);
        return {get(), kind, index};
    }
    Component component(const std::string &kind, const std::string &name) const {
        std::vector<std::string> all = names(kind);
        auto at = std::find(all.begin(), all.end(), name);
        if (at == all.end()) throw Error("no " + kind + " named " + name);
        return {get(), kind, int(at - all.begin())};
    }
    Component component(const std::string &kind, const char *name) const {
        return component(kind, std::string(name));
    }
    Component environment() const { return {get(), "environment", 0}; }

    /// The two points of one of the "segments" or bodies of one of the "tubes".
    std::pair<int, int> ends(const std::string &kind, int index) const {
        int found[2];
        check(symawe_ends(get(), kind.c_str(), index, found));
        return {found[0], found[1]};
    }

    /// Where the points at `parts` equal parts of every tube are, (3, (parts + 1) tubes), of
    /// bodies at `body_pos` and `body_quat`.
    Table tube_lines(const Numbers &body_pos, const Numbers &body_quat, int parts = 12) const {
        size_t bodies = count("bodies");
        if (body_pos.size() != 3 * bodies || body_quat.size() != 4 * bodies)
            throw Error("every body has a place of 3 and a rotation of 4 numbers");
        Table places(3, (parts + 1) * count("tubes"));
        check(symawe_tube_lines(get(), body_pos.data(), body_quat.data(), parts,
                                places.numbers.data()));
        return places;
    }

    /// Give the wing its aerodynamic mesh from files, as `symawe_add_mesh`; a path is empty for
    /// none.
    void add_mesh(const std::string &networks, const std::string &aero_geometry = "",
                  const std::string &vsm_settings = "") {
        check(symawe_add_mesh(get(), aero_geometry.empty() ? nullptr : aero_geometry.c_str(),
                              vsm_settings.empty() ? nullptr : vsm_settings.c_str(),
                              networks.c_str()));
    }
    void use_live_polars(const std::string &networks, const std::string &model_size = "xlarge") {
        check(symawe_use_live_polars(get(), networks.c_str(), model_size.c_str()));
    }
    void split_lines(int n_parts) { check(symawe_split_lines(get(), n_parts)); }
    void split_tubes(int n_parts) { check(symawe_split_tubes(get(), n_parts)); }
    void remove_wing() { check(symawe_remove_wing(get())); }

    /// Turn the system to where the document `transforms` puts it, as `symawe_place`.
    void place(const std::string &transforms) { check(symawe_place(get(), transforms.c_str())); }

    /// The system as it is placed, as the structure document `name`.
    std::string document(const std::string &name) const {
        return taken(symawe_write_system(get(), name.c_str()));
    }

    symawe_system *get() const { return handle.get(); }

private:
    std::shared_ptr<symawe_system> handle;
};

/// The time of a flight and some of its fields after each of its steps.
class Log {
public:
    explicit Log(std::shared_ptr<symawe_log> held) : handle(std::move(held)) {}

    static Log load(const std::string &path) {
        return Log({check(symawe_read_log(read_text(path).c_str())), symawe_free_log});
    }
    void save(const std::string &path) const { write_text(path, taken(symawe_write_log(get()))); }

    int n_steps() const { return symawe_log_n_steps(get()); }

    std::vector<std::string> fields() const {
        std::vector<std::string> names;
        for (int k = 0; k < symawe_log_n_fields(get()); k++)
            names.push_back(check(symawe_log_field_name(get(), k)));
        return names;
    }

    /// The name of the component of a `column` of a field.
    std::string column_name(const std::string &field, int column) const {
        return check(symawe_log_column_name(get(), field.c_str(), column));
    }

    Numbers time() const {
        Numbers found(n_steps());
        check(symawe_log_time(get(), found.data()));
        return found;
    }

    /// A `field` after every step, whose columns are the components of one step after the other.
    Table operator[](const std::string &field) const {
        int size, count;
        check(symawe_log_field_shape(get(), field.c_str(), &size, &count));
        Table found(size, count * n_steps());
        check(symawe_log_read(get(), field.c_str(), found.numbers.data()));
        return found;
    }

    symawe_log *get() const { return handle.get(); }

private:
    std::shared_ptr<symawe_log> handle;
};

/// Where the numbers of a field are: `count` columns of `size`, from `first` on in the state or
/// the parameters, or -1.
struct Shape {
    int size, count, first;
};

/// A state in balance and an equilibrium of each wing's kite.
struct Balance {
    Numbers x;
    std::vector<symawe_equilibrium> kites;

    bool converged() const {
        return std::all_of(kites.begin(), kites.end(),
                           [](const symawe_equilibrium &kite) { return kite.converged; });
    }
};

/// What a simulation is given besides its steps, as `symawe_simulate` takes it.
struct Simulation {
    double torque_damp = 0.9;
    int reposition_every = 0;
    std::string transforms = "{transforms: []}";
    bool go_on = false;
};

/// The model x' = f(x, p) of a system, which later changes of that do not reach. A copy is a model
/// of its own. A state or parameters that are empty stand for the model's own.
class Model {
public:
    /// With `vortex` settings, one for all wings or one for each, the circulation is solved.
    explicit Model(const System &system, const std::vector<symawe_vortex_settings> &vortex = {})
        : Model(symawe_build_model(system.get(), vortex.data(), int(vortex.size()))) {}

    Model(const Model &other) : Model(symawe_copy_model(other.get())) {}
    Model(Model &&) = default;
    Model &operator=(Model other) {
        handle = std::move(other.handle);
        return *this;
    }

    /// The system whose numbers are the model's own.
    System system() const {
        return System(std::shared_ptr<symawe_system>(handle, check(symawe_model_system(get()))));
    }
    /// How the model is flown, to read and to change.
    symawe_run_settings &run() const { return *check(symawe_run(get())); }

    int n_states() const { return symawe_n_states(get()); }
    int n_parameters() const { return symawe_n_parameters(get()); }

    std::vector<std::string> fields() const {
        std::vector<std::string> names;
        for (int k = 0; k < symawe_n_fields(get()); k++)
            names.push_back(check(symawe_field_name(get(), k)));
        return names;
    }
    Shape shape(const std::string &field) const {
        Shape found;
        check(symawe_field_shape(get(), field.c_str(), &found.size, &found.count, &found.first));
        return found;
    }
    /// The name of the component of a `column` of a field.
    std::string column_name(const std::string &field, int column) const {
        return check(symawe_column_name(get(), field.c_str(), column));
    }
    /// The first column and how many the wing number `wing` has in the fields of a `part` of all.
    std::pair<int, int> wing_columns(int wing, const std::string &part) const {
        int first;
        int count = check(symawe_wing_columns(get(), wing, part.c_str(), &first));
        return {first, count};
    }
    /// The points that the columns of `x.pos` belong to.
    std::vector<int> free_points() const {
        std::vector<int> found(shape("x.pos").count);
        check(symawe_free_points(get(), found.data()));
        return found;
    }

    /// The state of the system as given.
    Numbers initial_state() const { return filled(n_states(), symawe_initial_state); }
    /// The state that the model's flight is at.
    Numbers state() const { return filled(n_states(), symawe_present_state); }
    Numbers parameters() const { return filled(n_parameters(), symawe_parameters); }

    /// Where the numbers of `field` are in a state or parameters.
    double *part(Numbers &vector, const std::string &field) const {
        Shape at = shape(field);
        int length = field.starts_with("x.") ? n_states() : n_parameters();
        if (at.first < 0 || vector.size() != size_t(length))
            throw Error(field + " is no part of this vector");
        return vector.data() + at.first;
    }

    /// Find every field at a state and parameters, for `field` to read.
    void evaluate(const Numbers &x = {}, const Numbers &p = {}) {
        check(symawe_evaluate(get(), state_of(x), parameters_of(p)));
    }
    /// A field where the model was last evaluated.
    Table field(const std::string &name) const {
        Shape at = shape(name);
        Table found(at.size, at.count);
        check(symawe_read_field(get(), name.c_str(), found.numbers.data()));
        return found;
    }

    /// The derivatives of the `fields`, or without any of the state's rate, to the state and to
    /// the parameters.
    std::pair<SparseMatrix, SparseMatrix> linearize(const Numbers &x = {}, const Numbers &p = {},
                                                    const std::vector<std::string> &of = {}) {
        symawe_sparse_matrix by_state, by_parameters;
        check(symawe_linearize(get(), state_of(x), parameters_of(p), pointers(of).data(),
                               int(of.size()), &by_state, &by_parameters));
        return {SparseMatrix(by_state), SparseMatrix(by_parameters)};
    }

    /// The rate x' with the model's own parameters, and its Jacobian, for a solver of others.
    /// What the model holds over a step is `solved` at every call, or stays as `refresh` found it.
    Numbers rate(const Numbers &x, bool solved = false) {
        Numbers found(n_states());
        check(symawe_rate(get(), state_of(x), solved, found.data()));
        return found;
    }
    SparseMatrix jacobian(const Numbers &x, bool solved = false) {
        symawe_sparse_matrix pattern;
        check(symawe_jacobian_pattern(get(), solved, &pattern));
        SparseMatrix found(pattern);
        check(symawe_jacobian(get(), state_of(x), solved, found.value.data()));
        return found;
    }
    void refresh(const Numbers &x) { check(symawe_refresh(get(), state_of(x))); }

    /// The quasi-steady state near `x_guess`, as `symawe_find_equilibrium`.
    Balance find_equilibrium(const Numbers &x_guess = {}, const Numbers &p = {},
                             const symawe_equilibrium_settings &settings =
                                 symawe_default_equilibrium_settings()) {
        Balance found = {Numbers(n_states()), {}};
        found.kites.resize(std::max(system().count("wing"), 1));
        check(symawe_find_equilibrium(get(), state_of(x_guess), parameters_of(p), &settings,
                                      found.x.data(), found.kites.data()));
        return found;
    }

    /// The parameters with loads added that turn a kite about its tether with a `moment`, seen
    /// from `base_point` or, empty, the point that the wing flies about.
    Numbers steer(const Numbers &x, const Numbers &p, double moment, int wing = 0,
                  const std::string &base_point = "") {
        Numbers steered = p.empty() ? parameters() : p;
        parameters_of(steered);
        check(symawe_steer(get(), state_of(x), base_point.empty() ? nullptr : base_point.c_str(),
                           wing, moment, steered.data()));
        return steered;
    }

    /// The state after flying for `duration` in steps of `dt`, as `symawe_find_steady_state`.
    Numbers find_steady_state(const Numbers &x, const Numbers &p, double duration, double dt) {
        Numbers found(n_states());
        check(symawe_find_steady_state(get(), state_of(x), parameters_of(p), duration, dt,
                                       found.data()));
        return found;
    }

    /// The state turned to where the document `transforms` puts it, as `symawe_reposition`.
    Numbers reposition(const Numbers &x, const std::string &transforms, bool update_vel = false) {
        Numbers turned = x.empty() ? state() : x;
        state_of(turned);
        check(symawe_reposition(get(), transforms.c_str(), update_vel, turned.data()));
        return turned;
    }

    /// Begin a flight at a state, with the tolerances of `run`; a `warm` one takes the
    /// circulation from where the model was last evaluated.
    void start(const Numbers &x = {}, bool warm = false) {
        check(symawe_start(get(), state_of(x), run().abs_tol, run().rel_tol, warm));
    }
    /// The state after one more step of `duration` with parameters `p` held.
    Numbers step(double duration, const Numbers &p = {}) {
        parameters_of(p);
        return flown(1, [&](double *states) {
            return symawe_fly(get(), 1, duration, p.empty() ? nullptr : p.data(), states);
        }).numbers;
    }
    /// The states after `n_steps` more of `duration`, a column each, with the model's own
    /// parameters.
    Table fly(int n_steps, double duration) {
        return flown(n_steps, [&](double *states) {
            return symawe_fly(get(), n_steps, duration, nullptr, states);
        });
    }
    /// The same with a column of `parameters` for each step.
    Table fly(const Table &parameters, double duration) {
        if (parameters.size != n_parameters()) throw Error("each step takes all parameters");
        return flown(parameters.count, [&](double *states) {
            return symawe_fly(get(), parameters.count, duration, parameters.numbers.data(),
                              states);
        });
    }
    /// The states after each step of `dt` from `x`, with a column of winch torques for each.
    Table simulate(const Numbers &x, const Numbers &p, const Table &torque, double dt,
                   const Simulation &with = {}) {
        if (torque.size != shape("p.torque").count) throw Error("every winch takes a torque");
        const double *from = state_of(x), *by = parameters_of(p);
        return flown(torque.count, [&](double *states) {
            return symawe_simulate(get(), from, by, torque.count, dt, torque.numbers.data(),
                                   with.torque_damp, with.reposition_every,
                                   with.transforms.c_str(), with.go_on, states);
        });
    }
    double flight_time() const { return symawe_flight_time(get()); }

    /// What the model warned of since this was last asked, a line each.
    std::string warnings() { return taken(symawe_warnings(get())); }
    /// Throw where a state and parameters would break a run; else what is suspicious of them.
    std::string check_run(const Numbers &x = {}, const Numbers &p = {}) {
        return taken(symawe_check_run(get(), state_of(x), parameters_of(p)));
    }

    /// Keep a log of the flight from here on, of `fields` besides the state or of all.
    Log keep_log(const std::optional<std::vector<std::string>> &fields = {}) {
        std::vector<const char *> names = pointers(fields.value_or(std::vector<std::string>{}));
        const char *none = nullptr;
        check(symawe_keep_log(get(), !fields ? nullptr : names.empty() ? &none : names.data(),
                              int(names.size())));
        return log();
    }
    /// The log that the model keeps, as it grows.
    Log log() const {
        return Log(std::shared_ptr<symawe_log>(handle, check(symawe_log_of(get()))));
    }

    /// Write a state and parameters as a file, and read them.
    void save_state(const std::string &path, const Numbers &x = {}, const Numbers &p = {}) const {
        write_text(path, taken(symawe_write_state(get(), state_of(x), parameters_of(p))));
    }
    std::pair<Numbers, Numbers> load_state(const std::string &path) const {
        std::pair<Numbers, Numbers> found = {Numbers(n_states()), Numbers(n_parameters())};
        check(symawe_read_state(get(), read_text(path).c_str(), found.first.data(),
                                found.second.data()));
        return found;
    }
    /// Write where the flight is as a file, and go on from there to the last bit.
    void save_flight(const std::string &path) const {
        write_text(path, taken(symawe_write_flight(get())));
    }
    void load_flight(const std::string &path) {
        check(symawe_read_flight(get(), read_text(path).c_str()));
    }

    /// When a step solves what it holds of the aerodynamics.
    void set_aero_solve(symawe_aero_solve when) { check(symawe_set_aero_solve(get(), when)); }
    symawe_aero_solve aero_solve() const { return symawe_aero_solve(symawe_aero_solve_of(get())); }
    /// The same by a worker of one's own, as `symawe_solve_aero` says.
    void snapshot_aero() { check(symawe_snapshot_aero(get())); }
    Numbers solve_aero() const {
        Numbers solved(symawe_n_solved(get()));
        check(symawe_solve_aero(get(), solved.data()));
        return solved;
    }
    void use_aero(const Numbers &solved) {
        if (solved.size() != size_t(symawe_n_solved(get())))
            throw Error("these are not the numbers of a solve of this model");
        check(symawe_use_aero(get(), solved.data()));
    }

    void set_timed(bool timed) { symawe_set_timed(get(), timed); }
    symawe_statistics statistics() const { return symawe_flight_statistics(get()); }

    symawe_model *get() const { return handle.get(); }

private:
    explicit Model(symawe_model *made) : handle(check(made), symawe_free_model) {}

    static const double *checked(const Numbers &given, int count, const char *what) {
        if (given.empty()) return nullptr;
        if (given.size() != size_t(count))
            throw Error("the model has " + std::to_string(count) + " " + what + ", not "
                        + std::to_string(given.size()));
        return given.data();
    }
    const double *state_of(const Numbers &x) const { return checked(x, n_states(), "states"); }
    const double *parameters_of(const Numbers &p) const {
        return checked(p, n_parameters(), "parameters");
    }

    static std::vector<const char *> pointers(const std::vector<std::string> &names) {
        std::vector<const char *> found;
        for (const std::string &name : names) found.push_back(name.c_str());
        return found;
    }

    Numbers filled(int count, int (*fill)(const symawe_model *, double *)) const {
        Numbers found(count);
        check(fill(get(), found.data()));
        return found;
    }

    /// The states that `fly` stores, thrown with why it failed where it did.
    template <typename Fly>
    Table flown(int n_steps, Fly &&fly) {
        Table states(n_states(), n_steps);
        if (fly(states.numbers.data()) == 0) return states;
        std::string why = symawe_last_error();
        states.count = symawe_n_stored(get());
        states.numbers.resize(size_t(states.size) * states.count);
        throw FlightFailed(why, std::move(states));
    }

    std::shared_ptr<symawe_model> handle;
};

} // namespace symawe_casadi
