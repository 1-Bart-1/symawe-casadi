#include "run.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <functional>
#include <stdexcept>

#include "document.hpp"
#include "settings.hpp"

namespace symawe {
namespace {

/// Below which an inertia [kg m^2] is suspicious.
constexpr double SMALL_INERTIA = 1e-6;

/// The names of the components of a `field`, none where its columns have no names.
std::vector<std::string> names_in(const Model &model, const std::string &field) {
    auto found = model.network().names.find(field);
    return found == model.network().names.end() ? std::vector<std::string>() : found->second;
}

/// Goes over the numbers of a run.
class Inspection {
public:
    explicit Inspection(Model &model) : model(model), system(model.system()) {}

    std::string warnings, errors;

    /// Whether every number of the `vector` that starts at `first` in the fields is one.
    void look_for_nan(const VectorXd &vector, const std::string &prefix, int first) {
        for (const Field *field : model.network().fields_of(prefix))
            for (int k = 0; k < field->count; k++)
                for (int row = 0; row < field->size; row++)
                    if (!std::isfinite(vector[field->at(row, k) - first])) {
                        add(errors, field->name, k, "is not finite");
                        break;
                    }
    }

    void look_at_masses() {
        MatrixXd mass = model.read("mass");
        for (int k : model.free_points())
            if (!(mass(0, k) > 0)) add(errors, "mass", k, "must be positive");
        warn("p.extra_mass", "is negative", [](double value) { return value < 0; });
        for (size_t k = 0; k < system.bodies.size(); k++) {
            if (system.bodies[k].fixed) continue;
            if (!(model.read("body_mass")(0, k) > 0)) {
                add(errors, "body_mass", k, "must be positive");
                continue;
            }
            Eigen::Matrix3d tensor = matrix_of(model.read("body_inertia").col(k));
            double least =
                Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d>(tensor).eigenvalues()[0];
            if (!(least > 0))
                add(errors, "body_inertia", k, "must be positive about every axis");
            else if (least < SMALL_INERTIA)
                add(warnings, "body_inertia", k, "is very small");
        }
    }

    void look_at_lines() {
        auto not_positive = [](double value) { return !(value > 0); };
        for (const char *field : {"rest_length", "p.pulley_length", "p.winch_drum_radius",
                                  "p.winch_gear_ratio", "p.winch_inertia"})
            find(errors, field, "must be positive", not_positive);
        warn("p.winch_inertia", "is very small",
             [](double value) { return value > 0 && value < SMALL_INERTIA; });
        for (const char *field : {"p.unit_damping", "p.pulley_damping", "p.tube_damping",
                                  "p.face_damping"})
            warn(field, "is negative", [](double value) { return value < 0; });
        if (system.segments.empty()) return;
        MatrixXd diameter = model.read("p.diameter"), stiffness = model.read("p.unit_stiffness");
        for (size_t k = 0; k < system.segments.size(); k++) {
            const Segment &segment = system.segments[k];
            if (segment.has_drag && !(diameter(0, k) > 0 && diameter(0, k) < 1))
                add(warnings, "p.diameter", k, "is not between 0 and 1 m");
            if (segment.law.name.empty() && !(stiffness(0, k) > 0))
                add(warnings, "p.unit_stiffness", k, "is not positive");
        }
    }

    void look_at_fabric() {
        if (system.faces.empty()) return;
        MatrixXd rest_lengths = model.read("p.face_rest_lengths");
        for (int k = 0; k < rest_lengths.cols(); k++)
            if (!closes_triangle(rest_lengths.col(k)))
                add(errors, "p.face_rest_lengths", k, "must be the sides of a triangle");
    }

    void look_at_wing() {
        for (size_t k = 0; k < system.wings.size(); k++) {
            const Wing &wing = system.wings[k];
            auto of_it = [&](const Station &station) { return station.wing == int(k); };
            if (wing.body >= 0 && wing.panels() && std::ranges::none_of(system.stations, of_it))
                warnings += (warnings.empty() ? "" : "\n") + std::string("the wing ") + wing.name
                            + " is a rigid body without stations";
            if (wing.mesh && !wing.mesh->leadingfoil_knows)
                warnings += (warnings.empty() ? "" : "\n") + std::string("the wing ") + wing.name
                            + " has an airfoil unlike those LeadingFoil was trained on";
        }
    }

private:
    bool has(const std::string &field) const {
        return std::ranges::count(model.network().names_of(field), field) > 0;
    }
    void add(std::string &list, const std::string &field, int k, const char *problem) {
        std::vector<std::string> names = names_in(model, field);
        std::string whose = names.empty() ? "column " + std::to_string(k + 1) : names[k];
        list += (list.empty() ? "" : "\n") + field + " of " + whose + " " + problem;
    }
    void find(std::string &list, const char *field, const char *problem,
              const std::function<bool(double)> &is_one) {
        if (!has(field)) return;
        MatrixXd values = model.read(field);
        for (int k = 0; k < values.cols(); k++)
            if (is_one(values(0, k))) add(list, field, k, problem);
    }
    void warn(const char *field, const char *problem, const std::function<bool(double)> &is_one) {
        find(warnings, field, problem, is_one);
    }

    Model &model;
    const KiteSystem &system;
};

/// A number that reads back as it is.
std::string text_of(double number) {
    char buffer[32];
    return {buffer, std::to_chars(buffer, buffer + sizeof buffer, number).ptr};
}

} // namespace

std::string check_run(Model &model, const VectorXd &x, const VectorXd &p) {
    model.check(x, p);
    Inspection inspection(model);
    inspection.look_for_nan(x, "x.", 0);
    inspection.look_for_nan(p, "p.", model.n_states());
    if (inspection.errors.empty()) {
        std::vector<std::string> fields = {"mass"};
        if (!model.system().segments.empty()) fields.push_back("rest_length");
        if (!model.system().bodies.empty())
            fields.insert(fields.end(), {"body_mass", "body_inertia"});
        model.evaluate_only(fields, x, p);
        inspection.look_at_masses();
        inspection.look_at_lines();
        inspection.look_at_fabric();
        inspection.look_at_wing();
    }
    if (!inspection.errors.empty())
        throw std::invalid_argument("the model cannot run:\n" + inspection.errors);
    return inspection.warnings;
}

void simulate(Model &model, const VectorXd &x_start, VectorXd p, const Simulation &simulation,
              const std::function<void(const VectorXd &)> &keep) {
    const Field &torque = model.network().field("p.torque");
    if (simulation.torque.rows() != torque.count)
        throw std::invalid_argument("a simulation needs a torque for every winch");
    if (!(simulation.dt > 0)) throw std::invalid_argument("a simulation needs a positive step");
    VectorXd x = simulation.goes_on ? model.present_state() : x_start;
    auto holding = [&]() -> VectorXd {
        model.evaluate(x, p);
        return model.read("holding_torque").row(0).transpose();
    };
    if (simulation.goes_on && !model.holding())
        throw std::invalid_argument("the flight of the model is not that of a simulation");
    if (!simulation.goes_on) {
        std::string suspicious = check_run(model, x, p);
        model.start(x);
        for (size_t line = 0, end; line < suspicious.size(); line = end + 1) {
            end = std::min(suspicious.find('\n', line), suspicious.size());
            model.warn_once(suspicious.substr(line, end - line),
                            suspicious.substr(line, end - line));
        }
        model.keep_holding(holding());
    }
    VectorXd held = *model.holding();
    for (int step = 0; step < simulation.torque.cols(); step++) {
        long flown = model.steps_flown();
        if (simulation.reposition_every && flown && flown % simulation.reposition_every == 0) {
            x = model.reposition(x, simulation.transforms, false);
            model.go_on_from(x);
        }
        held = simulation.torque_damp * held + (1 - simulation.torque_damp) * holding();
        for (int k = 0; k < torque.count; k++)
            p[torque.at(0, k) - model.n_states()] = held[k] + simulation.torque(k, step);
        x = model.step(p, simulation.dt);
        model.keep_holding(held);
        keep(x);
    }
}

namespace {

std::string list_of(const double *numbers, long count) {
    std::string list = "[";
    for (long k = 0; k < count; k++) list += (k ? ", " : "") + text_of(numbers[k]);
    return list + "]";
}
std::string list_of(const VectorXd &numbers) { return list_of(numbers.data(), numbers.size()); }

std::string list_of(const std::vector<std::string> &names) {
    std::string list = "[";
    for (const std::string &name : names) list += (list.size() > 1 ? ", " : "") + quoted(name);
    return list + "]";
}

/// The fields `prefix`* of a model as entries of a JSON map, their numbers from `first` of the
/// network's on in `vector`.
std::string fields_text(const Model &model, const char *prefix, const VectorXd &vector,
                        int first) {
    std::string text;
    for (const Field *field : model.network().fields_of(prefix)) {
        std::string columns;
        for (int k = 0; k < field->count; k++) {
            columns += k ? ", [" : "[";
            for (int row = 0; row < field->size; row++)
                columns += (row ? ", " : "") + text_of(vector[field->at(row, k) - first]);
            columns += "]";
        }
        text += (text.empty() ? "" : ",\n ") + quoted(field->name) + ": {\"names\": "
                + list_of(names_in(model, field->name)) + ", \"numbers\": [" + columns + "]}";
    }
    return text;
}

/// Those fields read back from a `document` into `vector`, refused unless they are of the same
/// components.
void read_fields(const Model &model, const Document &document, const char *prefix,
                 VectorXd &vector, int first) {
    for (const Field *field : model.network().fields_of(prefix)) {
        Value given = document[field->name];
        if (given["names"].texts() != names_in(model, field->name))
            given.refuse("is of other components than the model's");
        std::vector<Value> columns = given["numbers"].items();
        if (int(columns.size()) != field->count) given.refuse("has another number of columns");
        for (int k = 0; k < field->count; k++) {
            std::vector<double> numbers = columns[k].numbers();
            if (int(numbers.size()) != field->size) columns[k].refuse("has another length");
            for (int row = 0; row < field->size; row++)
                vector[field->at(row, k) - first] = numbers[row];
        }
    }
}

VectorXd vector_of(const Value &list) {
    std::vector<double> numbers = list.numbers();
    return Eigen::Map<const VectorXd>(numbers.data(), numbers.size());
}

History::Place history_of(const Value &given) {
    History::Place place{.order = given["order"].integer(), .wait = given["wait"].integer(),
                         .step = given["step"].number(),
                         .kept_raise = given["kept_raise"].number()};
    std::vector<double> past = given["past_steps"].numbers(), array = given["array"].numbers();
    if (past.size() != place.past_steps.size())
        given["past_steps"].refuse("is not of as many steps as a history has");
    std::ranges::copy(past, place.past_steps.begin());
    place.array.assign(array.begin(), array.end());
    return place;
}

const char *const AERO_SOLVES[] = {"now", "lagged", "threaded"};

} // namespace

std::string write_state(const Model &model, const VectorXd &x, const VectorXd &p) {
    model.check(x, p);
    return "{" + fields_text(model, "x.", x, 0) + ",\n "
           + fields_text(model, "p.", p, model.n_states()) + "}\n";
}

std::pair<VectorXd, VectorXd> read_state(const Model &model, std::string_view text) {
    Document document(text, "the state");
    VectorXd x(model.n_states()), p(model.n_parameters());
    read_fields(model, document, "x.", x, 0);
    read_fields(model, document, "p.", p, model.n_states());
    return {x, p};
}

std::string write_flight(const Model &model) {
    FlightState at = model.flight_state();
    int n_states = model.n_states();
    std::string text = "{" + fields_text(model, "x.", at.state, 0);
    for (const char *prefix : {"p.", "c."})
        if (std::string fields = fields_text(model, prefix, at.numbers, n_states); !fields.empty())
            text += ",\n " + fields;
    text += ",\n \"flight\": {\"time\": " + text_of(at.time) + ", \"steps\": "
            + std::to_string(at.steps) + ", \"abs_tol\": " + text_of(at.tolerances.absolute)
            + ", \"rel_tol\": " + text_of(at.tolerances.relative) + ", \"step_size\": "
            + text_of(at.step_size) + ", \"solver\": "
            + quoted(METHOD_NAMES[int(at.solver)]) + ", \"fixed_step\": "
            + text_of(at.fixed_step) + ",\n  \"history\": {\"order\": "
            + std::to_string(at.history.order) + ", \"wait\": " + std::to_string(at.history.wait)
            + ", \"step\": " + text_of(at.history.step) + ", \"kept_raise\": "
            + text_of(at.history.kept_raise) + ", \"past_steps\": "
            + list_of(at.history.past_steps.data(), at.history.past_steps.size())
            + ",\n   \"array\": " + list_of(at.history.array.data(), at.history.array.size())
            + "},\n  \"aero_solve\": "
            + quoted(AERO_SOLVES[int(at.aero_solve)]) + ",\n  \"circulation\": "
            + list_of(at.circulation) + ",\n  \"branch\": " + list_of(at.branch);
    text += ",\n  \"steps_since_solve\": " + std::to_string(at.steps_since_solve);
    if (at.given_aero) text += ",\n  \"given_aero\": " + list_of(*at.given_aero);
    if (at.last_solved) text += ",\n  \"last_solved\": " + list_of(*at.last_solved);
    if (at.holding) text += ",\n  \"holding\": " + list_of(*at.holding);
    if (at.awaited)
        text += ",\n  \"awaited\": {\"state\": " + list_of(at.awaited->state) + ", \"numbers\": "
                + list_of(at.awaited->numbers) + ", \"circulation\": "
                + list_of(at.awaited->circulation) + ", \"branch\": "
                + list_of(at.awaited->branch) + ", \"min_wind\": "
                + text_of(at.awaited->min_wind) + "}";
    return text + "}}\n";
}

void read_flight(Model &model, std::string_view text) {
    Document document(text, "the flight");
    int n_states = model.n_states();
    FlightState at = model.flight_state();
    read_fields(model, document, "x.", at.state, 0);
    for (const char *prefix : {"p.", "c."})
        read_fields(model, document, prefix, at.numbers, n_states);
    Value flight = document["flight"];
    at.time = flight["time"].number();
    at.steps = flight["steps"].number();
    at.tolerances = {flight["abs_tol"].number(), flight["rel_tol"].number()};
    at.step_size = flight["step_size"].number();
    at.solver = method_named(flight["solver"]);
    if (Value step = flight["fixed_step"]; step.given()) at.fixed_step = step.number();
    at.history = history_of(flight["history"]);
    std::string when = flight["aero_solve"].text();
    auto solve = std::ranges::find(AERO_SOLVES, when);
    if (solve == std::end(AERO_SOLVES)) flight["aero_solve"].refuse("is no time of a solve");
    at.aero_solve = AeroSolve(solve - AERO_SOLVES);
    at.circulation = vector_of(flight["circulation"]);
    at.branch = vector_of(flight["branch"]);
    at.steps_since_solve = flight["steps_since_solve"].number();
    at.given_aero.reset();
    at.last_solved.reset();
    at.awaited.reset();
    at.holding.reset();
    if (Value held = flight["holding"]; held.given()) at.holding = vector_of(held);
    if (Value given = flight["given_aero"]; given.given()) at.given_aero = vector_of(given);
    if (Value last = flight["last_solved"]; last.given()) at.last_solved = vector_of(last);
    if (Value awaited = flight["awaited"]; awaited.given())
        at.awaited = {vector_of(awaited["state"]), vector_of(awaited["numbers"]),
                      vector_of(awaited["circulation"]), vector_of(awaited["branch"]),
                      awaited["min_wind"].number()};
    model.resume(at);
}

std::string write_log(const FlightLog &log) {
    std::string text = "{\"time\": " + list_of(log.time.data(), log.time.size())
                       + ",\n \"fields\": [";
    long width = log.n_steps() ? log.numbers.size() / log.n_steps() : 0;
    int first = 0;
    for (const FlightLog::Kept &field : log.fields) {
        int extent = field.size * field.count;
        text += (first ? ",\n  {" : "\n  {") + std::string("\"name\": ") + quoted(field.name)
                + ", \"size\": " + std::to_string(field.size) + ", \"count\": "
                + std::to_string(field.count) + ", \"names\": " + list_of(field.names)
                + ", \"numbers\": [";
        for (int step = 0; step < log.n_steps(); step++)
            text += (step ? ",\n   " : "\n   ")
                    + list_of(log.numbers.data() + step * width + first, extent);
        text += "]}";
        first += extent;
    }
    return text + "]}\n";
}

FlightLog read_log(std::string_view text) {
    Document document(text, "the log");
    FlightLog log;
    log.time = document["time"].numbers();
    std::vector<std::vector<Value>> steps;
    for (const Value &field : document["fields"].items()) {
        log.fields.push_back({field["name"].text(), field["size"].integer(),
                              field["count"].integer(), field["names"].texts()});
        steps.push_back(field["numbers"].items());
        if (steps.back().size() != log.time.size())
            field["numbers"].refuse("is not of as many steps as the time");
    }
    for (size_t step = 0; step < log.time.size(); step++)
        for (size_t k = 0; k < log.fields.size(); k++) {
            std::vector<double> numbers = steps[k][step].numbers();
            if (int(numbers.size()) != log.fields[k].size * log.fields[k].count)
                steps[k][step].refuse("is not of the field's size");
            log.numbers.insert(log.numbers.end(), numbers.begin(), numbers.end());
        }
    return log;
}

StretchStats segment_stretch_stats(Model &model, const VectorXd &x, const VectorXd &p) {
    model.evaluate(x, p);
    Eigen::RowVectorXd length = model.read("length"), rest = model.read("rest_length");
    std::vector<char> counted(length.size(), 1);
    for (const Pulley &pulley : model.system().pulleys) {
        int line = pulley.first.front();
        for (const std::vector<int> *side : {&pulley.first, &pulley.second})
            for (int k : *side) {
                if (k == line) continue;
                length[line] += length[k];
                rest[line] += rest[k];
                counted[k] = 0;
            }
    }
    StretchStats stats;
    int n_stretched = 0;
    for (int k = 0; k < length.size(); k++) {
        double stretch = length[k] / rest[k] - 1;
        if (!counted[k] || stretch <= 0) continue;
        stats.mean += stretch, n_stretched++;
        if (stretch > stats.largest) stats.largest = stretch, stats.segment = k;
    }
    if (n_stretched) stats.mean /= n_stretched;
    return stats;
}

std::string project_file(std::string_view text, const std::string &entry) {
    return Document(text, "the project")["system"][entry].text();
}

} // namespace symawe
