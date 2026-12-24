#include "run.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <functional>
#include <stdexcept>

#include "document.hpp"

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
        for (const char *field : {"p.unit_damping", "p.pulley_damping", "p.tube_damping"})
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
    }
    if (!inspection.errors.empty())
        throw std::invalid_argument("the model cannot run:\n" + inspection.errors);
    return inspection.warnings;
}

MatrixXd simulate(Model &model, const VectorXd &x_start, VectorXd p, const Simulation &simulation) {
    const Field &torque = model.network().field("p.torque");
    if (simulation.torque.rows() != torque.count)
        throw std::invalid_argument("a simulation needs a torque for every winch");
    if (!(simulation.dt > 0)) throw std::invalid_argument("a simulation needs a positive step");
    int n_steps = simulation.torque.cols();
    MatrixXd states(model.n_states(), n_steps);
    VectorXd x = x_start;
    auto holding = [&]() -> VectorXd {
        model.evaluate(x, p);
        return model.read("holding_torque").row(0).transpose();
    };
    model.start(x);
    VectorXd held = holding();
    for (int step = 0; step < n_steps; step++) {
        if (simulation.reposition_every && step && step % simulation.reposition_every == 0) {
            x = model.reposition(x, simulation.transforms, false);
            model.start(x);
        }
        held = simulation.torque_damp * held + (1 - simulation.torque_damp) * holding();
        for (int k = 0; k < torque.count; k++)
            p[torque.at(0, k) - model.n_states()] = held[k] + simulation.torque(k, step);
        x = model.step(p, simulation.dt);
        states.col(step) = x;
    }
    return states;
}

std::string write_state(const Model &model, const VectorXd &x, const VectorXd &p) {
    model.check(x, p);
    std::string text;
    for (const char *prefix : {"x.", "p."})
        for (const Field *field : model.network().fields_of(prefix)) {
            bool of_state = prefix[0] == 'x';
            const VectorXd &vector = of_state ? x : p;
            int first = of_state ? 0 : model.n_states();
            std::string names, columns;
            for (const std::string &name : names_in(model, field->name))
                names += (names.empty() ? "" : ", ") + quoted(name);
            for (int k = 0; k < field->count; k++) {
                columns += k ? ", [" : "[";
                for (int row = 0; row < field->size; row++)
                    columns += (row ? ", " : "") + text_of(vector[field->at(row, k) - first]);
                columns += "]";
            }
            text += (text.empty() ? "{" : ",\n ") + quoted(field->name) + ": {\"names\": ["
                    + names + "], \"numbers\": [" + columns + "]}";
        }
    return text + "}\n";
}

std::pair<VectorXd, VectorXd> read_state(const Model &model, std::string_view text) {
    Document document(text, "the state");
    VectorXd x(model.n_states()), p(model.n_parameters());
    for (const char *prefix : {"x.", "p."})
        for (const Field *field : model.network().fields_of(prefix)) {
            bool of_state = prefix[0] == 'x';
            VectorXd &vector = of_state ? x : p;
            int first = of_state ? 0 : model.n_states();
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
    return {x, p};
}

StretchStats segment_stretch_stats(Model &model, const VectorXd &x, const VectorXd &p) {
    model.evaluate(x, p);
    Eigen::RowVectorXd length = model.read("length"), rest = model.read("rest_length");
    std::vector<char> counted(length.size(), 1);
    for (const Pulley &pulley : model.system().pulleys) {
        length[pulley.first] += length[pulley.second];
        rest[pulley.first] += rest[pulley.second];
        counted[pulley.second] = 0;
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
