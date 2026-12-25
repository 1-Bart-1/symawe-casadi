#include "laws.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>

#include "bodies.h"
#include "held.hpp"
#include "lines.h"

namespace symawe {
namespace {

/// What the components of a kind and the environment hold, by the names kernels read it by.
template <typename Component>
std::vector<std::string> held_names() {
    std::vector<std::string> names;
    for (const auto *list : {&Parameters<Environment>::LIST, &Parameters<Environment>::CONSTANTS})
        for (const Held<Environment> &held : *list) names.push_back(held.name);
    for (const auto *list : {&Parameters<Component>::LIST, &Parameters<Component>::CONSTANTS})
        for (const Held<Component> &held : *list) names.push_back(held.name);
    return names;
}

const std::vector<LawKind> KINDS = {
    {"winch",
     {{"pull", 3}, {"force", 1}, {"reel_vel", 1}, {"length", 1}, {"torque", 1},
      {"set_length", 1}, {"friction", 1}, {"holding_torque", 1}},
     {},
     {{"acc", 1}},
     held_names<Winch>()},
    {"line",
     {{"strain", 1}, {"rest_length", 1}, {"force_line", 2}},
     {},
     {{"force", 1}},
     held_names<Segment>()},
    {"tube",
     {{"pos_a", 3}, {"vel_a", 3}, {"quat_a", 4}, {"omega_b_a", 3}, {"pos_b", 3}, {"vel_b", 3},
      {"quat_b", 4}, {"omega_b_b", 3}},
     {{"rest_length", 1}, {"axes", 9}, {"rest_rot_a", 9}, {"rest_rot_b", 9},
      {"rest_rotation", 9}, {"rest_origin_offset", 3}, {"torsion_law", 5}, {"bending_law", 5}},
     {{"force_a", 3}, {"moment_a", 3}, {"force_b", 3}, {"moment_b", 3}},
     held_names<Tube>()},
    {"aero",
     {{"inflow_b", 3}, {"rho", 1}, {"omega_b", 3}, {"axes", 9}, {"alpha", 1}, {"beta", 1}},
     {},
     {{"force_b", 3}, {"moment_b", 3}},
     held_names<Wing>()},
    {"panel",
     {{"le_1", 3}, {"te_1", 3}, {"le_2", 3}, {"te_2", 3}, {"chord_weight", 1}, {"inflow", 3},
      {"induced_vel", 3}, {"induced_gap", 3}, {"rho", 1}, {"polar_lines", 6}, {"alpha", 1},
      {"deficiency", 1}, {"inflow_gap", 3}},
     {{"force_scale", 1}},
     {{"force_le", 3}, {"force_te", 3}},
     held_names<Wing>()}};

struct Law {
    std::string kind, name;
    const compiled_kernel *kernel;
};

const kernel_quantity *find(const kernel_quantity *quantities, int n, const std::string &name) {
    const kernel_quantity *found =
        std::find_if(quantities, quantities + n,
                     [&](const kernel_quantity &one) { return name == one.name; });
    return found == quantities + n ? nullptr : found;
}

/// What is a law's own: an input of its kernel, a constant or a state.
struct Own {
    std::string name;
    int size;
    enum { INPUT, CONSTANT, STATE } role;
    bool operator==(const Own &) const = default;
};

std::vector<Own> own_of(const LawKind &kind, const compiled_kernel &kernel) {
    std::vector<Own> own;
    for (bool constant : {false, true})
        for (const kernel_quantity &one : own_numbers(kind, kernel, constant))
            own.push_back({one.name, one.size, constant ? Own::CONSTANT : Own::INPUT});
    for (const kernel_quantity &one : own_states(kind, kernel))
        own.push_back({one.name, one.size, Own::STATE});
    return own;
}

/// The inputs of a `kernel` that its kind neither gives nor holds, or its constants where
/// `constant`: those whose rate the kernel gives where `state`, else the others.
std::vector<kernel_quantity> own_where(const LawKind &kind, const compiled_kernel &kernel,
                                       bool constant, bool state) {
    const std::vector<kernel_quantity> &given = constant ? kind.constants : kind.inputs;
    const kernel_quantity *quantities = constant ? kernel.constants : kernel.inputs;
    std::vector<kernel_quantity> own;
    for (int k = 0; k < (constant ? kernel.n_constants : kernel.n_inputs); k++) {
        std::string name = quantities[k].name;
        bool has_rate = !constant && find(kernel.outputs, kernel.n_outputs, rate_of(name));
        if (!find(given.data(), given.size(), name)
            && std::ranges::find(kind.held, name) == kind.held.end() && has_rate == state)
            own.push_back(quantities[k]);
    }
    return own;
}

/// Refuse a `kernel` that is not a law `name` of a `kind` beside the `others`.
void require_law(const LawKind &kind, const std::string &name, const compiled_kernel &kernel,
                 const std::vector<Law> &others) {
    auto refuse = [&](const std::string &problem) {
        throw std::invalid_argument("the kernel " + std::string(kernel.name) + " cannot be the "
                                    + kind.name + " law " + name + ": " + problem);
    };
    auto sized = [](const kernel_quantity &one) {
        return std::string(one.name) + " of " + std::to_string(one.size);
    };
    if (name.empty()) refuse("a law needs a name");
    if (!kernel.jacobian) refuse("it is compiled without its derivatives");
    for (const kernel_quantity &taken : kind.outputs) {
        const kernel_quantity *output = find(kernel.outputs, kernel.n_outputs, taken.name);
        if (!output || output->size != taken.size) refuse("it has no output " + sized(taken));
    }
    for (auto [given, quantities, n] : {std::tuple(&kind.inputs, kernel.inputs, kernel.n_inputs),
                                         std::tuple(&kind.constants, kernel.constants,
                                                    kernel.n_constants)})
        for (const kernel_quantity &one : *given)
            if (const kernel_quantity *read = find(quantities, n, one.name);
                read && read->size != one.size)
                refuse("it reads " + sized(*read) + ", which is " + sized(one));
    auto of_wings = [](const std::string &name) { return name == "aero" || name == "panel"; };
    for (const Law &other : others) {
        // their numbers lie in the same fields
        if (other.kind != kind.name && !(of_wings(other.kind) && of_wings(kind.name))) continue;
        for (const Own &theirs : own_of(law_kind(other.kind), *other.kernel))
            for (const Own &own : own_of(kind, kernel))
                if (own.name == theirs.name && own != theirs)
                    refuse("its " + own.name + " is another number of the law " + other.name);
    }
    if (kind.name == "panel" && !own_states(kind, kernel).empty())
        refuse("a panel has no state: a wing holds the numbers of its panels' law");
    for (const kernel_quantity &state : own_states(kind, kernel))
        if (find(kernel.outputs, kernel.n_outputs, rate_of(state.name))->size != state.size)
            refuse("the rate of its state " + sized(state) + " is of another size");
}

struct Registry {
    std::mutex guard;
    std::vector<Law> laws;

    Registry() {
        for (const Law &own : std::initializer_list<Law>{
                 {"winch", "TorqueWinch", &kernel_torque_winch},
                 {"winch", "CascadedLengthWinch", &kernel_cascaded_length_winch},
                 {"line", "force_over_strain", &kernel_line_of_table},
                 {"tube", "timoshenko", &kernel_soft_tube},
                 {"tube", "timoshenko_energy", &kernel_energy_tube},
                 {"tube", "elastic", &kernel_soft_elastic_tube},
                 {"tube", "elastic_energy", &kernel_soft_elastic_energy_tube}})
            add(own);
    }

    void add(const Law &law) {
        std::lock_guard lock(guard);
        const Law *same = find(law.kind, law.name);
        if (same && same->kernel == law.kernel) return;
        if (same)
            throw std::invalid_argument("there is a " + law.kind + " law " + law.name
                                        + " already, of the kernel " + same->kernel->name);
        require_law(law_kind(law.kind), law.name, *law.kernel, laws);
        laws.push_back(law);
    }

    const Law *find(const std::string &kind, const std::string &name) const {
        auto found = std::ranges::find_if(
            laws, [&](const Law &one) { return one.kind == kind && one.name == name; });
        return found == laws.end() ? nullptr : &*found;
    }
};

Registry &registry() {
    static Registry all;
    return all;
}

} // namespace

const LawKind &law_kind(const std::string &name) {
    auto found = std::ranges::find(KINDS, name, &LawKind::name);
    if (found != KINDS.end()) return *found;
    std::string known;
    for (const LawKind &kind : KINDS) known += (known.empty() ? "" : ", ") + kind.name;
    throw std::invalid_argument("there are no laws of a " + name + ", only of a " + known);
}

void add_law(const std::string &kind, const std::string &name, const compiled_kernel &kernel) {
    registry().add({kind, name, &kernel});
}

std::vector<std::string> law_names(const std::string &kind) {
    Registry &all = registry();
    std::lock_guard lock(all.guard);
    std::vector<std::string> names;
    for (const Law &one : all.laws)
        if (one.kind == kind) names.push_back(one.name);
    return names;
}

const compiled_kernel &law(const std::string &kind, const std::string &name) {
    Registry &all = registry();
    {
        std::lock_guard lock(all.guard);
        if (const Law *found = all.find(kind, name)) return *found->kernel;
    }
    std::string known;
    for (const std::string &one : law_names(kind)) known += (known.empty() ? "" : ", ") + one;
    throw std::invalid_argument(name + ", none of the " + law_kind(kind).name + " laws " + known
                                + ": the library that has it is not loaded");
}

std::vector<kernel_quantity> own_numbers(const LawKind &kind, const compiled_kernel &kernel,
                                         bool constant) {
    return own_where(kind, kernel, constant, false);
}

std::vector<kernel_quantity> own_states(const LawKind &kind, const compiled_kernel &kernel) {
    return own_where(kind, kernel, false, true);
}

std::vector<std::string> own_names(const std::string &kind) {
    Registry &all = registry();
    std::lock_guard lock(all.guard);
    std::vector<std::string> names;
    for (const Law &one : all.laws) {
        if (one.kind != kind) continue;
        for (const Own &own : own_of(law_kind(kind), *one.kernel))
            if (std::ranges::find(names, own.name) == names.end()) names.push_back(own.name);
    }
    return names;
}

} // namespace symawe
