/// The numbers of a kite system by component and name: read and changed where they are, in a
/// system or in the memory of the model that flies it.
#pragma once

#include "model.hpp"

namespace symawe {

/// What the numbers of a property stand for: themselves, yes or no, or one of some choices.
enum class PropertyKind { NUMBER, FLAG, CHOICE };

/// The numbers of a property, column by column: where a system or a model holds them, or
/// `worked_out`.
struct Property {
    int size, count;
    PropertyKind kind;
    double *numbers;
    std::vector<double> worked_out;
    std::string refusal; ///< why they cannot be changed, or empty
};

/// The names of the properties of a `kind` of component: "environment", "wing" or a list of a
/// system by its name. Throws where there is no such kind.
std::vector<std::string> property_names(const std::string &kind);

/// The names of the properties that component `index` of a `kind` in the `system` has besides
/// those of its kind: the numbers and states of the own of the law that it follows.
std::vector<std::string> own_property_names(const KiteSystem &system, const std::string &kind,
                                            int index);

/// The fields of a `network` that are properties a model works out.
std::vector<std::string> worked_out_fields(const KiteNetwork &network);

/// The property `name` of component `index` of a `kind` in the `system`, whose model reads its
/// numbers as `network` says. Throws where there is none, or where only a model works it out.
Property system_property(KiteSystem &system, const KiteNetwork &network, const std::string &kind,
                         int index, const std::string &name);

/// The same of a `model`: its own number, or one worked out where the kite now is.
Property model_property(Model &model, const std::string &kind, int index,
                        const std::string &name);

} // namespace symawe
