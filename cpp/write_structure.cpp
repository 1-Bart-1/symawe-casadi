#include <algorithm>
#include <functional>
#include <set>
#include <stdexcept>

#include "schema.hpp"
#include "structure.hpp"
#include "transforms.hpp"

namespace symawe {
namespace {

using symawe::yaml;
std::string yaml(bool truth) { return truth ? "true" : "false"; }
std::string yaml(const std::string &text) { return quoted(text); }

std::string list(const std::vector<std::string> &items) {
    std::string text = "[";
    for (const std::string &item : items) text += (text.size() > 1 ? ", " : "") + item;
    return text + "]";
}

template <typename Derived>
std::string yaml(const Eigen::MatrixBase<Derived> &vector) {
    std::vector<std::string> numbers;
    for (double number : vector) numbers.push_back(yaml(number));
    return list(numbers);
}

/// A law as a document names it, under `key` and followed by the numbers and states of its
/// own, as the entries of a map.
std::string entries(const LawChoice &law, const std::string &key) {
    std::string text = key + ": " + yaml(law.name);
    for (const auto *given : law.all())
        for (const auto &[name, numbers] : *given) {
            std::vector<std::string> each;
            for (double number : numbers) each.push_back(yaml(number));
            text += ", " + name + ": " + (each.size() == 1 ? each[0] : list(each));
        }
    return text;
}

const char *const UNSET = "null";

/// The cells of a row by their headers, and the row of the document that has its others.
struct Row {
    int origin = -1;
    std::vector<std::pair<std::string, std::string>> cells;
};
using Rows = std::vector<Row>;

/// A turn and a shift of the world.
struct Motion {
    Quaternion turn;
    Vector3d shift;
    Vector3d operator()(const Vector3d &pos) const { return turn * pos + shift; }
};

/// Writes the document a system was read from as the system is now.
class Writer {
public:
    explicit Writer(const KiteSystem &system) : system(system), source(*system.document) {}

    std::string write(const std::string &name) {
        std::map<std::string, Rows> blocks = {
            {"materials", as_read("materials")}, {"points", points()},
            {"segments", segments()},            {"pulleys", pulleys()},
            {"tethers", tethers()},              {"winches", winches()},
            {"bodies", bodies()},                {"tubes", tubes()}};
        if (!system.wings.empty()) {
            blocks["wings"] = wings();
            blocks["spanwise_stations"] = as_read("spanwise_stations");
            blocks["canopy_faces"] = faces();
        }
        for (const Block &block : structure_blocks()) {
            Table table(source, block.name);
            std::set<std::string> &of_block = names[block.name];
            for (const Row &row : blocks[block.name])
                of_block.insert(cell(block, table, row, "name"));
        }
        std::string text;
        for (const Block &block : structure_blocks())
            if (const Rows &rows = blocks[block.name]; block.required || !rows.empty())
                text += table_of(block, rows);
        for (Node other : source.root().raw().children())
            if (key_of(other) != "metadata" && !blocks.contains(key_of(other))
                && !is_block(key_of(other)))
                text += quoted(key_of(other)) + ": " + flow_text(other) + "\n";
        Value metadata = source["metadata"];
        std::string sha = connectivity_sha(Document(text, "the structure"));
        return "metadata:\n  name: " + yaml(name) + "\n  description: "
               + yaml(metadata["description"].text()) + "\n  note: "
               + yaml(metadata["note"].text()) + "\n  awesIO_version: " + yaml(awesio_version())
               + "\n  schema: \"structure_schema.yml\"\n  n_points: "
               + std::to_string(system.points.size()) + "\n  connectivity_sha: " + yaml(sha) + "\n"
               + text;
    }

private:
    static bool is_block(const std::string &name) {
        for (const Block &block : structure_blocks())
            if (block.name == name) return true;
        return false;
    }

    Rows as_read(const char *block) const {
        Rows rows(Table(source, block).size());
        for (size_t k = 0; k < rows.size(); k++) rows[k].origin = k;
        return rows;
    }

    /// A row per component of `components`, continuing the row of the document that `origin`
    /// finds for it, with the cells that `cells_of` gives it.
    template <typename Component, typename Cells>
    Rows rows_of(const char *block, const std::vector<Component> &components, Cells cells_of) {
        std::map<std::string, int> index = Table(source, block).index();
        Rows rows;
        for (const Component &one : components) {
            const std::string &name = [&]() -> const std::string & {
                if constexpr (requires { one.part_of; })
                    if (!one.part_of.empty()) return one.part_of;
                return one.name;
            }();
            auto found = index.find(name);
            Row row{found == index.end() ? -1 : found->second, cells_of(one)};
            row.cells.insert(row.cells.begin(), {"name", yaml(one.name)});
            rows.push_back(std::move(row));
        }
        return rows;
    }

    using Cells = std::vector<std::pair<std::string, std::string>>;

    Rows points() {
        return rows_of("points", system.points, [&](const Point &point) {
            Cells cells = {{"fixed", yaml(point.fixed)}, {"pos_ENU", yaml(point.pos)}};
            if (point.body >= 0) cells.emplace_back("body", yaml(system.bodies[point.body].name));
            if (point.tube >= 0) cells.emplace_back("tube", yaml(system.tubes[point.tube].name));
            if (!point.damping_b.isZero(0))
                cells.emplace_back("body_frame_damping", yaml(point.damping_b));
            return cells;
        });
    }

    Rows segments() {
        return rows_of("segments", system.segments, [&](const Segment &segment) {
            Cells cells = {{"points", list({yaml(system.points[segment.src].name),
                                            yaml(system.points[segment.dst].name)})},
                           {"rest_length", yaml(segment.rest_length)}};
            if (segment.depower_lengths)
                cells.emplace_back("depower_lengths", yaml(*segment.depower_lengths));
            return cells;
        });
    }

    Rows pulleys() {
        auto names_of = [&](const std::vector<int> &side) {
            std::vector<std::string> segments;
            for (int k : side) segments.push_back(yaml(system.segments[k].name));
            return segments;
        };
        return rows_of("pulleys", system.pulleys, [&](const Pulley &pulley) {
            std::vector<std::string> first = names_of(pulley.first);
            std::vector<std::string> second = names_of(pulley.second);
            Cells cells = {{"segments", list({first.front(), second.front()})}};
            if (first.size() > 1 || second.size() > 1)
                cells.emplace_back("sides", list({list(first), list(second)}));
            return cells;
        });
    }

    /// The faces as read, those of fabric as they are cut.
    Rows faces() {
        Rows rows = as_read("canopy_faces");
        std::map<std::string, int> index = Table(source, "canopy_faces").index();
        for (const Face &face : system.faces)
            rows[index.at(face.name)].cells = {{"rest_lengths", yaml(face.rest_lengths)},
                                               {"poisson_ratio", yaml(face.poisson_ratio)},
                                               {"damping", yaml(face.damping)}};
        return rows;
    }

    /// Tethers where they are placed. The damping of their points stands with the points, and
    /// with a tether too where that damps no point that has none.
    Rows tethers() {
        return rows_of("tethers", system.tethers, [&](const Tether &tether) {
            std::vector<std::string> members;
            for (int k : tether.segments) members.push_back(yaml(system.segments[k].name));
            bool damped = std::ranges::none_of(inner_points(system, tether), [&](int k) {
                return system.points[k].damping_b.isZero(0);
            });
            return Cells{{"segments", list(members)},      {"init_stretched_length", UNSET},
                         {"init_tether_force", UNSET},     {"init_stretch_frac", UNSET},
                         {"body_frame_damping", damped ? yaml(tether.damping_b) : UNSET}};
        });
    }

    Rows winches() {
        return rows_of("winches", system.winches, [](const Winch &winch) {
            return Cells{{"init_vel", yaml(winch.initial_vel)}, {"brake", yaml(winch.brake)}};
        });
    }

    Rows tubes() {
        return rows_of("tubes", system.tubes, [&](const Tube &tube) {
            Cells cells{{"bodies", list({yaml(system.bodies[tube.body_a].name),
                                         yaml(system.bodies[tube.body_b].name)})},
                        {"damping", yaml(tube.damping)},
                        {"anchor_a", yaml(tube.anchor_a)},
                        {"anchor_b", yaml(tube.anchor_b)}};
            if (tube.is_of_springs())
                for (auto [header, stiffness] :
                     {std::pair("stiffness_axial", tube.axial_stiffness),
                      std::pair("stiffness_shear", tube.shear_stiffness),
                      std::pair("stiffness_torsion", tube.torsion_stiffness),
                      std::pair("stiffness_bending", tube.bending_stiffness_y)})
                    cells.emplace_back(header, yaml(stiffness));
            return cells;
        });
    }

    /// The bodies, and that which follows the points of the wing.
    Rows bodies() {
        Rows rows = rows_of("bodies", system.bodies, [&](const Body &body) {
            const Symmetric &inertia = body.inertia;
            return Cells{
                {"pos_ENU", yaml(body.pos + rotated(body.quat, body.com_offset))},
                {"Q_KA2ENU", yaml(body.quat)},
                {"extra_mass", yaml(body.mass)},
                {"extra_inertia_KA",
                 list({yaml(Vector3d(inertia[0], inertia[3], inertia[4])),
                       yaml(Vector3d(inertia[3], inertia[1], inertia[5])),
                       yaml(Vector3d(inertia[4], inertia[5], inertia[2]))})},
                {"angular_damping", yaml(body.angular_damping)}};
        });
        Table table(source, "bodies");
        for (size_t wing = 0; wing < system.wings.size(); wing++) {
            Value follower = Table(source, "wings").at(wing, "body");
            if (system.wings[wing].body >= 0 || !follower.given()) continue;
            int row = find(table.index(), follower);
            rows.push_back({row, moved(table, row, wing)});
        }
        return rows;
    }

    Rows wings() {
        Table table(source, "wings");
        static const std::map<AeroMode, std::string> MODES = {
            {AeroMode::NONE, "none"},         {AeroMode::CONTINUOUS, "continuous"},
            {AeroMode::DIRECT, "direct"},     {AeroMode::PRESSURE, "pressure"},
            {AeroMode::LINEARIZED, "linearized"}, {AeroMode::PLATE, "plate"}};
        Rows rows;
        for (size_t k = 0; k < system.wings.size(); k++) {
            const Wing &wing = system.wings[k];
            Cells cells = moved(table, k, k);
            std::string mode = wing.aero_mode == AeroMode::LAW
                                   ? "{" + entries(wing.law, "mode") + "}"
                                   : yaml(MODES.at(wing.aero_mode));
            if (wing.aero_mode != AeroMode::LAW && !wing.law.name.empty())
                mode = "{mode: " + mode + ", " + entries(wing.law, "panel_law") + "}";
            cells.emplace_back("aero_mode", mode);
            cells.emplace_back("canopy_model", yaml(table.at(k, "canopy_model").text()));
            rows.push_back({int(k), cells});
        }
        return rows;
    }

    /// The pose of a `row` that moves with the wing `wing`.
    Cells moved(const Table &table, int row, int wing) const {
        std::vector<double> pos = table.at(row, "pos_ENU").numbers();
        std::vector<double> quat = table.at(row, "Q_KA2ENU").numbers();
        Motion motion = motion_of(system.wings[wing]);
        Quaternion turned =
            motion.turn * quaternion_of(Eigen::Map<const Vector4d>(quat.data()));
        return {{"pos_ENU", yaml(motion(Eigen::Map<const Vector3d>(pos.data())))},
                {"Q_KA2ENU", yaml(scalar_first(turned))}};
    }

    /// How a `wing` moved since the document.
    Motion motion_of(const Wing &wing) const {
        auto vector_at = [&](const char *block, const std::string &name, const char *header) {
            Table table(source, block);
            return table.at(table.index().at(name), header).numbers();
        };
        Quaternion before, now;
        Vector3d from, to;
        if (wing.body >= 0) {
            const Body &body = system.bodies[wing.body];
            before = quaternion_of(
                Eigen::Map<const Vector4d>(vector_at("bodies", body.name, "Q_KA2ENU").data()));
            now = quaternion_of(body.quat);
            from = Eigen::Map<const Vector3d>(vector_at("bodies", body.name, "pos_ENU").data());
            to = body.pos + now * body.com_offset;
        } else {
            std::vector<Vector3d> places = column(system.points, &Point::pos);
            auto origin = [&] {
                Vector3d mean = Vector3d::Zero();
                for (auto [point, weight] : wing.origin) mean += weight * places[point];
                return mean;
            };
            now = Quaternion(fitted_axes(wing, places)), to = origin();
            Table table(source, "points");
            for (int row = 0; row < table.size(); row++) // which stand first in the system too
                places[row] =
                    Eigen::Map<const Vector3d>(table.at(row, "pos_ENU").numbers().data());
            before = Quaternion(fitted_axes(wing, places)), from = origin();
        }
        Quaternion turn = (now * before.conjugate()).normalized();
        return {turn, to - turn * from};
    }

    /// What stands in a `row` under a `header`; a name of a row that is no longer there is unset.
    std::string cell(const Block &block, const Table &table, const Row &row,
                     const std::string &header) const {
        for (const auto &[one, text] : row.cells)
            if (one == header) return text;
        size_t column = std::ranges::find(table.headers, header) - table.headers.begin();
        if (row.origin < 0 || column == table.headers.size()) return UNSET;
        Node kept = table.cell(row.origin, column).raw();
        auto defined = block.columns.find(header);
        if (defined != block.columns.end() && !defined->second.reference.empty()
            && !all_there(kept, names.at(defined->second.reference)))
            return UNSET;
        return flow_text(kept);
    }

    static bool all_there(Node node, const std::set<std::string> &names) {
        if (kind_of(node) == Kind::STRING) return names.contains(flow_text(node));
        if (kind_of(node) == Kind::LIST)
            for (Node child : node.children())
                if (!all_there(child, names)) return false;
        return true;
    }

    /// The columns of a block that have a value in some row, those it must have first. A cell
    /// without one has the column's default, since awesIO's validator refuses an empty one.
    std::string table_of(const Block &block, const Rows &rows) const {
        Table table(source, block.name);
        std::vector<std::string> headers = block.leading, units, shown;
        auto add = [&](const std::string &header) {
            if (std::ranges::find(headers, header) == headers.end()
                && std::ranges::any_of(rows, [&](const Row &row) {
                       return cell(block, table, row, header) != UNSET;
                   }))
                headers.push_back(header);
        };
        for (const std::string &header : table.headers) add(header);
        for (const Row &row : rows)
            for (const auto &[header, text] : row.cells) add(header);
        for (const std::string &header : headers) {
            auto defined = block.columns.find(header);
            size_t column = std::ranges::find(table.headers, header) - table.headers.begin();
            shown.push_back(yaml(header));
            units.push_back(yaml(defined != block.columns.end() ? defined->second.unit
                                                                : table.units[column]));
        }
        std::string text = block.name + ":\n  headers: " + list(shown) + "\n  units: "
                           + list(units) + (rows.empty() ? "\n  data: []\n" : "\n  data:\n");
        for (const Row &row : rows) {
            std::vector<std::string> cells;
            for (const std::string &header : headers) {
                std::string text_of_cell = cell(block, table, row, header);
                auto defined = block.columns.find(header);
                if (text_of_cell == UNSET && defined != block.columns.end())
                    text_of_cell = flow_text(Value({}, header, defined->second.rule).raw());
                cells.push_back(text_of_cell);
            }
            text += "    - " + list(cells) + "\n";
        }
        return text;
    }

    const KiteSystem &system;
    const Document &source;
    std::map<std::string, std::set<std::string>> names; ///< of the rows written, in quotes
};

} // namespace

std::string write_system(const KiteSystem &given, const std::string &name) {
    if (!given.document) throw std::invalid_argument("only a system that was read is written");
    KiteSystem system = given;
    settle_rest_lengths(system);
    return Writer(system).write(name);
}

} // namespace symawe
