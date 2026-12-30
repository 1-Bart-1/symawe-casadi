#include "convert_settings.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>

#include "integrator.hpp"
#include "schema.hpp"

namespace symawe {
namespace {

using Names = std::set<std::string>;

std::string list(const std::vector<double> &numbers) {
    std::string text = "[";
    for (double number : numbers) text += (text.size() > 1 ? ", " : "") + yaml(number);
    return text + "]";
}

std::vector<Node> entries(const Value &map) {
    std::vector<Node> found;
    if (map.is_map())
        for (Node child : map.raw().children()) found.push_back(child);
    return found;
}

bool is_set(const Value &value) {
    if (!value.given()) return false;
    std::optional<double> number = number_in(value.raw());
    return !number || *number != 0;
}

/// A block of a structure document that takes values for the cells it leaves empty.
class Sheet {
public:
    Sheet(const Document &document, const std::string &block)
        : name(block), table(document, block), headers(table.headers) {}

    int size() const { return table.size(); }
    bool changed() const { return !filled.empty(); }

    /// What the document has in a `row` under a `header`.
    Value read(int row, const std::string &header) const {
        size_t column = std::ranges::find(table.headers, header) - table.headers.begin();
        if (column == table.headers.size()) return {{}, header};
        return table.cell(row, column);
    }

    bool has(int row, const std::string &header) const {
        return filled.contains({row, header}) || is_set(read(row, header));
    }

    void fill(int row, const std::string &header, const std::string &text) {
        if (std::ranges::find(headers, header) == headers.end()) headers.push_back(header);
        filled[{row, header}] = text;
    }

    /// Give `text` to the rows `among` those without a value under `header`; whether any took
    /// it.
    bool fill_empty(const std::string &header, const std::string &text,
                    const std::function<bool(int)> &among = [](int) { return true; }) {
        bool took = false;
        for (int row = 0; row < size(); row++)
            if (!read(row, header).given() && !filled.contains({row, header}) && among(row)) {
                fill(row, header, text);
                took = true;
            }
        return took;
    }

    /// The block as YAML, a row to a line.
    std::string text() const {
        const Block &block = structure_block(name);
        std::string shown, units, rows;
        for (size_t column = 0; column < headers.size(); column++) {
            auto defined = block.columns.find(headers[column]);
            std::string unit = column < table.units.size() ? table.units[column]
                               : defined != block.columns.end() ? defined->second.unit : "-";
            shown += (column ? ", " : "") + quoted(headers[column]);
            units += (column ? ", " : "") + quoted(unit);
        }
        for (int row = 0; row < size(); row++) {
            std::string cells;
            for (const std::string &header : headers) {
                auto taken = filled.find({row, header});
                cells += (cells.empty() ? "" : ", ")
                         + (taken != filled.end() ? taken->second
                                                  : flow_text(read(row, header).raw()));
            }
            rows += "    - [" + cells + "]\n";
        }
        return name + ":\n  headers: [" + shown + "]\n  units: [" + units + "]\n"
               + (rows.empty() ? "  data: []\n" : "  data:\n" + rows);
    }

private:
    std::string name;
    Table table;
    std::vector<std::string> headers;
    std::map<std::pair<int, std::string>, std::string> filled;
};

/// What became of the keys of the settings that the new ones do not have, in the order told.
class Told {
public:
    /// Tell of a key, unless it is told of already.
    void add(const std::string &section, const std::string &key, const std::string &what) {
        if (!has(section, key)) lines.emplace_back(section + " " + key, what);
    }
    bool has(const std::string &section, const std::string &key) const {
        return std::ranges::find(lines, section + " " + key,
                                 &std::pair<std::string, std::string>::first) != lines.end();
    }
    std::string text() const {
        std::string text;
        for (const auto &[key, what] : lines) text += key + ": " + what + "\n";
        return text;
    }

private:
    std::vector<std::pair<std::string, std::string>> lines;
};

/// Moves what settings of KiteUtils.jl say of a structure into it.
class Converter {
public:
    Converter(std::string_view settings, std::string_view structure)
        : old(settings, "the settings"), document(structure, "the structure") {
        for (const Block &block : structure_blocks())
            if (document[block.name].given())
                sheets.emplace(block.name, Sheet(document, block.name));
    }

    Converted convert(const std::optional<DepowerTape> &tape) {
        move();
        start(tape);
        std::string settings = new_settings();
        return {settings, new_structure(), told.text()};
    }

private:
    using Kept = std::vector<std::pair<std::string, std::string>>;

    Sheet *sheet(const std::string &block) {
        auto found = sheets.find(block);
        return found == sheets.end() ? nullptr : &found->second;
    }

    int rows(const std::string &block) { return sheet(block) ? sheet(block)->size() : 0; }

    /// The names in the cell of a `row` under a `header`: one, a list of them, or none.
    Names names(const std::string &block, int row, const std::string &header) {
        Value cell = sheet(block)->read(row, header);
        if (!cell.given()) return {};
        if (!cell.is_list()) return {cell.text()};
        std::vector<std::string> listed = cell.texts();
        return {listed.begin(), listed.end()};
    }

    std::string name(const std::string &block, int row, const std::string &header = "name") {
        Value cell = sheet(block)->read(row, header);
        return cell.given() ? cell.text() : "";
    }

    /// The row of a `block` that each of its names stands in.
    std::map<std::string, int> index(const std::string &block) {
        std::map<std::string, int> index;
        for (int row = 0; row < rows(block); row++) index.emplace(name(block, row), row);
        return index;
    }

    static int row_of(const std::map<std::string, int> &index, const std::string &name) {
        auto found = index.find(name);
        if (found == index.end()) throw std::invalid_argument("the structure has no " + name);
        return found->second;
    }

    /// The rows of the points of the frame of a `wing` that share the kite's mass, as
    /// KiteGeometry.jl's `wing_mass_shares` has it: all, or none where the wing has a mass of
    /// its own, which a wing of points has in the points of its stations and in the bodies
    /// that those ride or that tubes join to them, a rigid one in its body and the points of
    /// its frame.
    std::vector<int> sharing(int wing) {
        std::map<std::string, int> points = index("points"), bodies = index("bodies");
        std::vector<int> on_stations, frame, heavy_points;
        Names carried, of_wings;
        auto add = [&](std::vector<int> &to, int row) {
            if (std::ranges::find(to, row) == to.end()) to.push_back(row);
        };
        for (int row = 0; row < rows("spanwise_stations"); row++) {
            if (name("spanwise_stations", row, "wing") != name("wings", wing)) continue;
            for (const Value &point : sheet("spanwise_stations")->read(row, "points").items())
                add(on_stations, row_of(points, point.text()));
            carried.merge(names("spanwise_stations", row, "flap_bodies"));
        }
        frame = on_stations;
        std::string body = name("wings", wing, "body");
        for (int row = 0; row < rows("points"); row++)
            if (!body.empty() && name("points", row, "body") == body) add(frame, row);
        Names heavy_bodies;
        if (name("wings", wing, "dynamics_type") == "PARTICLE_DYNAMICS") {
            heavy_points = on_stations.empty() ? frame : on_stations;
            for (int row = 0; row < rows("wings"); row++)
                of_wings.insert(name("wings", row, "body"));
            of_wings.insert("");
            std::map<std::string, Names> tubes;
            for (int row = 0; row < rows("tubes"); row++)
                tubes[name("tubes", row)] = names("tubes", row, "bodies");
            for (int point : heavy_points) {
                carried.insert(name("points", point, "body"));
                if (auto ridden = tubes.find(name("points", point, "tube"));
                    ridden != tubes.end())
                    carried.insert(ridden->second.begin(), ridden->second.end());
            }
            std::erase_if(carried,
                          [&](const std::string &one) { return of_wings.contains(one); });
            auto is_carried = [&](const std::string &one) { return carried.contains(one); };
            for (bool grew = true; grew;) {
                grew = false;
                for (const auto &[tube, pair] : tubes)
                    for (const std::string &one : pair)
                        if (std::ranges::any_of(pair, is_carried) && !of_wings.contains(one))
                            grew |= carried.insert(one).second;
            }
            heavy_bodies = carried;
        } else {
            heavy_points = frame;
            if (!body.empty()) heavy_bodies = {body};
        }
        bool has_mass = false;
        for (int point : heavy_points)
            has_mass |= is_set(sheet("points")->read(point, "extra_mass"));
        for (const std::string &one : heavy_bodies)
            has_mass |= is_set(sheet("bodies")->read(row_of(bodies, one), "extra_mass"));
        return has_mass ? std::vector<int>() : frame;
    }

    void fill(const std::string &section, const std::string &key, const std::string &block,
              const std::string &header, const std::string &text,
              const std::function<bool(int)> &among = [](int) { return true; }) {
        bool took = sheet(block) && sheet(block)->fill_empty(header, text, among);
        told.add(section, key, (took ? "to the column " : "dropped, since the structure has it "
                                                          "in the column ")
                                   + header + " of " + block);
    }

    void move() {
        Value kite = old.root()["kite"], tether = old.root()["tether"];
        Value winch = old.root()["winch"];
        if (kite["mass"].given()) {
            double mass = kite["mass"].number();
            std::vector<std::vector<int>> frames;
            for (int wing = 0; wing < rows("wings") && mass > 0; wing++)
                frames.push_back(sharing(wing));
            bool any = false;
            for (const std::vector<int> &frame : frames) {
                for (int point : frame)
                    sheet("points")->fill(point, "extra_mass", yaml(mass / frame.size()));
                any |= !frame.empty();
            }
            told.add("kite", "mass", any ? "to the column extra_mass of the wing's points"
                                         : "dropped, since the structure has its masses");
        }
        if (Value drag = tether["cd_tether"]; drag.given())
            fill("tether", "cd_tether", "segments", "drag_coeff", flow_text(drag.raw()));
        if (Value damping = tether["rel_damping"]; damping.given())
            fill("tether", "rel_damping", "segments", "damping_per_stiffness",
                 flow_text(damping.raw()),
                 [&](int row) { return !sheet("segments")->read(row, "unit_damping").given(); });
        for (auto [key, header] :
             {std::pair("drum_radius", "drum_radius"), std::pair("gear_ratio", "gear_ratio"),
              std::pair("inertia_total", "inertia_total"),
              std::pair("f_coulomb", "coulomb_friction"),
              std::pair("c_vf", "viscous_coefficient")})
            if (winch[key].given())
                fill("winch", key, "winches", header, flow_text(winch[key].raw()));
        std::string polar;
        for (auto [key, part] : POLAR) {
            if (!kite[key].given()) return;
            polar += (polar.empty() ? "{" : ", ") + std::string(part) + ": "
                     + flow_text(kite[key].raw());
        }
        auto is_of_plates = [&](int row) {
            std::string mode = flow_text(sheet("wings")->read(row, "aero_mode").raw());
            std::ranges::transform(mode, mode.begin(), ::tolower);
            return mode.find("plate") != std::string::npos;
        };
        bool took = sheet("wings")
                    && sheet("wings")->fill_empty("plate_polar", polar + "}", is_of_plates);
        for (auto [key, part] : POLAR)
            told.add("kite", key, took ? "to the column plate_polar of wings"
                                       : "dropped, since the wing is not one of flat plates");
    }

    /// Keep the values of `initial` that are of use for the structure.
    void start(const std::optional<DepowerTape> &tape) {
        Value initial = old.root()["initial"];
        int n_winches = rows("winches");
        for (auto [key, count] : {std::pair("l_tethers", n_winches), std::pair("elevations", 1),
                                  std::pair("v_reel_outs", n_winches)}) {
            if (!initial[key].is_list() || n_winches == 0) continue;
            std::vector<double> values = initial[key].numbers();
            values.resize(std::min<size_t>(values.size(), count));
            if (values.empty()) continue;
            if (key == std::string("l_tethers")
                && std::ranges::any_of(values, [](double length) { return length <= 0; }))
                told.add("initial", key, "dropped, since a length is 0");
            else
                kept.emplace_back(key, list(values));
        }
        if (tape && !(sheet("segments")
                      && sheet("segments")->fill_empty(
                          "depower_lengths", list({tape->released, tape->pulled}), [&](int row) {
                              return name("segments", row) == tape->segment;
                          })))
            throw std::invalid_argument("the structure has no segment " + tape->segment
                                        + " without depower_lengths");
        if (!initial["depowers"].is_list() || initial["depowers"].numbers().empty()) return;
        bool has_tape = false;
        for (int row = 0; row < rows("segments"); row++)
            has_tape |= sheet("segments")->has(row, "depower_lengths");
        if (has_tape)
            kept.emplace_back("depowers", list({initial["depowers"].numbers()[0]}));
        else
            told.add("initial", "depowers", "dropped, since no segment has depower_lengths");
    }

    /// The wind that KiteUtils.jl takes from the settings, east, north and up [m/s].
    static std::string wind_vector(const Value &environment) {
        Value given = environment["wind_vec"], speed = environment["v_wind"];
        if (environment["use_wind_vec"].truth(false) || !speed.given())
            return given.given() ? flow_text(given.raw()) : list({0.0, 0.0, 0.0});
        double towards = environment["upwind_dir"].number(-90.0) * M_PI / 180 + M_PI;
        double rise = environment["upwind_elevation"].number(0.0) * M_PI / 180;
        std::vector<double> wind = {std::cos(rise) * std::sin(towards),
                                    std::cos(rise) * std::cos(towards), -std::sin(rise)};
        for (double &part : wind) part = std::round(speed.number() * part * 1e12) / 1e12 + 0.0;
        return list(wind);
    }

    /// The values of a `section` that the new settings may have, before those are left out
    /// that are told of.
    Kept given_in(const std::string &section) {
        Value given = old.root()[section];
        Kept values;
        // KiteUtils.jl takes 0 degC where the settings give no temperature
        if (section == "environment") values.emplace_back("temp_ref", "0.0");
        bool has_wind = false;
        for (Node child : entries(given)) {
            std::string key = key_of(child), text = flow_text(child);
            auto of_start = std::ranges::find(kept, key, &Kept::value_type::first);
            if (section == "initial" && of_start == kept.end()) continue;
            if (section == "solver" && key == "solver"
                && std::ranges::find(METHOD_NAMES, string_of(child.val()))
                       == std::end(METHOD_NAMES))
                continue;
            if (section == "initial") text = of_start->second;
            if (section == "environment" && key == "wind_vec")
                has_wind = true, text = wind_vector(given);
            if (section == "environment" && key == "temp_ref") values[0].second = text;
            else values.emplace_back(key, text);
        }
        if (section == "environment" && !has_wind)
            values.emplace_back("wind_vec", wind_vector(given));
        return values;
    }

    std::string new_settings() {
        Value schema = settings_schema().root();
        std::map<std::string, Names> taken;
        std::string text;
        for (Node rule : entries(schema["properties"])) {
            std::string section = key_of(rule), lines;
            for (const auto &[key, value] : given_in(section)) {
                if (entry(entry(rule, "properties"), key).invalid() || told.has(section, key))
                    continue;
                lines += "  " + key + ": " + value + "\n";
                taken[section].insert(key);
            }
            if (!lines.empty()) text += section + ":\n" + lines;
        }
        for (Node given : entries(old.root())) {
            std::string section = key_of(given);
            Node moved = entry(entry(schema["properties"].raw(), section), "movedKeys");
            if (moved.invalid()) moved = entry(schema["movedKeys"].raw(), section);
            for (Node child : entries(old.root()[section])) {
                std::string key = key_of(child);
                if (taken[section].contains(key)) continue;
                Node why = !moved.invalid() && moved.is_map() ? entry(moved, key) : moved;
                told.add(section, key, why.invalid() ? "is not known" : string_of(why.val()));
            }
        }
        return text;
    }

    std::string new_structure() {
        std::string body;
        for (Node child : entries(document.root())) {
            std::string key = key_of(child);
            if (key == "metadata") continue;
            body += sheet(key) ? "\n" + sheet(key)->text() : key + ": " + flow_text(child) + "\n";
        }
        Kept metadata;
        for (Node child : entries(document["metadata"]))
            metadata.emplace_back(key_of(child), flow_text(child));
        if (metadata.empty())
            metadata = {{"name", quoted("structure")}, {"description", "\"\""}, {"note", "\"\""}};
        for (const auto &[key, value] : Kept{
                 {"awesIO_version", quoted(awesio_version())},
                 {"schema", quoted("structure_schema.yml")},
                 {"n_points", std::to_string(rows("points"))},
                 {"connectivity_sha",
                  quoted(connectivity_sha(Document(body, "the structure")))}}) {
            auto found = std::ranges::find(metadata, key, &Kept::value_type::first);
            if (found == metadata.end()) metadata.emplace_back(key, value);
            else found->second = value;
        }
        std::string text = "metadata:\n";
        for (const auto &[key, value] : metadata) text += "  " + key + ": " + value + "\n";
        return text + body;
    }

    static constexpr std::pair<const char *, const char *> POLAR[] = {
        {"alpha_cl", "alpha_cl"}, {"cl_list", "cl"}, {"alpha_cd", "alpha_cd"},
        {"cd_list", "cd"}};

    Document old, document;
    std::map<std::string, Sheet> sheets;
    Kept kept; ///< the values of `initial` that the new settings have
    Told told;
};

} // namespace

Converted convert_settings(std::string_view settings, std::string_view structure,
                           const std::optional<DepowerTape> &tape) {
    return Converter(settings, structure).convert(tape);
}

} // namespace symawe
