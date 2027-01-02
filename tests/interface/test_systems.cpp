/// Systems read from documents and written back, and what their segments and tubes join.
#include "kites.hpp"

namespace {

/// `KiteGeometry.connectivity_sha` of the two-segment hanging line, as Julia computed it on load.
const char *LINE_2_SHA = "3dd31d4852b2aab2743405f54a061528f005890a5e1143acaa7fafe632e659f8";
constexpr double LENGTH = 2;

/// A tube of `n_elements` along x, clamped at x = 0, a mass on a point at its tip unless the
/// points are its `riders`.
sc::System cantilever(int n_elements, const Json &riders = {}) {
    auto node = [](int k) { return "node_" + std::to_string(k); };
    Json bodies, tubes;
    Json tip = {{{"name", "tip"}, {"pos_ENU", {LENGTH, 0, 0}}, {"body", node(n_elements)},
                 {"extra_mass", 1.0}}};
    for (int k = 0; k <= n_elements; k++)
        bodies.push_back({{"name", node(k)}, {"pos_ENU", {LENGTH * k / n_elements, 0, 0}},
                          {"Q_KA2ENU", {1, 0, 0, 0}}, {"extra_mass", 0.2}, {"fixed", k == 0},
                          {"extra_inertia_KA", {{0.01, 0, 0}, {0, 0.01, 0}, {0, 0, 0.01}}}});
    for (int k = 0; k < n_elements; k++)
        tubes.push_back({{"name", "tube_" + std::to_string(k)}, {"bodies", {node(k), node(k + 1)}},
                         {"EA", 1e7}, {"GA", 2e4}, {"GJ", 300.0}, {"EIy", 800.0}, {"EIz", 800.0},
                         {"shear_coeff", 8.0 / 9}, {"damping", 0.01}});
    return system_of({{"points", riders.is_null() ? tip : riders}, {"bodies", bodies},
                      {"tubes", tubes}});
}

void check_the_metadata_of_a_document() {
    Json written = of_yaml(system_of(hanging_line(2)).document("line"))["metadata"];
    std::vector<std::string> keys;
    for (const auto &[key, value] : written.items()) keys.push_back(key);
    std::sort(keys.begin(), keys.end());
    check(keys == std::vector<std::string>{"awesIO_version", "connectivity_sha", "description",
                                           "n_points", "name", "note", "schema"},
          "a written document carries the metadata KiteGeometry requires");
    check(written["connectivity_sha"] == LINE_2_SHA, "and the hash of what it joins");
}

void check_reads_back(const sc::System &system, const std::string &what,
                      const std::string &settings = SETTINGS.dump()) {
    std::string written = system.document("system");
    sc::System read(written, settings);
    check(read.document("system") == written, what + " is written again as it was");
    sc::Model model(system), again(read);
    sc::Numbers x = model.initial_state(), x_again = again.initial_state();
    check_close(vector(x_again), vector(x), 1e-15, 0, what + " reads back at its state");
    VectorXd nudge = 1e-3 * noise(model.n_states(), 1, 0);
    VectorXd expected = rate(model, numbers(vector(x) + nudge), model.parameters());
    check_close(rate(again, numbers(vector(x_again) + nudge), again.parameters()), expected, 0,
                1e-10 * expected.cwiseAbs().maxCoeff(), what + " moves as written");
}

void check_systems_read_back() {
    Json riders = {{{"name", "on_body"}, {"pos_ENU", {LENGTH, 0, 0}}, {"body", "node_2"},
                    {"tube", nullptr}, {"extra_mass", 1.0}},
                   {{"name", "on_tube"}, {"pos_ENU", {0.5, 0, 0}}, {"body", nullptr},
                    {"tube", "tube_0"}, {"extra_mass", 0.5}}};
    check_reads_back(cantilever(2, riders), "a system of bodies, tubes and riding points");
    std::string folder = V3_FOLDER, settings = folder + "/v3_settings.yml";
    sc::System kite = sc::System::read_files(folder + "/v3_beam_structure.yml", settings);
    check_reads_back(kite, "the V3 of beams", sc::read_text(settings));
    kite.remove_wing();
    check(kite.count("wing") == 0, "a wing is removed");
    check_reads_back(kite, "the V3 of beams without its wing", sc::read_text(settings));
}

void check_a_document_that_cannot_be_read() {
    Json line = {{"name", "line"}, {"law", "linear"},
                 {"parameters", {{"density", 1.0}, {"youngs_modulus", 1e9}}}};
    Json segment = {{"name", "0"}, {"points", {"0", "1"}}, {"rest_length", 1.0},
                    {"diameter", 0.01}, {"material", "line"}};
    Json points = {{{"name", "0"}, {"pos_ENU", {0, 0, 0}}},
                   {{"name", "1"}, {"pos_ENU", {1, 0, 0}}}};
    auto read = [&](const Json &changed) {
        return system_of({{"materials", {line}}, {"segments", {with(segment, changed)}},
                          {"points", points}});
    };
    check(read(Json::object()).count("segments") == 1, "a line of two points is read");
    for (const auto &[changed, message] :
         {std::pair<Json, const char *>({{"points", {"0", "nowhere"}}}, "nowhere"),
          {{{"material", "rubber"}}, "rubber"}, {{{"diameter", nullptr}}, "diameter"}})
        check_refused([&] { read(changed); }, message,
                      std::string("a document that cannot be read says where: ") + message);
}

/// A file as V3Kite.jl keeps them, which KiteGeometry.jl places a kite from.
const char *AUTHORING = R"(
variables: {dyneema: {n_segments: 6, density: 970}}
points:
  headers: [name, pos_cad, type, wing_idx, transform_idx]
  data:
    - [kcu, [0, 0, 0], DYNAMIC, 1, 1]
transforms:
  headers: [idx, elevation]
  data: [[1, 70]]
)";

void check_documents_of_kitegeometry() {
    std::string folder = V3_FOLDER;
    for (auto [name, n_points] :
         {std::pair("v3_structure.yml", 44), {"v3_beam_structure.yml", 220}}) {
        sc::System system =
            sc::System::read_files(folder + "/" + name, folder + "/v3_settings.yml");
        check(system.count("points") == n_points && sc::Model(system).n_states() > 0,
              std::string("a document that KiteGeometry wrote is read: ") + name);
    }
    check_refused([] { sc::System(AUTHORING, SETTINGS.dump()); },
                  "not a placed document: KiteGeometry.jl places", "a file it places from");
}

void check_what_segments_and_tubes_join() {
    sc::System line = system_of(hanging_line(3)), tube = cantilever(2);
    sc::Model model(line);
    Fields out = evaluate(model, {}, {}, {"pos", "length"});
    for (int k = 0; k < line.count("segments"); k++) {
        auto [first, second] = line.ends("segments", k);
        check(first != second, "a segment joins two points");
        check_close((out["pos"].col(first) - out["pos"].col(second)).norm(), out["length"](k),
                    1e-12, 0, "a segment is as long as its points are apart");
        check(model.system().ends("segments", k) == line.ends("segments", k),
              "a model's segments join what the system's do");
        if (k < 2)
            check(tube.ends("tubes", k) == std::pair(k, k + 1), "a tube names its bodies");
    }
    check_refused([&] { line.ends("points", 0); }, "only segments, tubes and faces have ends",
                  "the ends of a point");
}

void check_the_line_of_a_bent_tube() {
    constexpr int PARTS = 1000;
    sc::System system = cantilever(2);
    sc::Model model(system);
    sc::Numbers x = at_rest(model, model.parameters());
    MatrixXd pos = part_of(model, x, "x.body_pos"), quat = part_of(model, x, "x.body_quat");
    sc::Numbers places(pos.data(), pos.data() + pos.size());
    sc::Numbers turns(quat.data(), quat.data() + quat.size());
    MatrixXd lines = matrix(system.tube_lines(places, turns, PARTS));
    check(lines.cols() == 2 * (PARTS + 1), "a line has a point at every part's end");
    for (int tube = 0; tube < 2; tube++) {
        auto [first, second] = system.ends("tubes", tube);
        MatrixXd line = lines.middleCols(tube * (PARTS + 1), PARTS + 1);
        check_close(line.col(0), pos.col(first), 0, 1e-12, "a tube's line starts at its body");
        check_close(line.col(PARTS), pos.col(second), 0, 1e-12, "and ends at the other");
        Vector3d leaves = line.col(1) - line.col(0);
        Vector3d arrives = line.col(PARTS) - line.col(PARTS - 1);
        check(leaves.cross(arrives).norm() > 5e-3 * leaves.squaredNorm(), "the tube is bent");
        check_close(leaves.normalized(), rotation(quat.col(first)) * Vector3d::UnitX(), 1e-5, 1e-3,
                    "a bent tube's line leaves its body along its axis");
        check_close(arrives.normalized(), rotation(quat.col(second)) * Vector3d::UnitX(), 1e-5,
                    1e-3, "and reaches the other along that one's");
    }
    check_refused([&] { system.tube_lines(places, turns, 0); }, "at least one part",
                  "a line of no parts");
}

} // namespace

int main() {
    return run({check_the_metadata_of_a_document, check_systems_read_back,
                check_a_document_that_cannot_be_read, check_documents_of_kitegeometry,
                check_what_segments_and_tubes_join, check_the_line_of_a_bent_tube});
}
