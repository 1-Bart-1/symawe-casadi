/// The sections of a wing through the C functions: put in order, laid over the given ones, billowed
/// and twisted, and the share each has of the given ones.
#include "checks.hpp"
#include "vortex_step_method.hpp"

namespace vsm = vortex_step_method;

namespace {

using Vector = vsm::Vector;

constexpr double PI = 3.14159265358979323846;
constexpr double ROUNDING = 1e-12;
constexpr double SPAN = 20;

/// The sections over a wing and where they lie between the given ones.
struct Mesh {
    Numbers le, te, weight;
    std::vector<int> left;

    int size() const { return int(left.size()); }
};

int refine(const Numbers &le, const Numbers &te, int n_panels, int spacing, double billowing,
           Mesh &mesh) {
    mesh = {Numbers(3 * n_panels + 3), Numbers(3 * n_panels + 3), Numbers(n_panels + 1),
            std::vector<int>(n_panels + 1)};
    return vsm_refine(int(le.size() / 3), le.data(), te.data(), n_panels, spacing, billowing,
                      mesh.le.data(), mesh.te.data(), mesh.left.data(), mesh.weight.data());
}

Mesh refined(const Numbers &le, const Numbers &te, int n_panels, vsm_spacing spacing,
             double billowing = 0) {
    Mesh mesh;
    checked(refine(le, te, n_panels, spacing, billowing, mesh));
    return mesh;
}

/// Points at `x` along the wing's `y`.
Numbers edge(double x, const Numbers &y) {
    Numbers points;
    for (double along : y) points.insert(points.end(), {x, along, 0});
    return points;
}

Vector at(const Numbers &points, int k) {
    return {points[3 * k], points[3 * k + 1], points[3 * k + 2]};
}

/// `share` of `one` and as much of `other` as is asked for.
Vector mixed(double share, const Vector &one, double rest, const Vector &other) {
    return {share * one[0] + rest * other[0], share * one[1] + rest * other[1],
            share * one[2] + rest * other[2]};
}

double length(const Vector &vector) { return std::hypot(vector[0], vector[1], vector[2]); }

double distance(const Vector &one, const Vector &other) {
    return length(mixed(1, one, -1, other));
}

/// Lengths of the chords.
Numbers chords(const Numbers &le, const Numbers &te) {
    Numbers found;
    for (int k = 0; k < int(le.size() / 3); k++) found.push_back(distance(at(te, k), at(le, k)));
    return found;
}

/// Whether a mesh has the edges at x = 0 and -1 of a wing without sweep, its sections at `y`.
double off(const Mesh &mesh, const Numbers &y) {
    return std::max(gap(mesh.le, edge(0, y)), gap(mesh.te, edge(-1, y)));
}

void check_sections_in_any_order() {
    auto wing = [](const Numbers &y) {
        std::vector<vsm::Section> sections;
        for (double along : y)
            sections.push_back({{0, along, 0}, {0, along, 0}, vsm::Polar::inviscid()});
        return vsm::Wing(sections, {.n_panels = 10});
    };
    vsm::Wing one = wing({1, -1, -1.5});
    check(one.le[1] == 1 && one.le[31] == -1.5, "the first section is that farthest along y");
    for (const Numbers &y : {Numbers{-1.5, -1, 1}, Numbers{1, -1.5, -1}}) {
        vsm::Wing other = wing(y);
        check(gap(one.le, other.le) == 0 && gap(one.te, other.te) == 0,
              "a wing is the same whatever order its sections are given in");
    }
}

void check_a_turned_wing() {
    // rolled by 50 degrees after a yaw of -45, and moved until no section is at a positive y
    auto turned = [](const Vector &point) {
        double yaw = -PI / 4, roll = 50 * PI / 180;
        double x = std::cos(yaw) * point[0] - std::sin(yaw) * point[1];
        double y = std::sin(yaw) * point[0] + std::cos(yaw) * point[1];
        return Vector{x, std::cos(roll) * y - std::sin(roll) * point[2],
                      std::sin(roll) * y + std::cos(roll) * point[2]};
    };
    auto placed = [&](const Vector &point) { return mixed(1, turned(point), 1, {0, -50, 0}); };
    std::vector<vsm::Section> straight, sections;
    for (double y : {SPAN / 2, SPAN / 4, 0.0, -SPAN / 4, -SPAN / 2}) {
        straight.push_back({{0, y, 0}, {-1, y, 0}, vsm::Polar::inviscid()});
        sections.push_back({placed({0, y, 0}), placed({-1, y, 0}), vsm::Polar::inviscid()});
        check(sections.back().le[1] <= 1e-9, "the turned wing lies at negative y");
    }
    vsm::Wing expected(straight, {.n_panels = 6});
    vsm::Wing found(sections, {.n_panels = 6, .spanwise = turned({0, 1, 0})});
    double off = 0;
    for (int k = 0; k <= 6; k++)
        off = std::max({off, distance(at(found.le, k), placed(at(expected.le, k))),
                        distance(at(found.te, k), placed(at(expected.te, k)))});
    check(off < 1e-8, "the mesh of a turned wing is the turned mesh");
}

void check_even_spacing() {
    Numbers tips = {SPAN / 2, -SPAN / 2};
    for (int n : {1, 2, 4}) {
        Numbers y;
        for (int k = 0; k <= n; k++) y.push_back(SPAN / 2 - k * SPAN / n);
        Mesh mesh = refined(edge(0, tips), edge(-1, tips), n, VSM_UNIFORM);
        check(off(mesh, y) <= (n > 2 ? ROUNDING : 0), "sections are laid evenly along the span");
    }
    Numbers many = {SPAN / 2, SPAN / 4, 0, -SPAN / 4, -SPAN / 3, -SPAN / 2};
    Mesh mesh = refined(edge(0, many), edge(-1, many), 2, VSM_UNIFORM);
    check(off(mesh, {SPAN / 2, 0, -SPAN / 2}) < ROUNDING,
          "they are so between more given sections than there are panels");
}

void check_cosine_spacing() {
    Numbers tips = {SPAN / 2, -SPAN / 2};
    for (int n : {4, 20}) {
        Numbers y;
        for (int k = 0; k <= n; k++) y.push_back(SPAN / 2 * std::cos(k * PI / n));
        Mesh mesh = refined(edge(0, tips), edge(-1, tips), n, VSM_COSINE);
        check(off(mesh, y) < 1e-10, "sections are laid by the cosine along the span");
        check(mesh.le[1] - mesh.le[4] < mesh.le[3 * (n / 2) + 1] - mesh.le[3 * (n / 2) + 4],
              "which makes the panels at the tips narrower than in the middle");
        check(gap(chords(mesh.le, mesh.te), Numbers(n + 1, 1.0)) < 1e-10, "and keeps the chord");
    }
}

/// Between two sections the quarter chord, the chord's length and its direction change evenly.
void check_the_chords_between() {
    for (const Vector &tip : {Vector{-1, 0, 0}, Vector{-0.5, 0.05, 0.3}}) {
        Vector chord_1 = {-1, 0, 0}, le_1 = {0, 5, 0}, le_2 = {0, -5, 0};
        Vector quarter_1 = mixed(1, le_1, 0.25, chord_1), quarter_2 = mixed(1, le_2, 0.25, tip);
        Numbers le = vsm::flat({le_1, le_2});
        Numbers te = vsm::flat({mixed(1, le_1, 1, chord_1), mixed(1, le_2, 1, tip)});
        for (int n : {2, 5}) {
            Mesh mesh = refined(le, te, n, VSM_UNIFORM);
            for (int k = 0; k <= n; k++) {
                double share = double(k) / n, rest = 1 - share;
                Vector along = mixed(rest / length(chord_1), chord_1, share / length(tip), tip);
                double size = rest * length(chord_1) + share * length(tip);
                Vector quarter = mixed(rest, quarter_1, share, quarter_2);
                double part = size / length(along);
                check(distance(at(mesh.le, k), mixed(1, quarter, -0.25 * part, along)) < ROUNDING
                          && distance(at(mesh.te, k), mixed(1, quarter, 0.75 * part, along))
                                 < ROUNDING,
                      "a section between two has its share of their chords, by the quarter chord");
            }
        }
    }
}

void check_split_panels() {
    Mesh mesh = refined(edge(0, {0, -1, -2}), edge(-1, {0, -1, -2}), 6, VSM_SPLIT);
    check(off(mesh, {0, -1. / 3, -2. / 3, -1, -4. / 3, -5. / 3, -2}) < ROUNDING,
          "each given panel is split into equal ones");
    Numbers ribs = {4.5, 1.5, -1.5, -4.5}, le = edge(0, ribs), te = edge(-1, ribs);
    mesh = refined(le, te, 12, VSM_SPLIT);
    check(gap(chords(mesh.le, mesh.te), Numbers(13, 1.0)) < 1e-10,
          "the panels a given one is split into keep its chord");
    for (int rib = 0; rib < 4; rib++)
        check(at(mesh.le, 4 * rib) == at(le, rib) && at(mesh.te, 4 * rib) == at(te, rib),
              "the given sections stay among those they are split into");
    check(refine(le, te, 10, VSM_SPLIT, 0, mesh) == -1,
          "panels that are no multiple of the given ones are refused");
}

void check_the_polars_between() {
    Numbers angles = vsm::range(-10 * PI / 180, 30 * PI / 180, 40);
    std::vector<vsm::Polar> given;
    for (int k = 0; k < 3; k++) given.push_back(vsm::Polar::breukels(2 * k, 0.5 * k, angles));
    Numbers y = {SPAN / 2, 0, -SPAN / 2};
    Mesh mesh = refined(edge(0, y), edge(-1, y), 4, VSM_UNIFORM);
    check(off(mesh, {SPAN / 2, SPAN / 4, 0, -SPAN / 4, -SPAN / 2}) < ROUNDING,
          "sections with polars are laid like any");
    for (int k = 0; k <= 4; k++) {
        int left = mesh.left[k];
        check(std::abs(left + 1 - mesh.weight[k] - 0.5 * k) < ROUNDING,
              "a section has the shares of the given ones that it lies between");
        vsm::Polar found = given[left].blended(given[std::min(left + 1, 2)], mesh.weight[k]);
        const vsm::Polar &before = given[k / 2], &after = given[(k + 1) / 2];
        double off = 0;
        for (size_t i = 0; i < angles.size(); i++)
            off = std::max({off, std::abs(found.cl[i] - 0.5 * (before.cl[i] + after.cl[i])),
                            std::abs(found.cd[i] - 0.5 * (before.cd[i] + after.cd[i])),
                            std::abs(found.cm[i] - 0.5 * (before.cm[i] + after.cm[i]))});
        check(off < 1e-11, "so the polar at a given section is its own, halfway the mean of two");
    }
}

/// The length of the trailing edge from section `first` on over `n` panels.
double arc(const Mesh &mesh, int first, int n) {
    double found = 0;
    for (int k = first; k < first + n; k++) found += distance(at(mesh.te, k + 1), at(mesh.te, k));
    return found;
}

void check_billowing() {
    constexpr int PARTS = 8;
    Numbers ribs = {10, 7.5, 5, 2.5, 0}, le = edge(0, ribs), te = edge(-1, ribs);
    for (double billowing : {0.0, 0.01, 0.05, 0.1, 0.15}) {
        Mesh mesh = refined(le, te, 4 * PARTS, VSM_SPLIT, billowing);
        check(gap(chords(mesh.le, mesh.te), Numbers(4 * PARTS + 1, 1.0)) < 1e-8,
              "billowing keeps the chord");
        for (int bay = 0; bay < 4; bay++) {
            int first = bay * PARTS;
            check(at(mesh.le, first) == at(le, bay) && at(mesh.te, first) == at(te, bay)
                      && at(mesh.te, first + PARTS) == at(te, bay + 1),
                  "billowing leaves the given sections");
            check(std::abs(arc(mesh, first, PARTS) * (1 - billowing) - 2.5) < 1e-8,
                  "the straight trailing edge is as much shorter than its arc as is asked for");
            double sag = mesh.te[3 * (first + PARTS / 2) + 2];
            check(billowing > 0 ? sag < 0 : sag == 0,
                  "a trailing edge sags down behind chords along -x");
        }
    }
    Numbers y = {1, 0, -1}, front = edge(0, y), rear = edge(0.8, y);
    for (double billowing : {0.01, 0.05}) {
        Mesh mesh = refined(front, rear, 40, VSM_SPLIT, billowing);
        check(std::abs(arc(mesh, 0, 40) * (1 - billowing) - 2) < 1e-8
                  && gap(chords(mesh.le, mesh.te), Numbers(41, 0.8)) < 1e-8,
              "a wing with its chords along x billows by as much");
        check(at(mesh.te, 0) == at(rear, 0) && at(mesh.te, 20) == at(rear, 1)
                  && at(mesh.te, 40) == at(rear, 2), "and keeps its sections");
    }
    Mesh mesh;
    for (double billowing : {1.0, 1.5, -0.1})
        check(refine(le, te, 4 * PARTS, VSM_SPLIT, billowing, mesh) == -1,
              "a trailing edge that is all billow, or less than straight, is refused");
    check(refine(le, te, 32, VSM_UNIFORM, 0.1, mesh) == -1,
          "billowing between sections that are not split is refused");
}

/// A wing on an arc with unevenly spaced sections, chords that shrink to the tips, and its mirror
/// image in itself.
void check_the_sections_followed() {
    Numbers le, te;
    Numbers half = {1.0, 0.93, 0.85, 0.62, 0.45, 0.33, 0.18, 0.08};
    for (int k = 0; k < 16; k++) {
        double angle = 1.1 * (k < 8 ? half[k] : -half[15 - k]);
        double y = 4 * std::sin(angle), z = 4 * std::cos(angle);
        le.insert(le.end(), {0, y, z}), te.insert(te.end(), {1 + 1.5 * std::cos(angle), y, z});
    }
    auto quarter = [](const Numbers &front, const Numbers &rear, int k) {
        return mixed(0.75, at(front, k), 0.25, at(rear, k));
    };
    double span = distance(quarter(le, te, 0), quarter(le, te, 15));
    constexpr int N = 30;
    for (bool billows : {false, true}) {
        Mesh mesh = refined(le, te, N, billows ? VSM_SPLIT : VSM_UNIFORM, billows ? 0.05 : 0);
        std::vector<int> left(N + 1);
        Numbers weight(N + 1);
        checked(vsm_follow_sections(16, le.data(), te.data(), N + 1, mesh.le.data(),
                                    mesh.te.data(), left.data(), weight.data()));
        check(left[0] == 0 && weight[0] == 1 && left[N] == 14 && weight[N] == 0,
              "the first and last sections are those given");
        auto followed = [&](int k) {
            return mixed(weight[k], quarter(le, te, left[k]), 1 - weight[k],
                         quarter(le, te, left[k] + 1));
        };
        int n_same = 0;
        for (int k = 0; k <= N; k++) {
            Vector here = followed(k), mirrored = followed(N - k);
            mirrored[1] *= -1;
            check(gap({here.begin(), here.end()}, {mirrored.begin(), mirrored.end()})
                      < 1e-9 * span, "a symmetric wing is followed alike on both sides");
            Vector laid = quarter(mesh.le, mesh.te, k);
            check(distance(here, laid) < 0.1 * span, "a section is followed close to where it is");
            for (int given = 0; given < 16; given++) {
                if (distance(laid, quarter(le, te, given)) >= 1e-9) continue;
                n_same++;
                check(distance(here, quarter(le, te, given)) < 1e-9,
                      "a section on a given one is followed there");
            }
        }
        check(n_same >= (billows ? 16 : 2), "some sections lie on given ones");
    }
}

Numbers twisted(const Numbers &le, const Numbers &te, const Numbers &angle) {
    Numbers found(te.size());
    checked(vsm_twist(int(angle.size()), {0, 0}, le.data(), te.data(), angle.data(),
                      found.data()));
    return found;
}

void check_twist() {
    Numbers y = {1, 0, -1}, angle = {0.1, 0, -0.2}, expected;
    for (int k = 0; k < 3; k++)
        expected.insert(expected.end(),
                        {0.8 * std::cos(angle[k]), y[k], -0.8 * std::sin(angle[k])});
    check(gap(twisted(edge(0, y), edge(0.8, y), angle), expected) < ROUNDING,
          "twist turns chords nose up about their leading edges");

    // a swept section's chord has a part along the axis, which only a whole rotation keeps
    Numbers le = {0, 5, 1, 0, 0, 0, 0, -5, 1}, te = {1, 4.6, 1, 1, 0, 0, 1, -4.6, 1};
    Mesh mesh = refined(le, te, 8, VSM_UNIFORM);
    Numbers before = chords(mesh.le, mesh.te);
    for (double turn : {0.05, 0.2, 0.5}) {
        Numbers after = chords(mesh.le, twisted(mesh.le, mesh.te, Numbers(9, turn)));
        for (int k = 0; k < 9; k++) after[k] /= before[k];
        check(gap(after, Numbers(9, 1.0)) < ROUNDING, "twist keeps the length of a swept chord");
    }
}

} // namespace

int main() {
    return run({check_sections_in_any_order, check_a_turned_wing, check_even_spacing,
                check_cosine_spacing, check_the_chords_between, check_split_panels,
                check_the_polars_between, check_billowing, check_the_sections_followed,
                check_twist});
}
