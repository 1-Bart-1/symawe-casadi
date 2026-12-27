/// Polars and contours through the C functions: read from files and blended.
#include <filesystem>
#include <fstream>
#include <string>

#include "checks.hpp"
#include "vsm_airfoil.h"

namespace {

constexpr double DEGREE = 3.14159265358979323846 / 180;
constexpr double ROUNDING = 1e-12;

/// A polar with arrays of its own.
struct Polar {
    Numbers alpha, delta, cl, cd, cm;

    vsm_polar_grid view() const {
        return {int(alpha.size()), int(delta.size()), alpha.data(), delta.data(),
                cl.data(),         cd.data(),         cm.data()};
    }
};

/// The numbers of `table`, which is freed.
Polar taken(vsm_polar_table *table) {
    vsm_polar_grid view;
    checked(vsm_grid_of(table, &view));
    auto array = [](const double *from, int n) { return Numbers(from, from + n); };
    int n = view.n_alpha * view.n_delta;
    Polar polar = {array(view.alpha, view.n_alpha), array(view.delta, view.n_delta),
                   array(view.cl, n), array(view.cd, n), array(view.cm, n)};
    vsm_free_polar_table(table);
    return polar;
}

Polar blended(const Polar &one, const Polar &other, double share) {
    vsm_polar_grid first = one.view(), second = other.view();
    vsm_polar_table *table;
    checked(vsm_blend_polars(&first, &second, share, &table));
    return taken(table);
}

/// A file that is there as long as this is.
struct File {
    std::string path;

    File(const std::string &name, const std::string &text)
        : path((std::filesystem::temp_directory_path() / ("vsm_test_polars_" + name)).string()) {
        std::ofstream(path) << text;
    }
    ~File() { std::filesystem::remove(path); }
};

Polar read(const File &file) {
    vsm_polar_table *table;
    checked(vsm_read_polar(file.path.c_str(), &table));
    return taken(table);
}

void check_a_blend_on_the_same_angles() {
    Polar one = {{0, 1}, {0, 0.5}, {1, 2, 3, 4}, {1, 1, 2, 2}, {0, 0, 0, 4}};
    Polar other = {{0, 1}, {0, 0.5}, {5, 6, 7, 8}, {3, 3, 2, 2}, {4, 0, 0, 0}};
    Polar found = blended(one, other, 0.75);
    check(found.alpha == one.alpha && found.delta == one.delta,
          "polars on the same angles are blended on these");
    check(gap(found.cl, {2, 3, 4, 5}) + gap(found.cd, {1.5, 1.5, 2, 2})
                  + gap(found.cm, {1, 0, 0, 3}) < ROUNDING,
          "a blend has the shares asked for of both");
}

void check_a_blend_on_other_angles() {
    Polar one = {{0, 2}, {0}, {0, 2}, {1, 2}, {0, 4}};
    Polar other = {{1, 3}, {0}, {10, 30}, {0.5, 2.5}, {1, 1}};
    Polar found = blended(one, other, 0.5);
    check(gap(found.alpha, {0, 1, 2, 3}) == 0, "polars are blended on the angles of both");
    check(gap(found.cl, {5, 5.5, 11, 16}) < ROUNDING,
          "each polar is read at the other's angles, its lift kept beyond its own");
    check(gap(found.cd, {0.5, 1, 1.75, 2.5}) < ROUNDING,
          "drag goes on linearly beyond a polar's own angles, not below zero");
    Polar turned = blended(one, {{0, 2}, {0, 1}, {0, 2, 4, 6}, {1, 2, 1, 2}, {0, 4, 0, 4}}, 0.5);
    check(gap(turned.delta, {0, 1}) == 0 && gap(turned.cl, {0, 2, 2, 4}) < ROUNDING,
          "a polar of one deflection holds at every other");
}

void check_angles_that_do_not_ascend() {
    Polar falling = {{1, 0}, {0}, {0, 0}, {0, 0}, {0, 0}};
    Polar found = blended(falling, falling, 0.5);
    check(found.alpha == falling.alpha, "polars on the same angles may have them in any order");
    Polar rising = {{0, 1}, {0}, {0, 0}, {0, 0}, {0, 0}};
    vsm_polar_grid given = falling.view(), other = rising.view();
    vsm_polar_table *table;
    check(vsm_blend_polars(&given, &other, 0.5, &table) == -1,
          "a polar whose angles do not ascend is not read at those of another");
}

void check_polar_files() {
    Polar found =
        read({"plain.csv", "Alpha, Cd,Cs,Cl,CmPitch\n10,0.2,0,1,-0.1\n-5,0.1,0,-0.5,0\n"});
    check(gap(found.alpha, {-5 * DEGREE, 10 * DEGREE}) < ROUNDING,
          "the angles of a file are degrees, in any order");
    check(gap(found.cl, {-0.5, 1}) + gap(found.cd, {0.1, 0.2}) + gap(found.cm, {0, -0.1}) == 0,
          "the columns of a file are found by their names");
    found = read({"gap.csv", "alpha,cl,cd,cm\n0,1,1,1\n1,NaN,1,1\n2,3,1,1\n"});
    check(gap(found.cl, {1, 3}) == 0, "a row that is not all numbers is left out");
    found = read({"flap.csv", "alpha,delta,cl,cd,cm\n"
                              "0,0,1,0,0\n0,5,2,0,0\n1,0,3,0,0\n1,5,4,0,0\n"});
    check(gap(found.delta, {0, 5 * DEGREE}) < ROUNDING && gap(found.cl, {1, 3, 2, 4}) == 0,
          "a file with deflections is a table over both angles");
    vsm_polar_table *table;
    File without("without.csv", "alpha,cl,cd\n0,1,1\n1,1,1\n");
    check(vsm_read_polar(without.path.c_str(), &table) == -1
              && std::string(vsm_last_error()).find("cm") != std::string::npos,
          "a file without moments is refused by the name of the column");
    check(vsm_read_polar("no such file", &table) == -1, "a file that is not there is refused");
}

void check_files_of_matrices() {
    File cl("cl.csv", "C_l,δ=0.0°,δ=5.0°\nα=0.0°,1,2\nα=2.0°,3,4\n");
    File cd("cd.csv", "C_d,δ=0.0°,δ=5.0°\nα=0.0°,5,6\nα=2.0°,7,8\n");
    vsm_polar_table *table;
    checked(vsm_read_polar_matrices(cl.path.c_str(), cd.path.c_str(), cl.path.c_str(), &table));
    Polar found = taken(table);
    check(gap(found.alpha, {0, 2 * DEGREE}) + gap(found.delta, {0, 5 * DEGREE}) < ROUNDING,
          "matrices have the angles of their labels");
    check(gap(found.cl, {1, 3, 2, 4}) + gap(found.cd, {5, 7, 6, 8}) == 0,
          "matrices have a row for each angle of attack");
}

void check_blended_surfaces() {
    Numbers alpha = {0, 1, 2}, delta = {0}, x = {1, 0}, y = {0, 0};
    auto surface = [&](int n_alpha, double level) {
        Numbers values(2 * n_alpha, level);
        vsm_section_aero *made;
        checked(vsm_make_section_aero(2, n_alpha, alpha.data(), 1, delta.data(), x.data(), y.data(),
                                      values.data(), values.data(), &made));
        return made;
    };
    vsm_section_aero *one = surface(2, 1), *other = surface(2, 3), *longer = surface(3, 3), *blend;
    checked(vsm_blend_section_aero(one, other, 0.25, &blend));
    Numbers found_x(2), found_y(2), cp(2), cf(2);
    checked(vsm_section_surface(blend, 0.5, 0, found_x.data(), found_y.data(), cp.data(),
                                cf.data()));
    check(gap(cp, {2.5, 2.5}) + gap(cf, {2.5, 2.5}) < ROUNDING && found_x == x,
          "a blend of two surfaces has the shares asked for of both");
    vsm_free_section_aero(blend);
    check(vsm_blend_section_aero(one, longer, 0.25, &blend) == -1,
          "surfaces on grids of other lengths are refused");
    for (vsm_section_aero *surface : {one, other, longer}) vsm_free_section_aero(surface);
}

void check_contour_files() {
    for (const char *text : {"name of it\n1 0\n0.5\t0.1\n0 0\n", "1,0\n0.5, 0.1\n0;0\n"}) {
        File file("contour.dat", text);
        int count = 0;
        checked(vsm_read_contour(file.path.c_str(), 0, &count, nullptr, nullptr));
        Numbers x(count), y(count);
        checked(vsm_read_contour(file.path.c_str(), count, &count, x.data(), y.data()));
        check(gap(x, {1, 0.5, 0}) + gap(y, {0, 0.1, 0}) == 0,
              "the nodes of a contour are its lines of two numbers");
    }
    File nodeless("nodeless.dat", "a section\nNaN NaN\n");
    int count = -1;
    checked(vsm_read_contour(nodeless.path.c_str(), 0, &count, nullptr, nullptr));
    check(count == 0, "a contour without coordinates has no nodes");
}

} // namespace

int main() {
    return run({check_a_blend_on_the_same_angles, check_a_blend_on_other_angles,
                check_angles_that_do_not_ascend, check_polar_files, check_files_of_matrices,
                check_blended_surfaces, check_contour_files});
}
