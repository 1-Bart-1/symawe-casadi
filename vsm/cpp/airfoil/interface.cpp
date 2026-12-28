#include <Eigen/Core>
#include <algorithm>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "errors.hpp"
#include "leadingfoil.hpp"
#include "live_polars.hpp"
#include "polar_files.hpp"
#include "polars.hpp"
#include "polynomial_polar.hpp"
#include "section_aero.hpp"
#include "surface_pressure.hpp"
#include "vsm_airfoil.h"

struct vsm_neuralfoil {
    std::shared_ptr<const vsm::NeuralFoil> network;
};
struct vsm_polar_table {
    vsm::PolarTable polar;
};
struct vsm_section_aero {
    vsm::SectionAero aero;
};
struct vsm_live_polars {
    vsm::LivePolars live;
};

using namespace vsm;

static_assert(VSM_AIRFOIL_WEIGHTS == NeuralFoil::N_WEIGHTS);
static_assert(VSM_AIRFOIL_SIZE == 2 * NeuralFoil::N_WEIGHTS + 2);

namespace {

void check_counts(std::initializer_list<int> counts) {
    if (std::ranges::any_of(counts, [](int count) { return count < 1; }))
        throw std::invalid_argument("a count below one");
}

template <typename Given>
Given &checked(Given *given, const char *what) {
    if (!given) throw std::invalid_argument(std::string("no ") + what + " given");
    return *given;
}

VectorXd read(const double *values, int n) {
    return Eigen::Map<const VectorXd>(&checked(values, "array"), n);
}
MatrixXd read(const double *values, int rows, int columns) {
    return Eigen::Map<const MatrixXd>(&checked(values, "array"), rows, columns);
}
Contour read_contour(int n, const double *x, const double *y) {
    check_counts({n});
    return {read(x, n), read(y, n)};
}

/// Run `action` for the kind of number that has `directions`, plain ones where there are none.
template <typename Action>
void with_numbers(Directions directions, Action &&action) {
    if (directions.first < 0 || directions.second < 0)
        throw std::invalid_argument("fewer than no directions");
    if (slab_count(directions) == 1) action.template operator()<double>();
    else action.template operator()<Jet<>>();
}
/// `n` numbers with their derivatives from an array in slabs.
template <typename Number>
std::vector<Number> read_slabs(const double *values, int n, Directions directions) {
    checked(values, "array");
    std::vector<Number> numbers;
    for (int i = 0; i < n; i++)
        if constexpr (std::is_same_v<Number, double>)
            numbers.push_back(values[i]);
        else
            numbers.push_back({directions,
                               Eigen::Map<const Eigen::ArrayXd, 0, Eigen::InnerStride<>>(
                                   values + i, slab_count(directions), Eigen::InnerStride<>(n))});
    return numbers;
}
/// Write number `i` of `n` into an array in slabs.
void write_slabs(double number, int, int i, double *out) { out[i] = number; }
void write_slabs(const Jet<> &number, int n, int i, double *out) {
    for (int slab = 0; slab < number.size(); slab++) out[size_t(slab) * n + i] = number[slab];
}
template <typename Number>
void write_slabs(const std::vector<Number> &numbers, double *out) {
    int n = numbers.size();
    for (int i = 0; i < n; i++) write_slabs(numbers[i], n, i, out);
}

/// Write `values` column by column where `out` is given.
template <typename Values>
void write(const Eigen::MatrixBase<Values> &values, double *out) {
    if (out) Eigen::Map<MatrixXd>(out, values.rows(), values.cols()) = values;
}
void write(const Contour &contour, double *x, double *y) {
    write(contour.x, x);
    write(contour.y, y);
}

KulfanParameters read_airfoil(const double *airfoil, int n_weights) {
    check_counts({n_weights});
    VectorXd numbers = read(airfoil, 2 * n_weights + 2);
    return {numbers.head(n_weights), numbers.segment(n_weights, n_weights),
            numbers(2 * n_weights), numbers(2 * n_weights + 1)};
}
void write(const KulfanParameters &airfoil, double *out) {
    VectorXd numbers(airfoil.upper_weights.size() + airfoil.lower_weights.size() + 2);
    numbers << airfoil.upper_weights, airfoil.lower_weights, airfoil.leading_edge_weight,
        airfoil.te_thickness;
    write(numbers, out);
}
std::vector<KulfanParameters> read_airfoils(const double *airfoils, int n) {
    checked(airfoils, "airfoil");
    std::vector<KulfanParameters> read;
    for (int i = 0; i < n; i++)
        read.push_back(read_airfoil(airfoils + i * VSM_AIRFOIL_SIZE, VSM_AIRFOIL_WEIGHTS));
    return read;
}

Chord chord_of(int chord) {
    if (chord == VSM_FOREMOST_TO_REAREST) return Chord::FOREMOST_TO_REAREST;
    if (chord == VSM_TO_MIDDLE_OF_ENDS) return Chord::TO_MIDDLE_OF_ENDS;
    throw std::invalid_argument("no chord " + std::to_string(chord));
}
ShrinkWrap method_of(const vsm_shrink_wrap_settings &settings) {
    return {settings.clearance, settings.min_concave_radius, settings.min_clearance,
            settings.n_points, settings.curvature_weight};
}
Deflection deflection_of(const vsm_deflection_settings &settings) {
    return {settings.crease_frac, settings.thickness_frac, settings.flip_thickness_neg != 0};
}

/// The nodes of panel `panel` in arrays that hold those of all panels.
struct Nodes {
    Nodes(const int *start, int panel)
        : first((&checked(start, "start"))[panel]), count(start[panel + 1] - first) {
        if (first < 0) throw std::invalid_argument("a contour that starts before the first node");
        check_counts({count});
    }
    int first, count;
};

} // namespace

/* ---- Contours ---- */

int vsm_normalize_contour(int n, const double *x, const double *y, int chord, double *x_out,
                          double *y_out, double *frame) {
    return guarded([&] {
        ChordFrame had;
        write(normalized(read_contour(n, x, y), chord_of(chord), &had), x_out, y_out);
        write(Eigen::Vector4d(had.x, had.y, had.chord, had.angle), frame);
    });
}

void vsm_default_shrink_wrap_settings(vsm_shrink_wrap_settings *settings) {
    ShrinkWrap method;
    *settings = {method.clearance, method.min_concave_radius, method.min_clearance,
                 method.curvature_weight, method.n_points};
}

int vsm_shrink_wrap(int n, const double *x, const double *y,
                    const vsm_shrink_wrap_settings *settings, double *x_out, double *y_out) {
    return guarded([&] {
        write(shrink_wrap(read_contour(n, x, y), method_of(checked(settings, "settings"))), x_out,
              y_out);
    });
}

int vsm_crossing_panels(int n, const double *x, const double *y, int *panels) {
    return guarded([&] {
        auto [first, second] =
            crossing_panels(read_contour(n, x, y)).value_or(std::pair(-1, -1));
        checked(panels, "array") = first;
        panels[1] = second;
    });
}

int vsm_surface_heights(int n, vsm_directions directions, const double *x, const double *y,
                        const double *station, double *lower, double *upper) {
    return guarded([&] {
        check_counts({n});
        with_numbers(directions, [&]<typename Number>() {
            auto heights = surface_heights(read_slabs<Number>(x, n, directions),
                                           read_slabs<Number>(y, n, directions),
                                           read_slabs<Number>(station, 1, directions)[0]);
            write_slabs(heights.first, 1, 0, &checked(lower, "lower height"));
            write_slabs(heights.second, 1, 0, &checked(upper, "upper height"));
        });
    });
}

int vsm_turn_trailing_edge(int n, vsm_directions directions, double *x, double *y,
                           const double *angle, const double *hinge_x, const double *hinge_y) {
    return guarded([&] {
        check_counts({n});
        with_numbers(directions, [&]<typename Number>() {
            auto turned_x = read_slabs<Number>(x, n, directions),
                 turned_y = read_slabs<Number>(y, n, directions);
            turn_trailing_edge(turned_x, turned_y, read_slabs<Number>(angle, 1, directions)[0],
                               read_slabs<Number>(hinge_x, 1, directions)[0],
                               read_slabs<Number>(hinge_y, 1, directions)[0]);
            write_slabs(turned_x, x);
            write_slabs(turned_y, y);
        });
    });
}

void vsm_default_deflection_settings(vsm_deflection_settings *settings) {
    Deflection deflection;
    *settings = {deflection.crease_frac, deflection.thickness_frac,
                 deflection.flip_thickness_neg};
}

int vsm_deform_section(int n, const double *x, const double *y, double delta,
                       const vsm_deflection_settings *deflection,
                       const vsm_shrink_wrap_settings *wrap, double *x_out, double *y_out,
                       double *airfoil) {
    return guarded([&] {
        DeformedSection section =
            deform_section(read_contour(n, x, y), delta,
                           deflection_of(checked(deflection, "deflection settings")),
                           method_of(checked(wrap, "shrink wrap settings")));
        write(section.contour, x_out, y_out);
        write(section.fit.parameters, airfoil);
    });
}

/* ---- Class-shape transformation ---- */

int vsm_fit_airfoil(int n, const double *x, const double *y, int n_weights, int chord,
                    double *airfoil, int *n_dropped) {
    return guarded([&] {
        KulfanFit fit = fit_kulfan(read_contour(n, x, y), n_weights, chord_of(chord));
        write(fit.parameters, airfoil);
        if (n_dropped) *n_dropped = fit.n_dropped;
    });
}

int vsm_airfoil_contour(int n_weights, const double *airfoil, int n_points, double *x,
                        double *y) {
    return guarded([&] { write(contour_of(read_airfoil(airfoil, n_weights), n_points), x, y); });
}

int vsm_shape_matrix(int n, vsm_directions directions, const double *x, int n_weights,
                     double *matrix) {
    return guarded([&] {
        check_counts({n, n_weights});
        checked(matrix, "matrix");
        with_numbers(directions, [&]<typename Number>() {
            auto fractions = read_slabs<Number>(x, n, directions);
            for (int node = 0; node < n; node++) {
                auto row = shape_row(fractions[node], n_weights);
                for (int i = 0; i < n_weights; i++)
                    write_slabs(row[i], n * n_weights, i * n + node, matrix);
            }
        });
    });
}

int vsm_deflection_basis(int n_stations, int n_weights, double ridge, double *x,
                         double *projection) {
    return guarded([&] {
        KulfanBasis basis(n_stations, n_weights, ridge);
        write(basis.x, x);
        write(basis.projection, projection);
    });
}

int vsm_deform_airfoil(int n_stations, int n_weights, double ridge, const double *airfoil,
                       const double *upper, const double *lower, double *airfoil_out) {
    return guarded([&] {
        write(KulfanBasis(n_stations, n_weights, ridge)
                  .deform(read_airfoil(airfoil, n_weights), read(upper, n_stations),
                          read(lower, n_stations)),
              airfoil_out);
    });
}

int vsm_chord_line(int n, vsm_directions directions, const double *x, const double *deflection,
                   double *offset, double *slope, double *residual) {
    return guarded([&] {
        check_counts({n});
        VectorXd stations = read(x, n);
        with_numbers(directions, [&]<typename Number>() {
            auto deflections = read_slabs<Number>(deflection, n, directions);
            ChordLine<Number> line(stations, deflections);
            write_slabs(line.offset, 1, 0, &checked(offset, "offset"));
            write_slabs(line.slope, 1, 0, &checked(slope, "slope"));
            for (int i = 0; residual && i < n; i++)
                write_slabs(line.residual(stations[i], deflections[i]), n, i, residual);
        });
    });
}

int vsm_resample_deflection(int n, vsm_directions directions, const double *fractions,
                            const double *deflections, int n_stations, const double *x,
                            double *resampled) {
    return guarded([&] {
        check_counts({n, n_stations});
        checked(resampled, "array");
        with_numbers(directions, [&]<typename Number>() {
            write_slabs(resampled_deflection(read_slabs<Number>(fractions, n, directions),
                                             read_slabs<Number>(deflections, n, directions),
                                             read(x, n_stations)),
                        resampled);
        });
    });
}

/* ---- NeuralFoil ---- */

int vsm_load_neuralfoil(const char *directory, const char *model_size,
                        vsm_neuralfoil **network) {
    return guarded([&] {
        auto loaded = std::make_shared<const NeuralFoil>(&checked(directory, "directory"),
                                                         &checked(model_size, "model size"));
        checked(network, "place for the network") = new vsm_neuralfoil{std::move(loaded)};
    });
}

void vsm_free_neuralfoil(vsm_neuralfoil *network) { delete network; }

int vsm_neuralfoil_station_count(const vsm_neuralfoil *network, int *n_stations) {
    return guarded([&] {
        checked(n_stations, "count") = checked(network, "network").network->stations.size();
    });
}

int vsm_neuralfoil_stations(const vsm_neuralfoil *network, double *x) {
    return guarded([&] { write(checked(network, "network").network->stations, x); });
}

int vsm_evaluate_neuralfoil(const vsm_neuralfoil *network, int n, const double *airfoils,
                            const vsm_airfoil_flow *flow, const vsm_airfoil_response *out) {
    return guarded([&] {
        check_counts({n});
        checked(flow, "flow");
        checked(out, "response");
        std::vector<KulfanParameters> given = read_airfoils(airfoils, n);
        VectorXd alpha = read(flow->alpha, n), reynolds = read(flow->reynolds, n);
        MatrixXf inputs(NeuralFoil::N_INPUTS, n);
        for (int i = 0; i < n; i++) {
            FlowCondition condition{alpha(i), reynolds(i)};
            if (flow->n_crit) condition.n_crit = flow->n_crit[i];
            if (flow->xtr_upper) condition.xtr_upper = flow->xtr_upper[i];
            if (flow->xtr_lower) condition.xtr_lower = flow->xtr_lower[i];
            inputs.col(i) = NeuralFoil::input_of(given[i], condition);
        }
        NeuralFoilOutput output = checked(network, "network").network->evaluate(inputs);
        AirfoilCoefficients coefficients = output.coefficients();
        write(coefficients.cl, out->cl);
        write(coefficients.cd, out->cd);
        write(coefficients.cm, out->cm);
        write(coefficients.confidence, out->confidence);
        Transition transition = output.transition();
        write(transition.upper, out->xtr_upper);
        write(transition.lower, out->xtr_lower);
        auto write_layer = [&](Side side, double *theta, double *shape_factor,
                               double *edge_velocity) {
            if (theta || shape_factor) {
                BoundaryLayer layer = output.boundary_layer(side, reynolds);
                write(layer.theta, theta);
                write(layer.shape_factor, shape_factor);
            }
            if (edge_velocity) write(output.edge_velocity(side), edge_velocity);
        };
        write_layer(Side::UPPER, out->theta_upper, out->shape_factor_upper,
                    out->edge_velocity_upper);
        write_layer(Side::LOWER, out->theta_lower, out->shape_factor_lower,
                    out->edge_velocity_lower);
    });
}

/* ---- Surface pressure and friction ---- */

int vsm_contour_pressure(int n, const double *x, const double *y, int n_stations,
                         const double *stations, const double *edge_velocity_upper,
                         const double *edge_velocity_lower, double *cp) {
    return guarded([&] {
        check_counts({n_stations});
        write(contour_pressure(read_contour(n, x, y), read(stations, n_stations),
                               read(edge_velocity_upper, n_stations),
                               read(edge_velocity_lower, n_stations)),
              cp);
    });
}

int vsm_flat_plate_friction(int n, vsm_directions directions, const double *x,
                            const double *reynolds, double *cf) {
    return guarded([&] {
        check_counts({n});
        checked(cf, "array");
        with_numbers(directions, [&]<typename Number>() {
            auto fractions = read_slabs<Number>(x, n, directions);
            Number speed = read_slabs<Number>(reynolds, 1, directions)[0];
            for (int i = 0; i < n; i++)
                write_slabs(flat_plate_friction(fractions[i], speed), n, i, cf);
        });
    });
}

/* ---- Tables over angle of attack and trailing edge deflection ---- */

void vsm_default_sweep_settings(vsm_sweep_settings *settings) {
    SweepSettings defaults;
    settings->n_crit = defaults.n_crit;
    settings->xtr_upper = defaults.xtr_upper;
    settings->xtr_lower = defaults.xtr_lower;
    vsm_default_deflection_settings(&settings->deflection);
    vsm_default_shrink_wrap_settings(&settings->wrap);
}

int vsm_sweep_section(const vsm_neuralfoil *network, int n, const double *x, const double *y,
                      int n_alpha, const double *alpha, int n_delta, const double *delta,
                      double reynolds, const vsm_sweep_settings *settings,
                      const vsm_sweep *out) {
    return guarded([&] {
        check_counts({n_alpha, n_delta});
        checked(settings, "settings");
        checked(out, "sweep");
        SectionSweep sweep = sweep_section(
            *checked(network, "network").network, read_contour(n, x, y), read(alpha, n_alpha),
            read(delta, n_delta), reynolds,
            {settings->n_crit, settings->xtr_upper, settings->xtr_lower,
             deflection_of(settings->deflection), method_of(settings->wrap)});
        write(sweep.cl, out->cl);
        write(sweep.cd, out->cd);
        write(sweep.cm, out->cm);
        write(sweep.confidence, out->confidence);
        write(sweep.surface.x, out->x);
        write(sweep.surface.y, out->y);
        write(sweep.surface.cp, out->cp);
        write(sweep.surface.cf, out->cf);
    });
}

int vsm_fill_nans(int n_tables, int n_alpha, int n_delta, double *values, int *n_filled) {
    return guarded([&] {
        check_counts({n_tables, n_alpha, n_delta});
        Eigen::Map<MatrixXd> tables(&checked(values, "table"), n_tables, n_alpha * n_delta);
        int total = 0;
        for (int i = 0; i < n_tables; i++) {
            if (!tables.row(i).hasNaN()) continue;
            MatrixXd table = tables.row(i).reshaped(n_alpha, n_delta);
            total += fill_nans(table);
            tables.row(i) = table.reshaped().transpose();
        }
        if (n_filled) *n_filled = total;
    });
}

/* ---- Polars and contours ---- */

namespace {

PolarTable read(const struct vsm_polar_grid *given) {
    const struct vsm_polar_grid &polar = checked(given, "polar");
    int n_alpha = polar.n_alpha, n_delta = polar.n_delta;
    check_counts({n_alpha, n_delta});
    return {read(polar.alpha, n_alpha), read(polar.delta, n_delta),
            read(polar.cl, n_alpha, n_delta), read(polar.cd, n_alpha, n_delta),
            read(polar.cm, n_alpha, n_delta)};
}

} // namespace

int vsm_blend_polars(const struct vsm_polar_grid *one, const struct vsm_polar_grid *other,
                     double share, vsm_polar_table **blended) {
    return guarded([&] {
        checked(blended, "place for the polar") =
            new vsm_polar_table{read(one).blended(read(other), share)};
    });
}

int vsm_read_polar(const char *path, vsm_polar_table **table) {
    return guarded([&] {
        checked(table, "place for the polar") =
            new vsm_polar_table{read_polar(&checked(path, "path"))};
    });
}

int vsm_read_polar_matrices(const char *cl, const char *cd, const char *cm,
                            vsm_polar_table **table) {
    return guarded([&] {
        checked(table, "place for the polar") = new vsm_polar_table{read_polar_matrices(
            &checked(cl, "path"), &checked(cd, "path"), &checked(cm, "path"))};
    });
}

int vsm_grid_of(const vsm_polar_table *table, struct vsm_polar_grid *polar) {
    return guarded([&] {
        const PolarTable &held = checked(table, "table").polar;
        checked(polar, "place for the polar") = {
            int(held.alpha.size()), int(held.delta.size()), held.alpha.data(), held.delta.data(),
            held.cl.data(),         held.cd.data(),         held.cm.data()};
    });
}

void vsm_free_polar_table(vsm_polar_table *table) { delete table; }

int vsm_read_contour(const char *path, int capacity, int *count, double *x, double *y) {
    return guarded([&] {
        Contour contour = read_contour(&checked(path, "path"));
        checked(count, "place for the count") = contour.size();
        int n = std::min<int>(capacity, contour.size());
        if (n < 1) return;
        std::copy_n(contour.x.data(), n, &checked(x, "array"));
        std::copy_n(contour.y.data(), n, &checked(y, "array"));
    });
}

/* ---- Surfaces ---- */

int vsm_make_section_aero(int n_nodes, int n_alpha, const double *alpha, int n_delta,
                          const double *delta, const double *x, const double *y,
                          const double *cp, const double *cf, vsm_section_aero **aero) {
    return guarded([&] {
        check_counts({n_nodes, n_alpha, n_delta});
        int n_states = n_alpha * n_delta;
        checked(aero, "place for the surface") = new vsm_section_aero{SectionAero(
            read(alpha, n_alpha), read(delta, n_delta), read(x, n_nodes, n_delta),
            read(y, n_nodes, n_delta), read(cp, n_nodes, n_states), read(cf, n_nodes, n_states))};
    });
}

int vsm_blend_section_aero(const vsm_section_aero *aero, const vsm_section_aero *other,
                           double share, vsm_section_aero **blended) {
    return guarded([&] {
        checked(blended, "place for the surface") = new vsm_section_aero{
            checked(aero, "surface").aero.blended(checked(other, "other surface").aero, share)};
    });
}

void vsm_free_section_aero(vsm_section_aero *aero) { delete aero; }

int vsm_section_surface(const vsm_section_aero *aero, double alpha, double delta, double *x,
                        double *y, double *cp, double *cf) {
    return guarded([&] {
        SurfaceState state = checked(aero, "surface").aero.at(alpha, delta);
        write(state.contour, x, y);
        write(state.cp, cp);
        write(state.cf, cf);
    });
}

/* ---- Live polars ---- */

int vsm_make_live_polars(const vsm_neuralfoil *network, int n_panels, const double *airfoils,
                         int n_offsets, const double *offsets, double n_crit, int n_stations,
                         vsm_live_polars **live) {
    return guarded([&] {
        check_counts({n_panels, n_offsets});
        VectorXd sampled = offsets ? read(offsets, n_offsets) : LivePolars::default_offsets();
        if (sampled.size() != n_offsets)
            throw std::invalid_argument("the default sample offsets are " +
                                        std::to_string(sampled.size()) + ", not " +
                                        std::to_string(n_offsets));
        checked(live, "place for the live polars") = new vsm_live_polars{
            LivePolars(checked(network, "network").network, read_airfoils(airfoils, n_panels),
                       sampled, n_crit, n_stations)};
    });
}

int vsm_copy_live_polars(const vsm_live_polars *live, vsm_live_polars **copy) {
    return guarded([&] {
        checked(copy, "place for the live polars") =
            new vsm_live_polars{checked(live, "live polars").live};
    });
}

void vsm_free_live_polars(vsm_live_polars *live) { delete live; }

int vsm_deform_live_polars(vsm_live_polars *handle, const double *deflection) {
    return guarded([&] {
        LivePolars &live = checked(handle, "live polars").live;
        if (deflection)
            live.deform(read(deflection, live.basis.x.size(), live.n_panels()));
        else
            live.undeform();
    });
}

int vsm_live_airfoils(const vsm_live_polars *handle, double *airfoils) {
    return guarded([&] {
        const LivePolars &live = checked(handle, "live polars").live;
        for (int panel = 0; panel < live.n_panels(); panel++)
            write(live.deformed[panel], &checked(airfoils, "array") + panel * VSM_AIRFOIL_SIZE);
    });
}

int vsm_sample_live_polars(vsm_live_polars *handle, const double *alpha_ref,
                           const double *reynolds, double *alpha, double *cl, double *cd,
                           double *cm, double *confidence) {
    return guarded([&] {
        LivePolars &live = checked(handle, "live polars").live;
        SampledPolars polars =
            live.sample(read(alpha_ref, live.n_panels()), read(reynolds, live.n_panels()));
        write(polars.alpha, alpha);
        write(polars.cl, cl);
        write(polars.cd, cd);
        write(polars.cm, cm);
        write(polars.confidence, confidence);
    });
}

int vsm_live_polar_drift(const vsm_live_polars *handle, const double *alpha, double *drift) {
    return guarded([&] {
        const LivePolars &live = checked(handle, "live polars").live;
        checked(drift, "drift") = live.drift(read(alpha, live.n_panels()));
    });
}

int vsm_live_pressure(const vsm_live_polars *handle, const int *start, const double *x,
                      const double *y, const double *alpha, const double *reynolds, double *cp) {
    return guarded([&] {
        const LivePolars &live = checked(handle, "live polars").live;
        std::vector<Contour> contours;
        for (int panel = 0; panel < live.n_panels(); panel++) {
            Nodes nodes(start, panel);
            contours.push_back(read_contour(nodes.count, &checked(x, "x") + nodes.first,
                                            &checked(y, "y") + nodes.first));
        }
        std::vector<VectorXd> pressure = live.pressure(contours, read(alpha, live.n_panels()),
                                                       read(reynolds, live.n_panels()));
        for (int panel = 0; panel < live.n_panels(); panel++)
            write(pressure[panel], &checked(cp, "array") + start[panel]);
    });
}

int vsm_live_shape_offset(const vsm_live_polars *handle, const int *start, const double *x,
                          double *offset) {
    return guarded([&] {
        const LivePolars &live = checked(handle, "live polars").live;
        for (int panel = 0; panel < live.n_panels(); panel++) {
            Nodes nodes(start, panel);
            VectorXd fractions = read(&checked(x, "x") + nodes.first, nodes.count);
            write(live.shape_offset(panel, fractions),
                  &checked(offset, "array") + nodes.first);
        }
    });
}

/* ---- LeadingFoil ---- */

static InflatableProfile given(const vsm_inflatable_profile *profile) {
    const auto &[t, eta, kappa, delta, lambda, phi] = checked(profile, "profile");
    return {t, eta, kappa, delta, lambda, phi};
}

int vsm_evaluate_leadingfoil(const vsm_inflatable_profile *profile, double reynolds, int n,
                             const double *alpha, double *cl, double *cd, double *cm,
                             double *confidence) {
    return guarded([&] {
        check_counts({n});
        AirfoilCoefficients found = leadingfoil(given(profile), read(alpha, n), reynolds);
        write(found.cl, cl);
        write(found.cd, cd);
        write(found.cm, cm);
        write(found.confidence, confidence);
    });
}

int vsm_leadingfoil_knows(const vsm_inflatable_profile *profile, double reynolds, int *known) {
    return guarded([&] { checked(known, "known") = leadingfoil_knows(given(profile), reynolds); });
}

/* ---- Polynomial polars ---- */

int vsm_breukels_polynomial(double t, double kappa, double *coefficients) {
    return guarded([&] { write(breukels_polar(t, kappa), coefficients); });
}

int vsm_stalling_polynomial(int n, vsm_directions directions, int n_powers,
                            const double *coefficients, double stall_angle, const double *alpha,
                            double *cl, double *cd, double *cm) {
    return guarded([&] {
        check_counts({n, n_powers});
        checked(coefficients, "array");
        Polar polar{n_powers, 1, nullptr,
                    {coefficients, coefficients + n_powers, coefficients + 2 * n_powers},
                    stall_angle};
        with_numbers(directions, [&]<typename Number>() {
            auto angles = read_slabs<Number>(alpha, n, directions);
            for (auto [which, out] : {std::pair(LIFT, cl), {DRAG, cd}, {MOMENT, cm}})
                for (int i = 0; out && i < n; i++)
                    write_slabs(polar.at(which, angles[i]), n, i, out);
        });
    });
}
