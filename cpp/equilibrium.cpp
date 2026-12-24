#include "equilibrium.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <stdexcept>

namespace symawe {
namespace {

using Eigen::Matrix3d;
using Eigen::Matrix3Xd;
using Eigen::Quaterniond;

/// The matrix that takes w to `v` x w.
Matrix3d cross_matrix(const Vector3d &v) {
    return Matrix3d{{0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0}};
}

/// The structure of a model at rest, in coordinates whose forces are inertia times acceleration:
/// the free points' positions, the bodies' centres of mass and turns about their own axes, and
/// the splits of the pulleys and the twists of the stations.
class Structure {
public:
    Structure(Model &model, const VectorXd &x, const VectorXd &p, int base)
        : model(model), p(p) {
        model.evaluate(x, p);
        base_pos = model.read("pos").col(base);
        find_places();
        weigh();
    }

    int size() const { return inertia.rows(); }
    int n_moves() const { return points.size() + bodies.size(); }
    int turn_of(size_t body) const { return 3 * (n_moves() + body); }
    int first_scalar() const { return turn_of(bodies.size()); }

    /// `x` with nothing moving.
    VectorXd at_rest(VectorXd x) const {
        for (const char *rate : {"x.vel", "x.pulley_vel", "x.winch_vel", "x.body_vel",
                                 "x.body_omega", "x.station_twist_vel"}) {
            const Field &field = model.network().field(rate);
            field.write(MatrixXd::Zero(field.size, field.count), x.data());
        }
        return x;
    }

    /// `x` moved by a `step` of the coordinates.
    VectorXd moved(VectorXd x, const VectorXd &step) const {
        for (size_t k = 0; k < points.size(); k++)
            for (int axis = 0; axis < 3; axis++)
                x[places.pos.at(axis, points[k])] += step[3 * k + axis];
        for (size_t k = 0; k < bodies.size(); k++) {
            Body body = body_at(x, k);
            Vector3d com = body.pos + body.quat * arms.col(k)
                           + step.segment<3>(3 * (points.size() + k));
            Vector3d half = step.segment<3>(turn_of(k)) / 2;
            Quaterniond turned =
                (body.quat * Quaterniond(1, half.x(), half.y(), half.z())).normalized();
            Vector3d pos = com - turned * arms.col(k);
            Vector4d quat(turned.w(), turned.x(), turned.y(), turned.z());
            for (int axis = 0; axis < 3; axis++)
                x[places.body_pos.at(axis, bodies[k])] = pos[axis];
            for (int row = 0; row < 4; row++)
                x[places.body_quat.at(row, bodies[k])] = quat[row];
        }
        for (size_t k = 0; k < scalars.size(); k++)
            x[scalars[k].place] += step[first_scalar() + k];
        return x;
    }

    /// The force on each coordinate [N], [N m] at the state `x`, which is at rest.
    VectorXd force(const VectorXd &x) {
        model.evaluate(x, p);
        VectorXd rate(x.size());
        for (const Field *field : model.network().fields_of("d.")) {
            MatrixXd values = model.read(field->name);
            const Field &state = model.network().field("x" + field->name.substr(1));
            state.write(values, rate.data());
        }
        VectorXd found = accelerations(x, rate);
        for (size_t k = 0; k < bodies.size(); k++) spin_rates.col(k) = found.segment<3>(turn_of(k));
        return inertia * found;
    }

    /// Minus the derivative of the force to the coordinates at `x`, where the force was last
    /// found.
    MatrixXd stiffness(const VectorXd &x) {
        SparseMatrix by_state = model.linearize(x, p).by_state;
        MatrixXd rates = by_state * coordinates_to_state(x);
        MatrixXd by_step(size(), size());
        for (int k = 0; k < size(); k++) by_step.col(k) = accelerations(x, rates.col(k));
        // the arm of a body's centre turns with it
        for (size_t k = 0; k < bodies.size(); k++) {
            Matrix3d rotation = body_at(x, k).quat.toRotationMatrix();
            Vector3d pull = spin_rates.col(k).cross(arms.col(k));
            by_step.block<3, 3>(3 * (points.size() + k), turn_of(k)) -=
                rotation * cross_matrix(pull);
        }
        return -inertia * by_step;
    }

    /// The angular momentum about the base [kg m^2] of the kite, its tethers left out, for a
    /// unit rate of each coordinate.
    MatrixXd pose(const VectorXd &x) const {
        MatrixXd rows = MatrixXd::Zero(3, size());
        for (size_t k = 0; k < points.size(); k++)
            if (!on_tether.contains(points[k]))
                rows.middleCols<3>(3 * k) =
                    inertia(3 * k, 3 * k) * cross_matrix(place(x, k) - base_pos);
        for (size_t k = 0; k < bodies.size(); k++) {
            int move = points.size() + k;
            rows.middleCols<3>(3 * move) =
                inertia(3 * move, 3 * move) * cross_matrix(place(x, move) - base_pos);
            rows.middleCols<3>(turn_of(k)) =
                body_at(x, k).quat.toRotationMatrix()
                * inertia.block<3, 3>(turn_of(k), turn_of(k));
        }
        return rows;
    }

    /// Moment about the base [N m] of the `force` on the coordinates.
    Vector3d moment(const VectorXd &x, const VectorXd &force) const {
        Vector3d sum = Vector3d::Zero();
        for (int k = 0; k < n_moves(); k++)
            sum += (place(x, k) - base_pos).cross(force.segment<3>(3 * k));
        for (size_t k = 0; k < bodies.size(); k++)
            sum += body_at(x, k).quat * force.segment<3>(turn_of(k));
        return sum;
    }

    /// The largest force or moment on one of the coordinates.
    double largest(const VectorXd &force) const {
        double most = 0;
        for (int k = 0; k < first_scalar(); k += 3)
            most = std::max(most, force.segment<3>(k).norm());
        for (int k = first_scalar(); k < size(); k++) most = std::max(most, std::abs(force[k]));
        return most;
    }

    /// The weight of the kite and the air's load on it [N], where the model was evaluated.
    double load() {
        double g = model.read("p.g")(0, 0), mass = 0;
        for (size_t k = 0; k < points.size(); k++)
            if (!on_tether.contains(points[k])) mass += inertia(3 * k, 3 * k);
        for (int k = points.size(); k < n_moves(); k++) mass += inertia(3 * k, 3 * k);
        double air = 0;
        if (model.system().wing) air = model.read("aero_force_b").norm();
        return g * mass + air;
    }

    MatrixXd inertia; ///< of the coordinates [kg], [kg m^2]

private:
    struct Body {
        Vector3d pos;
        Quaterniond quat;
    };
    /// The state's fields the coordinates move.
    struct Places {
        const Field &pos, &vel, &body_pos, &body_quat, &body_vel, &body_omega;
    };
    struct Scalar {
        int place, rate; ///< in the state
        double inertia;
    };

    void find_places() {
        MatrixXd held = model.read("p.fix_static");
        const Indices &free = model.free_points();
        for (size_t k = 0; k < free.size(); k++)
            if (held(0, free[k]) == 0) points.push_back(k), named.push_back(free[k]);
        MatrixXd body_held = model.read("p.body_fix_static");
        const std::vector<symawe::Body> &all = model.system().bodies;
        for (size_t k = 0; k < all.size(); k++)
            if (!all[k].fixed && body_held(0, k) == 0) bodies.push_back(k);
        for (const Tether &tether : model.system().tethers)
            for (int k : tether.segments) {
                const Segment &segment = model.system().segments[k];
                for (size_t j = 0; j < points.size(); j++)
                    if (named[j] == segment.src || named[j] == segment.dst)
                        on_tether.insert(points[j]);
            }
        const KiteNetwork &net = model.network();
        MatrixXd braked = model.read("p.pulley_brake"), length = model.read("p.pulley_length");
        MatrixXd density = model.read("p.density"), diameter = model.read("p.diameter");
        for (size_t k = 0; k < model.system().pulleys.size(); k++) {
            int rope = model.system().pulleys[k].first;
            if (braked(0, k) != 0) continue;
            double area = M_PI / 4 * diameter(0, rope) * diameter(0, rope);
            scalars.push_back({net.field("x.pulley_len").at(0, k),
                               net.field("x.pulley_vel").at(0, k),
                               density(0, rope) * area * length(0, k)});
        }
        MatrixXd own = model.read("p.station_mass"), carried = model.read("station_mass");
        const std::vector<Station> &stations = model.system().stations;
        for (int k = 0, turning = 0; k < int(stations.size()); k++) {
            if (!stations[k].turns) continue;
            scalars.push_back({net.field("x.station_twist").at(0, turning),
                               net.field("x.station_twist_vel").at(0, turning),
                               (own(0, k) + carried(0, k)) * stations[k].chord.squaredNorm() / 3});
            turning++;
        }
    }

    void weigh() {
        inertia = MatrixXd::Zero(first_scalar() + scalars.size(),
                                 first_scalar() + scalars.size());
        MatrixXd mass = model.read("mass"), air = model.read("p.apparent_mass");
        for (size_t k = 0; k < points.size(); k++)
            inertia.diagonal().segment<3>(3 * k).setConstant(mass(0, named[k])
                                                             + air(0, named[k]));
        arms.resize(3, bodies.size());
        spin_rates = Matrix3Xd::Zero(3, bodies.size());
        if (!bodies.empty()) {
            MatrixXd weight = model.read("body_mass"), arm = model.read("com_offset");
            MatrixXd own = model.read("p.body_apparent_mass");
            MatrixXd carried = model.read("carried_apparent_mass");
            MatrixXd tensor = model.read("body_inertia");
            for (size_t k = 0; k < bodies.size(); k++) {
                int body = bodies[k];
                inertia.diagonal().segment<3>(3 * (points.size() + k))
                    .setConstant(weight(0, body) + own(0, body) + carried(0, body));
                arms.col(k) = arm.col(body);
                Eigen::Vector<double, 6> i = tensor.col(body);
                inertia.block<3, 3>(turn_of(k), turn_of(k)) =
                    Matrix3d{{i[0], i[3], i[4]}, {i[3], i[1], i[5]}, {i[4], i[5], i[2]}};
            }
        }
        for (size_t k = 0; k < scalars.size(); k++)
            inertia(first_scalar() + k, first_scalar() + k) = scalars[k].inertia;
    }

    static Vector3d column(const Field &field, int k, const VectorXd &x) {
        return {x[field.at(0, k)], x[field.at(1, k)], x[field.at(2, k)]};
    }
    Body body_at(const VectorXd &x, size_t k) const {
        const Field &quat = places.body_quat;
        int body = bodies[k];
        return {column(places.body_pos, body, x),
                Quaterniond(x[quat.at(0, body)], x[quat.at(1, body)], x[quat.at(2, body)],
                            x[quat.at(3, body)])};
    }
    /// Where the free point, or after those the body's centre of mass, `k` is.
    Vector3d place(const VectorXd &x, int k) const {
        if (k < int(points.size())) return column(places.pos, points[k], x);
        Body body = body_at(x, k - points.size());
        return body.pos + body.quat * arms.col(k - points.size());
    }

    /// The coordinates' accelerations, given the state's `rate` at rest at `x`.
    VectorXd accelerations(const VectorXd &x, const VectorXd &rate) {
        VectorXd found(size());
        for (size_t k = 0; k < points.size(); k++)
            found.segment<3>(3 * k) = column(places.vel, points[k], rate);
        for (size_t k = 0; k < bodies.size(); k++) {
            Vector3d turning = column(places.body_omega, bodies[k], rate);
            found.segment<3>(3 * (points.size() + k)) =
                column(places.body_vel, bodies[k], rate)
                + body_at(x, k).quat * turning.cross(arms.col(k));
            found.segment<3>(turn_of(k)) = turning;
        }
        for (size_t k = 0; k < scalars.size(); k++)
            found[first_scalar() + k] = rate[scalars[k].rate];
        return found;
    }

    /// How the state moves with each coordinate.
    MatrixXd coordinates_to_state(const VectorXd &x) const {
        MatrixXd motion = MatrixXd::Zero(x.size(), size());
        for (size_t k = 0; k < points.size(); k++)
            for (int axis = 0; axis < 3; axis++)
                motion(places.pos.at(axis, points[k]), 3 * k + axis) = 1;
        for (size_t k = 0; k < bodies.size(); k++) {
            Quaterniond quat = body_at(x, k).quat;
            Matrix3d by_turn = quat.toRotationMatrix() * cross_matrix(arms.col(k));
            for (int axis = 0; axis < 3; axis++) {
                int move = 3 * (points.size() + k) + axis, turn = turn_of(k) + axis;
                motion(places.body_pos.at(axis, bodies[k]), move) = 1;
                for (int row = 0; row < 3; row++)
                    motion(places.body_pos.at(row, bodies[k]), turn) = by_turn(row, axis);
                Vector3d half = Vector3d::Unit(axis) / 2;
                Quaterniond change = quat * Quaterniond(0, half.x(), half.y(), half.z());
                Vector4d rows(change.w(), change.x(), change.y(), change.z());
                for (int row = 0; row < 4; row++)
                    motion(places.body_quat.at(row, bodies[k]), turn) = rows[row];
            }
        }
        for (size_t k = 0; k < scalars.size(); k++)
            motion(scalars[k].place, first_scalar() + k) = 1;
        return motion;
    }

    Model &model;
    const VectorXd &p;
    Places places{model.network().field("x.pos"),       model.network().field("x.vel"),
                  model.network().field("x.body_pos"),  model.network().field("x.body_quat"),
                  model.network().field("x.body_vel"),  model.network().field("x.body_omega")};
    Vector3d base_pos;
    Indices points, named; ///< the free points that move, among the free and among all points
    Indices bodies;        ///< those that move
    std::set<int> on_tether;
    std::vector<Scalar> scalars;
    Matrix3Xd arms; ///< from the bodies' origins to their centres of mass [m], body frame
    Matrix3Xd spin_rates; ///< of the bodies [rad/s^2], body frame, where the force was last found
};

/// The part of `force` that a turn of the whole, whose momentum `pose` gives, does not take.
VectorXd unbalanced(const MatrixXd &pose, const VectorXd &force) {
    if (pose.isZero(0)) return force;
    MatrixXd gram = pose * pose.transpose();
    return force - pose.transpose() * gram.completeOrthogonalDecomposition().solve(pose * force);
}

/// A step along which `force` does work and the pose stays, by Newton's method on the
/// `stiffness` with `damping` [1/s^2] times the inertia added, raised until there is one.
VectorXd descent(const Structure &structure, const MatrixXd &stiffness, const MatrixXd &pose,
                 const VectorXd &force, double &damping, double smallest) {
    constexpr int MAX_TRIES = 30;
    int n = force.size();
    MatrixXd system = MatrixXd::Zero(n + 3, n + 3);
    system.topRightCorner(n, 3) = pose.transpose();
    system.bottomLeftCorner(3, n) = pose;
    VectorXd right = VectorXd::Zero(n + 3);
    right.head(n) = force;
    for (int k = 0; k < MAX_TRIES; k++) {
        system.topLeftCorner(n, n) = stiffness + damping * structure.inertia;
        VectorXd step = system.fullPivLu().solve(right).head(n);
        if (step.allFinite() && force.dot(step) > 0) return step;
        damping = std::max(10 * damping, smallest);
    }
    throw std::runtime_error("no equilibrium found: no step lowers the potential energy");
}

/// The share of `step` to take from `x`: all of it while the force still does work at its end,
/// else about where that work has halved from `work`. A place where the wing's flow has no
/// solution counts as beyond that.
double line_search(Structure &structure, const VectorXd &x, const VectorXd &step, double work) {
    constexpr int MAX_TRIES = 8;
    auto work_at = [&](double share) -> std::optional<double> {
        try {
            return structure.force(structure.moved(x, share * step)).dot(step);
        } catch (const std::runtime_error &) {
            return {};
        }
    };
    double low = 0, work_low = work, high = 1;
    std::optional<double> work_high = work_at(1);
    if (work_high && *work_high >= 0) return 1;
    for (int k = 0; k < MAX_TRIES; k++) {
        double share = work_high ? low + (high - low) * work_low / (work_low - *work_high)
                                 : (low + high) / 2;
        std::optional<double> left = work_at(share);
        if (left && std::abs(*left) <= 0.5 * work) return share;
        if (left && *left > 0)
            low = share, work_low = *left;
        else
            high = share, work_high = left;
    }
    return low > 0 || !work_high ? low : high;
}

} // namespace

Equilibrium find_equilibrium(Model &model, const VectorXd &x_guess, const VectorXd &p, int base,
                             const EquilibriumSettings &settings) {
    Structure structure(model, x_guess, p, base);
    VectorXd x = structure.at_rest(x_guess), force = structure.force(x);
    double damping = 0;
    for (int iteration = 0;; iteration++) {
        double tolerance = settings.rtol * structure.load();
        MatrixXd pose = structure.pose(x);
        double residual = structure.largest(unbalanced(pose, force));
        bool converged = residual <= tolerance;
        if (converged || iteration == settings.max_iterations || !std::isfinite(residual))
            return {x, converged, iteration, residual, structure.moment(x, force)};
        MatrixXd stiffness = structure.stiffness(x);
        double smallest = 1e-6 * (stiffness.diagonal().array().abs()
                                  / structure.inertia.diagonal().array()).maxCoeff();
        VectorXd step = descent(structure, stiffness, pose, force, damping, smallest);
        double move = 0, turn = 0;
        for (int k = 0; k < structure.first_scalar(); k += 3) {
            double &most = k < 3 * structure.n_moves() ? move : turn;
            most = std::max(most, step.segment<3>(k).norm());
        }
        step *= std::min({1.0, settings.move_limit / move, settings.turn_limit / turn});
        double share = line_search(structure, x, step, force.dot(step));
        x = structure.moved(x, share * step);
        force = structure.force(x);
        if (share == 1) damping /= 2;
        if (share < 0.25) damping = std::max(4 * damping, smallest);
    }
}

VectorXd find_steady_state(Model &model, const VectorXd &x, const VectorXd &p, double duration,
                           double dt) {
    if (!(dt > 0) || !(duration >= 0))
        throw std::invalid_argument("a steady state needs a positive step and duration");
    VectorXd held = p;
    auto set = [&](const char *field, int column) {
        held[model.network().field(field).at(0, column) - model.n_states()] = 1;
    };
    for (size_t k = 0; k < model.system().winches.size(); k++) set("p.winch_brake", k);
    if (model.system().wing && model.system().wing->body >= 0)
        set("p.body_fix_sphere", model.system().wing->body);
    Model flying = model;
    flying.start(x, {});
    VectorXd state = x;
    for (int k = 0; k < std::lround(duration / dt); k++) state = flying.step(held, dt);
    return state;
}

} // namespace symawe
