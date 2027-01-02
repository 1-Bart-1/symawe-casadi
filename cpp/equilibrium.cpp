#include "equilibrium.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace symawe {
namespace {

using Eigen::Matrix3d;
using Eigen::Matrix3Xd;
using Eigen::MatrixX3d;
using Entries = std::vector<Eigen::Triplet<double>>;

/// The matrix that takes w to `v` x w.
Matrix3d cross_matrix(const Vector3d &v) {
    return Matrix3d{{0, -v[2], v[1]}, {v[2], 0, -v[0]}, {-v[1], v[0], 0}};
}

SparseMatrix sparse(int n_rows, int n_columns, const Entries &entries) {
    SparseMatrix matrix(n_rows, n_columns);
    matrix.setFromTriplets(entries.begin(), entries.end());
    return matrix;
}

/// The structure of a model whose kites each move as one piece about a base, in coordinates
/// whose forces are inertia times acceleration: the free points' positions, the bodies' centres
/// of mass and turns about their own axes, and the splits of the pulleys and the twists of the
/// stations.
///
/// The spin of each kite about its base [rad/s], world frame, a column each, is all the motion
/// there is.
class Structure {
public:
    /// A kite is all of it but the tethers where its pose is held about one of the `bases`, else
    /// everything is one.
    Structure(Model &model, const VectorXd &x, const VectorXd &p, const Indices &bases)
        : model(model), p(p), base_pos(Matrix3Xd::Zero(3, std::max<size_t>(bases.size(), 1))) {
        model.evaluate(x, p);
        for (size_t k = 0; k < bases.size(); k++) base_pos.col(k) = model.read("pos").col(bases[k]);
        find_places(!bases.empty());
        weigh();
    }

    int n_kites() const { return base_pos.cols(); }
    /// The coordinates' part of `rows` that is of the kite `k`.
    auto of_kite(const MatrixXd &rows, int k) const { return rows.middleRows<3>(3 * k); }

    int size() const { return inertia.rows(); }
    int n_moves() const { return points.size() + bodies.size(); }
    int turn_of(size_t body) const { return 3 * (n_moves() + body); }
    int first_scalar() const { return turn_of(bodies.size()); }

    /// `x` moving with the `spin` and no other way.
    VectorXd in_motion(VectorXd x, const Matrix3Xd &spin) const {
        for (const char *rate : {"x.vel", "x.pulley_vel", "x.winch_vel", "x.body_vel",
                                 "x.body_omega", "x.station_twist_vel"}) {
            const Field &field = model.network().field(rate);
            field.write(MatrixXd::Zero(field.size, field.count), x.data());
        }
        auto turn = [&](const Field &pos, const Field &vel, int k, int kite) {
            put(vel, k, spin.col(kite).cross(column(pos, k, x) - base_pos.col(kite)), x);
        };
        for (size_t k = 0; k < points.size(); k++) turn(places.pos, places.vel, points[k], kite[k]);
        for (size_t k = 0; k < bodies.size(); k++) {
            int own = kite[points.size() + k];
            turn(places.body_pos, places.body_vel, bodies[k], own);
            put(places.body_omega, bodies[k], quat_of(x, bodies[k]).conjugate() * spin.col(own), x);
        }
        return x;
    }

    /// `x` moved by a `step` of the coordinates.
    VectorXd moved(VectorXd x, const VectorXd &step) const {
        for (size_t k = 0; k < points.size(); k++)
            put(places.pos, points[k],
                column(places.pos, points[k], x) + step.segment<3>(3 * k), x);
        for (size_t k = 0; k < bodies.size(); k++) {
            int body = bodies[k];
            Quaternion quat = quat_of(x, body);
            Vector3d com = place(x, points.size() + k)
                           + step.segment<3>(3 * (points.size() + k));
            Vector3d half = step.segment<3>(turn_of(k)) / 2;
            Quaternion turned = (quat * Quaternion(1, half.x(), half.y(), half.z())).normalized();
            put(places.body_pos, body, com - turned * arms.col(k), x);
            Vector4d numbers = scalar_first(turned);
            for (int row = 0; row < 4; row++) x[places.body_quat.at(row, body)] = numbers[row];
        }
        for (size_t k = 0; k < scalars.size(); k++) x[scalars[k].place] += step[first_scalar() + k];
        return x;
    }

    /// The force on each coordinate [N], [N m] that is left of what turning with the `spin` takes,
    /// at `x`, which moves so.
    VectorXd force(const VectorXd &x, const Matrix3Xd &spin) {
        model.evaluate(x, p);
        VectorXd rate(x.size());
        for (const Field *field : model.network().fields_of("d.")) {
            const Field &state = model.network().field("x" + field->name.substr(1));
            state.write(model.read(field->name), rate.data());
        }
        VectorXd acceleration = accelerations(x) * rate;
        for (int k = 0; k < n_moves(); k++) {
            Vector3d turning = spin.col(kite[k]);
            acceleration.segment<3>(3 * k) -= turning.cross(turning.cross(arm(x, k)));
        }
        spin_rates = Eigen::Map<Matrix3Xd>(acceleration.data() + turn_of(0), 3, bodies.size());
        return inertia * acceleration;
    }

    struct Tangent {
        SparseMatrix stiffness; ///< minus the derivative of the force to the coordinates
        MatrixXd by_spin;       ///< its derivative to the spin, kite after kite
    };
    /// The derivatives of the force at `x`, where it was last found.
    Tangent tangent(const VectorXd &x, const Matrix3Xd &spin) {
        SparseMatrix to_accelerations = accelerations(x) * model.linearize(x, p).by_state;
        Entries motion, turning;
        MatrixXd spun = MatrixXd::Zero(x.size(), 3 * n_kites());
        MatrixXd circled = MatrixXd::Zero(size(), 3 * n_kites());
        for (int k = 0; k < n_moves(); k++) {
            Matrix3d spinning = cross_matrix(spin.col(kite[k])), circling = spinning * spinning;
            bool rigid = k >= int(points.size());
            int column = rigid ? bodies[k - points.size()] : points[k];
            const Field &pos = rigid ? places.body_pos : places.pos;
            const Field &vel = rigid ? places.body_vel : places.vel;
            add(motion, pos, column, 3 * k, Matrix3d::Identity());
            add(motion, vel, column, 3 * k, spinning);
            add(turning, 3 * k, 3 * k, circling);
            Vector3d arm = this->arm(x, k);
            for (int axis = 0; axis < 3; axis++)
                spun.row(vel.at(axis, column)).segment<3>(3 * kite[k]) =
                    -cross_matrix(arm).row(axis);
            circled.block<3, 3>(3 * k, 3 * kite[k]) =
                cross_matrix(spin.col(kite[k]).cross(arm)) + spinning * cross_matrix(arm);
        }
        for (size_t k = 0; k < bodies.size(); k++) {
            int body = bodies[k], move = 3 * (points.size() + k), turn = turn_of(k);
            int own = kite[points.size() + k];
            Matrix3d spinning = cross_matrix(spin.col(own)), circling = spinning * spinning;
            Quaternion quat = quat_of(x, body);
            Matrix3d rotation = quat.toRotationMatrix();
            Matrix3d by_turn = rotation * cross_matrix(arms.col(k));
            add(motion, places.body_pos, body, turn, by_turn);
            add(motion, places.body_vel, body, turn, spinning * by_turn);
            add(motion, places.body_omega, body, turn,
                cross_matrix(quat.conjugate() * spin.col(own)));
            // the arm of a body's centre turns with it
            Vector3d pull = spin_rates.col(k).cross(arms.col(k));
            add(turning, move, turn, circling * by_turn + rotation * cross_matrix(pull));
            for (int axis = 0; axis < 3; axis++) {
                Vector3d half = Vector3d::Unit(axis) / 2;
                Vector4d change = scalar_first(quat * Quaternion(0, half.x(), half.y(), half.z()));
                for (int row = 0; row < 4; row++)
                    motion.emplace_back(places.body_quat.at(row, body), turn + axis, change[row]);
                spun.row(places.body_omega.at(axis, body)).segment<3>(3 * own) =
                    rotation.col(axis).transpose();
            }
        }
        for (size_t k = 0; k < scalars.size(); k++)
            motion.emplace_back(scalars[k].place, first_scalar() + k, 1);
        SparseMatrix by_step = to_accelerations * sparse(x.size(), size(), motion);
        by_step -= sparse(size(), size(), turning);
        return {-inertia * by_step, inertia * (to_accelerations * spun + circled)};
    }

    /// The angular momentum about its base [kg m^2] of each kite, three rows each, for a unit
    /// rate of each coordinate.
    MatrixXd pose(const VectorXd &x) const {
        MatrixXd rows = MatrixXd::Zero(3 * n_kites(), size());
        for (int k = 0; k < n_moves(); k++)
            rows.block<3, 3>(3 * kite[k], 3 * k) =
                kite_mass[k] * cross_matrix(place(x, k) - base_pos.col(kite[k]));
        for (size_t k = 0; k < bodies.size(); k++)
            rows.block<3, 3>(3 * kite[points.size() + k], turn_of(k)) =
                quat_of(x, bodies[k]).toRotationMatrix()
                * MatrixXd(inertia.block(turn_of(k), turn_of(k), 3, 3));
        return rows;
    }

    /// The mass [kg] of the kite `own`.
    double mass(int own) const {
        double sum = 0;
        for (int k = 0; k < n_moves(); k++) sum += kite[k] == own ? kite_mass[k] : 0;
        return sum;
    }

    /// From its base to the centre of mass of the kite `own` [m].
    Vector3d centre(const VectorXd &x, int own) const {
        Vector3d sum = Vector3d::Zero();
        for (int k = 0; k < n_moves(); k++)
            if (kite[k] == own) sum += kite_mass[k] * (place(x, k) - base_pos.col(own));
        return sum / std::max(mass(own), 1e-300);
    }

    /// Moment about its base [N m] of the `force` on the coordinates of the kite `own`.
    Vector3d moment(const VectorXd &x, const VectorXd &force, int own) const {
        Vector3d sum = Vector3d::Zero();
        for (int k = 0; k < n_moves(); k++)
            if (kite[k] == own)
                sum += (place(x, k) - base_pos.col(own)).cross(force.segment<3>(3 * k));
        for (size_t k = 0; k < bodies.size(); k++)
            if (kite[points.size() + k] == own)
                sum += quat_of(x, bodies[k]) * force.segment<3>(turn_of(k));
        return sum;
    }

    /// The angular velocity [rad/s] of each kite about its base that has its angular momentum
    /// in `x`.
    Matrix3Xd spin(const VectorXd &x) const {
        MatrixXd momentum = pose(x);
        VectorXd rates = VectorXd::Zero(size());
        for (int k = 0; k < n_moves(); k++) {
            bool rigid = k >= int(points.size());
            rates.segment<3>(3 * k) =
                rigid ? column(places.body_vel, bodies[k - points.size()], x)
                      : column(places.vel, points[k], x);
        }
        for (size_t k = 0; k < bodies.size(); k++) {
            Vector3d turning = column(places.body_omega, bodies[k], x);
            rates.segment<3>(turn_of(k)) = turning;
            rates.segment<3>(3 * (points.size() + k)) +=
                quat_of(x, bodies[k]) * turning.cross(arms.col(k));
        }
        VectorXd spins = turned_inertia(momentum).ldlt().solve(momentum * rates);
        return spins.reshaped(3, n_kites());
    }

    /// The moments of inertia about their bases [kg m^2] of the kites, whose momentum the `pose`
    /// gives, in the blocks of the diagonal.
    MatrixXd turned_inertia(const MatrixXd &pose) const {
        Eigen::SimplicialLDLT<SparseMatrix> weights(inertia);
        return pose * weights.solve(pose.transpose());
    }

    /// The largest force or moment on one of the coordinates.
    double largest(const VectorXd &force) const {
        double most = 0;
        for (int k = 0; k < first_scalar(); k += 3)
            most = std::max(most, force.segment<3>(k).norm());
        for (int k = first_scalar(); k < size(); k++) most = std::max(most, std::abs(force[k]));
        return most;
    }

    /// The weight of the kite, the air's load on it and the external loads [N], [N m], where the
    /// model was evaluated.
    double load() {
        double sum = model.read("p.g")(0, 0) * kite_mass.sum();
        if (!model.system().wings.empty())
            sum += model.read("aero_force_b").colwise().norm().sum();
        for (const char *field : {"p.external_force", "p.body_external_force",
                                  "p.body_external_force_b", "p.body_external_moment_b"})
            sum += model.read(field).colwise().norm().sum();
        return sum;
    }

    /// Add the `force` on the kite's coordinates to the external loads in `parameters`.
    void push(const VectorXd &x, const VectorXd &force, VectorXd &parameters) const {
        auto add_to = [&](const char *name, int k, const Vector3d &load) {
            const Field &field = model.network().field(name);
            for (int axis = 0; axis < 3; axis++)
                parameters[field.at(axis, k) - model.n_states()] += load[axis];
        };
        for (size_t k = 0; k < points.size(); k++)
            if (kite_mass[k] > 0) add_to("p.external_force", named[k], force.segment<3>(3 * k));
        for (size_t k = 0; k < bodies.size(); k++) {
            add_to("p.body_external_force", bodies[k],
                   force.segment<3>(3 * (points.size() + k)));
            add_to("p.body_external_moment_b", bodies[k], force.segment<3>(turn_of(k)));
        }
    }

    SparseMatrix inertia; ///< of the coordinates [kg], [kg m^2]
    VectorXd kite_mass;   ///< [kg] of each point and body that belongs to the kite, else 0

private:
    /// The state's fields the coordinates move.
    struct Places {
        const Field &pos, &vel, &body_pos, &body_quat, &body_vel, &body_omega;
    };
    struct Scalar {
        int place, rate; ///< in the state
        double inertia;
    };

    void find_places(bool leaves_tethers) {
        MatrixXd held = model.read("p.fix_static");
        const Indices &free = model.free_points();
        for (size_t k = 0; k < free.size(); k++)
            if (held(0, free[k]) == 0) points.push_back(k), named.push_back(free[k]);
        MatrixXd body_held = model.read("p.body_fix_static");
        const std::vector<Body> &all = model.system().bodies;
        for (size_t k = 0; k < all.size(); k++)
            if (!all[k].fixed && body_held(0, k) == 0) bodies.push_back(k);
        std::vector<int> flies_with = kites_of(model.system());
        if (n_kites() == 1) std::ranges::fill(flies_with, 0);
        kite = pick(flies_with, named);
        for (int body : bodies) kite.push_back(flies_with[model.system().points.size() + body]);
        if (leaves_tethers)
            for (const Tether &tether : model.system().tethers)
                for (int k : tether.segments)
                    for (int point : {model.system().segments[k].src,
                                      model.system().segments[k].dst})
                        on_tether.insert(point);
        const KiteNetwork &net = model.network();
        MatrixXd braked = model.read("p.pulley_brake"), length = model.read("p.pulley_length");
        MatrixXd density = model.read("p.density"), diameter = model.read("p.diameter");
        for (size_t k = 0; k < model.system().pulleys.size(); k++) {
            int rope = model.system().pulleys[k].first.front();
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
        Entries entries;
        kite_mass = VectorXd::Zero(n_moves());
        MatrixXd mass = model.read("mass"), air = model.read("p.apparent_mass");
        for (size_t k = 0; k < points.size(); k++) {
            double moving = mass(0, named[k]) + air(0, named[k]);
            add(entries, 3 * k, 3 * k, moving * Matrix3d::Identity());
            if (!on_tether.contains(named[k])) kite_mass[k] = moving;
        }
        arms.resize(3, bodies.size());
        if (!bodies.empty()) weigh_bodies(entries);
        int n = first_scalar() + scalars.size();
        for (size_t k = 0; k < scalars.size(); k++)
            entries.emplace_back(first_scalar() + k, first_scalar() + k, scalars[k].inertia);
        inertia = sparse(n, n, entries);
    }

    void weigh_bodies(Entries &entries) {
        MatrixXd weight = model.read("body_mass"), arm = model.read("com_offset");
        MatrixXd own = model.read("p.body_apparent_mass");
        MatrixXd carried = model.read("carried_apparent_mass");
        MatrixXd tensor = model.read("body_inertia");
        for (size_t k = 0; k < bodies.size(); k++) {
            int body = bodies[k], move = points.size() + k;
            kite_mass[move] = weight(0, body) + own(0, body) + carried(0, body);
            add(entries, 3 * move, 3 * move, kite_mass[move] * Matrix3d::Identity());
            arms.col(k) = arm.col(body);
            Symmetric i = tensor.col(body);
            add(entries, turn_of(k), turn_of(k),
                Matrix3d{{i[0], i[3], i[4]}, {i[3], i[1], i[5]}, {i[4], i[5], i[2]}});
        }
    }

    static Vector3d column(const Field &field, int k, const VectorXd &x) {
        return {x[field.at(0, k)], x[field.at(1, k)], x[field.at(2, k)]};
    }
    static void put(const Field &field, int k, const Vector3d &vector, VectorXd &x) {
        for (int axis = 0; axis < 3; axis++) x[field.at(axis, k)] = vector[axis];
    }
    static void add(Entries &entries, int row, int column, const Matrix3d &block) {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) entries.emplace_back(row + i, column + j, block(i, j));
    }
    static void add(Entries &entries, const Field &field, int k, int column,
                    const Matrix3d &block) {
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                entries.emplace_back(field.at(i, k), column + j, block(i, j));
    }
    Quaternion quat_of(const VectorXd &x, int body) const {
        const Field &quat = places.body_quat;
        return Quaternion(x[quat.at(0, body)], x[quat.at(1, body)], x[quat.at(2, body)],
                          x[quat.at(3, body)]);
    }
    /// Where the free point, or after those the body's origin, `k` is.
    Vector3d origin(const VectorXd &x, int k) const {
        if (k < int(points.size())) return column(places.pos, points[k], x);
        return column(places.body_pos, bodies[k - points.size()], x);
    }
    /// From the base of its kite to there.
    Vector3d arm(const VectorXd &x, int k) const { return origin(x, k) - base_pos.col(kite[k]); }
    /// The same with the body's centre of mass.
    Vector3d place(const VectorXd &x, int k) const {
        int body = k - points.size();
        if (body < 0) return origin(x, k);
        return origin(x, k) + quat_of(x, bodies[body]) * arms.col(body);
    }

    /// What takes the rate of the state `x` to the coordinates' accelerations, those of the
    /// bodies' centres of mass without what their spin gives.
    SparseMatrix accelerations(const VectorXd &x) const {
        Entries entries;
        auto take = [&](int row, const Field &field, int k, const Matrix3d &block) {
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    entries.emplace_back(row + i, field.at(j, k), block(i, j));
        };
        for (size_t k = 0; k < points.size(); k++)
            take(3 * k, places.vel, points[k], Matrix3d::Identity());
        for (size_t k = 0; k < bodies.size(); k++) {
            int move = 3 * (points.size() + k);
            take(move, places.body_vel, bodies[k], Matrix3d::Identity());
            take(move, places.body_omega, bodies[k],
                 -quat_of(x, bodies[k]).toRotationMatrix() * cross_matrix(arms.col(k)));
            take(turn_of(k), places.body_omega, bodies[k], Matrix3d::Identity());
        }
        for (size_t k = 0; k < scalars.size(); k++)
            entries.emplace_back(first_scalar() + k, scalars[k].rate, 1);
        return sparse(size(), x.size(), entries);
    }

    Model &model;
    const VectorXd &p;
    Places places{model.network().field("x.pos"),       model.network().field("x.vel"),
                  model.network().field("x.body_pos"),  model.network().field("x.body_quat"),
                  model.network().field("x.body_vel"),  model.network().field("x.body_omega")};
    Matrix3Xd base_pos;    ///< of each kite
    Indices points, named; ///< the free points that move, among the free and among all points
    Indices bodies;        ///< those that move
    Indices kite;          ///< of each point and body that moves
    std::set<int> on_tether;
    std::vector<Scalar> scalars;
    Matrix3Xd arms;       ///< from the bodies' origins to their centres of mass [m], body frame
    Matrix3Xd spin_rates; ///< of the bodies [rad/s^2], body frame, where the force was last found
};

/// Three unit vectors, the first along the `arm` from the base to the kite.
Matrix3d tether_axes(const Vector3d &arm) {
    Matrix3d axes;
    axes << arm.normalized(), arm.unitOrthogonal(), arm.normalized().cross(arm.unitOrthogonal());
    return axes;
}

/// The search for a state in balance by Newton's method, damped by a multiple of the inertia.
class Search {
public:
    Search(Structure &structure, const VectorXd &x, const EquilibriumSettings &settings)
        : structure(structure), settings(settings) {
        Matrix3Xd spin = Matrix3Xd::Zero(3, structure.n_kites());
        if (settings.flying) spin = kept_turning(x, structure.spin(x));
        here = at(x, spin);
        if (holds()) kept = structure.pose(here.x);
    }

    struct Place {
        VectorXd x;
        Matrix3Xd spin;
        VectorXd force; ///< on the coordinates
        MatrixXd pose;
        VectorXd turning; ///< [rad/s^2] of each kite as one piece
        double left; ///< the largest load out of balance [N], [N m]
    };

    /// Take the steps of the search; whether it ends in balance.
    bool run() {
        for (;; iterations++) {
            double tolerance = settings.rtol * structure.load();
            if (here.left <= tolerance) return true;
            if (iterations == settings.max_iterations || !step()) return false;
        }
    }

    /// Find the loads where the search stands anew, as after a change of the wing's circulation.
    void look_again() { here = at(here.x, here.spin); }

    Place here;
    int iterations = 0;

private:
    bool holds() const { return !settings.bases.empty(); }

    /// The `spin` with the part of each kite's about its tether at the turn rate asked for.
    Matrix3Xd kept_turning(const VectorXd &x, Matrix3Xd spin) const {
        for (int k = 0; k < structure.n_kites(); k++) {
            Vector3d radial = structure.centre(x, k).normalized();
            spin.col(k) += (settings.turn_rate - spin.col(k).dot(radial)) * radial;
        }
        return spin;
    }

    Place at(const VectorXd &x, const Matrix3Xd &spin) const {
        Place place{structure.in_motion(x, spin), spin, {}, {}, {}, 0};
        place.force = structure.force(place.x, spin);
        if (!holds()) {
            place.left = structure.largest(place.force);
            return place;
        }
        place.pose = structure.pose(place.x);
        const MatrixXd &pose = place.pose;
        place.turning = (pose * pose.transpose())
                            .completeOrthogonalDecomposition()
                            .solve(pose * place.force);
        place.left = structure.largest(place.force - pose.transpose() * place.turning);
        for (int k = 0; settings.flying && k < structure.n_kites(); k++) {
            Vector3d centre = structure.centre(place.x, k), radial = centre.normalized();
            Vector3d turning = place.turning.segment<3>(3 * k);
            Vector3d driven = turning - turning.dot(radial) * radial;
            place.left = std::max(place.left, structure.mass(k) * driven.cross(centre).norm());
        }
        return place;
    }

    /// `at` a `share` of a step from `here`, or none where the wing's flow has no solution.
    std::optional<Place> try_at(double share) const {
        try {
            VectorXd x = structure.moved(here.x, share * move);
            Matrix3Xd spin = here.spin + share * spin_change;
            return at(x, settings.flying ? kept_turning(x, spin) : spin);
        } catch (const std::runtime_error &) {
            return {};
        }
    }

    /// Go on from `here` to where as much less is out of balance as half the step taken promises,
    /// or the force has done work, with more damping while there is no such place.
    bool step() {
        constexpr int MAX_TRIES = 30;
        Structure::Tangent tangent = structure.tangent(here.x, here.spin);
        if (!tangent.stiffness.coeffs().allFinite())
            throw std::domain_error("the loads have no finite derivatives in the state the search "
                                    "is at, as those of a wing in no airflow");
        double smallest = 1e-6 * (tangent.stiffness.diagonal().array().abs()
                                  / structure.inertia.diagonal().array()).maxCoeff();
        for (int k = 0; k < MAX_TRIES; k++, damping = std::max(10 * damping, smallest)) {
            if (!solve(tangent)) continue;
            std::optional<Place> next = try_at(1);
            double share = 1, work = here.force.dot(move);
            if (!next || next->left > (1 - taken / 2) * here.left) {
                if (!(work > 0)) continue;
                share = line_search(work, next);
                if (!next) continue;
            }
            here = std::move(*next);
            if (share == 1) damping /= 2;
            if (share < 0.25) damping = std::max(4 * damping, smallest);
            return true;
        }
        return false;
    }

    /// Find the step that balances the forces of the `tangent`, the pose held, cut to its limits.
    ///
    /// Holding the pose takes a turn of the whole. A flying kite may only turn about its tether,
    /// and the spin across that is unknown instead.
    bool solve(const Structure::Tangent &tangent) {
        constexpr double GIVE = 1e-12; ///< [s^2] a turn that no inertia resists, as a point's own
        int n = structure.size(), n_kites = holds() ? structure.n_kites() : 0, n_held = 3 * n_kites;
        MatrixXd rows(n_held, n), held(n, n_held);
        std::vector<Matrix3d> axes;
        Entries entries;
        for (int k = 0; k < n_kites; k++) {
            axes.push_back(tether_axes(structure.centre(here.x, k)));
            rows.middleRows<3>(3 * k) = axes[k].transpose() * structure.of_kite(kept, k);
            held.middleCols<3>(3 * k) = structure.of_kite(here.pose, k).transpose() * axes[k];
            double give = GIVE * rows.middleRows<3>(3 * k).squaredNorm() / structure.mass(k);
            if (settings.flying)
                held.middleCols<2>(3 * k + 1) =
                    std::sqrt(damping) * held.middleCols<2>(3 * k + 1)
                    - tangent.by_spin.middleCols<3>(3 * k) * axes[k].rightCols(2);
            for (int axis = 0; axis < (settings.flying ? 1 : 3); axis++)
                entries.emplace_back(n + 3 * k + axis, n + 3 * k + axis, -give);
        }
        auto add = [&](const SparseMatrix &block, double factor) {
            for (int k = 0; k < block.outerSize(); k++)
                for (SparseMatrix::InnerIterator entry(block, k); entry; ++entry)
                    entries.emplace_back(entry.row(), entry.col(), factor * entry.value());
        };
        add(tangent.stiffness, 1);
        add(structure.inertia, damping);
        for (int row = 0; row < n; row++)
            for (int k = 0; k < n_held; k++) {
                if (held(row, k) != 0) entries.emplace_back(row, n + k, held(row, k));
                if (rows(k, row) != 0) entries.emplace_back(n + k, row, rows(k, row));
            }
        Eigen::SparseLU<SparseMatrix> factors(sparse(n + n_held, n + n_held, entries));
        if (factors.info() != Eigen::Success) return false;
        VectorXd right = VectorXd::Zero(n + n_held);
        right.head(n) = here.force;
        VectorXd found = factors.solve(right);
        if (!found.allFinite()) return false;
        move = found.head(n);
        spin_change.setZero(3, structure.n_kites());
        for (int k = 0; settings.flying && k < n_kites; k++)
            spin_change.col(k) = axes[k].rightCols(2) * found.segment<2>(n + 3 * k + 1);
        taken = limit();
        return true;
    }

    /// Cut the step to its limits; the share of it that is left.
    double limit() {
        double furthest = 0, most_turned = 0;
        for (int k = 0; k < structure.first_scalar(); k += 3) {
            double &most = k < 3 * structure.n_moves() ? furthest : most_turned;
            most = std::max(most, move.segment<3>(k).norm());
        }
        double share = std::min({1.0, settings.move_limit / furthest,
                                 settings.turn_limit / most_turned});
        for (int k = 0; settings.flying && k < structure.n_kites(); k++) {
            double slowest = 1 / structure.centre(here.x, k).norm(); // 1 m/s
            share = std::min(share,
                             settings.speed_limit * std::max(here.spin.col(k).norm(), slowest)
                                 / spin_change.col(k).norm());
        }
        move *= share, spin_change *= share;
        return share;
    }

    /// The share of the step to take and in `next` the place there, that of the whole step to
    /// begin with: all of it while the force still does work at its end, else about where that
    /// work has halved from `work`.
    double line_search(double work, std::optional<Place> &next) const {
        constexpr int MAX_TRIES = 8;
        auto work_at = [&](const std::optional<Place> &place) {
            return place ? place->force.dot(move) : NAN;
        };
        double low = 0, work_low = work, high = 1, share = 1, work_high = work_at(next);
        if (work_high >= 0) return 1;
        for (int k = 0; k < MAX_TRIES; k++) {
            share = std::isnan(work_high)
                        ? (low + high) / 2
                        : low + (high - low) * work_low / (work_low - work_high);
            next = try_at(share);
            double left = work_at(next);
            if (std::abs(left) <= 0.5 * work) break;
            if (left > 0)
                low = share, work_low = left;
            else
                high = share, work_high = left;
        }
        return share;
    }

    Structure &structure;
    const EquilibriumSettings &settings;
    MatrixXd kept;      ///< the pose where the search began, which no step turns the kite from
    double damping = 0; ///< [1/s^2]
    VectorXd move;
    Matrix3Xd spin_change;
    double taken = 1; ///< the share of Newton's step that its limits leave
};

int field_place(const Model &model, const char *field, int number, int column) {
    return model.network().field(field).at(number, column) - model.n_states();
}

/// `p` with `value` in every number of the `fields`.
VectorXd with(const Model &model, VectorXd p, std::initializer_list<const char *> fields,
              double value) {
    for (const char *name : fields) {
        const Field &field = model.network().field(name);
        for (int column = 0; column < field.count; column++)
            for (int number = 0; number < field.size; number++)
                p[field_place(model, name, number, column)] = value;
    }
    return p;
}

void refuse_what_moves(Model &model, const EquilibriumSettings &settings) {
    MatrixXd brakes = model.read("p.winch_brake");
    for (int k = 0; k < brakes.cols(); k++)
        if (brakes(0, k) == 0)
            throw std::invalid_argument("the winch " + model.system().winches[k].name
                                        + " is free to reel: brake it to hold the kite's pose");
    if (settings.flying
        && (model.read("p.fix_sphere").any() || model.read("p.body_fix_sphere").any()))
        throw std::invalid_argument("what is held on its sphere cannot fly");
}

/// Move the states of the laws in `x` to where their rates are zero, all else as it is, and
/// return how far they went, as a share of their size or of one.
double settle_law_states(Model &model, VectorXd &x, const VectorXd &p) {
    constexpr int MAX_STEPS = 20;
    constexpr double TOLERANCE = 1e-12;
    std::vector<std::string> rates;
    Indices places;
    for (const std::string &name : model.network().law_states) {
        rates.push_back("d." + name);
        const Field &field = model.network().field("x." + name);
        for (int column = 0; column < field.count; column++)
            for (int number = 0; number < field.size; number++)
                places.push_back(field.at(number, column));
    }
    if (places.empty()) return 0;
    VectorXd start = x(places);
    for (int k = 0; k < MAX_STEPS; k++) {
        MatrixXd by_state = MatrixXd(model.linearize(x, p, rates).by_state)(Eigen::all, places);
        VectorXd rate(places.size());
        for (int first = 0; const std::string &name : rates) {
            MatrixXd values = model.read(name);
            rate.segment(first, values.size()) = values.reshaped();
            first += values.size();
        }
        VectorXd step = by_state.colPivHouseholderQr().solve(-rate);
        x(places) += step;
        if (step.norm() <= TOLERANCE * std::max(1.0, x(places).norm())) break;
    }
    return (x(places) - start).norm() / std::max(1.0, start.norm());
}

} // namespace

Equilibrium find_equilibrium(Model &model, const VectorXd &x, const VectorXd &p,
                             const EquilibriumSettings &settings) {
    bool holds = !settings.bases.empty();
    if (settings.flying && !holds)
        throw std::invalid_argument("a flying kite needs its pose held");
    if (settings.turn_rate != 0 && !settings.flying)
        throw std::invalid_argument("only a flying kite has a turn rate");
    size_t n_wings = model.system().wings.size();
    if (holds && settings.bases.size() != std::max<size_t>(n_wings, 1))
        throw std::invalid_argument("a pose is held about a point for each wing");
    model.check(x, p);
    Indices lagging = indices_where(model.system().wings, [](const Wing &wing) {
        return wing.panels() && wing.wagner;
    });
    bool lags = !lagging.empty();
    VectorXd calm = with(model, p, {"p.damping_w", "p.body_damping_w"}, 0);
    if (lags) calm = with(model, calm, {"p.wing_wagner_gains"}, 0);
    struct Branched {
        Model &model;
        Branched(Model &model, std::optional<Branch> branch) : model(model) {
            model.solve_from(branch);
        }
        ~Branched() { model.solve_from_last(); }
    } branched(model, settings.branch);

    Structure structure(model, x, calm, settings.bases);
    if (holds) refuse_what_moves(model, settings);
    for (int k = 0; holds && k < structure.n_kites(); k++)
        if (structure.mass(k) == 0)
            throw std::invalid_argument(
                "there is nothing but tethers, no kite whose pose to hold");
    Search search(structure, x, settings);
    model.solve_from_last();
    bool converged = search.run();
    if (converged && settings.branch) {
        model.solve_from(settings.branch);
        search.look_again();
        model.solve_from_last();
        converged = search.run();
    }
    constexpr int MAX_ROUNDS = 10;
    for (int round = 0; converged && !model.network().law_states.empty(); round++) {
        // the pose is found for the states of the laws as they are, and they for the pose
        if (settle_law_states(model, search.here.x, p) <= settings.rtol) break;
        search.look_again();
        converged = round < MAX_ROUNDS && search.run();
    }
    Search::Place &found = search.here;
    model.evaluate(found.x, p);
    if (lags)
        model.network().field("x.wake_lag").write(model.read("steady_lag")(Eigen::all, lagging),
                                                  found.x.data());
    Equilibrium balance{found.x, converged, search.iterations, found.left, {}};
    for (int k = 0; k < structure.n_kites(); k++) {
        Vector3d centre = structure.centre(found.x, k);
        Vector3d moment = structure.moment(found.x, found.force, k);
        double sideslip = NAN;
        if (settings.flying && n_wings)
            // the heading is that of the axis from the leading to the trailing edge
            sideslip = std::remainder(
                model.read("course")(0, k) - model.read("heading")(0, k) - M_PI, 2 * M_PI);
        balance.kites.push_back({moment, found.spin.col(k).cross(centre),
                                 holds ? -moment.dot(centre.normalized()) : 0, sideslip});
    }
    balance.kites.resize(std::max<size_t>(n_wings, 1), balance.kites.back());
    return balance;
}

VectorXd steer(Model &model, const VectorXd &x, VectorXd p, const Indices &bases, int kite,
               double moment) {
    Structure structure(model, x, p, bases);
    Vector3d radial = structure.centre(x, kite).normalized();
    MatrixXd pose = structure.pose(x);
    Matrix3d turned = structure.turned_inertia(pose).block<3, 3>(3 * kite, 3 * kite);
    structure.push(x, structure.of_kite(pose, kite).transpose() * radial
                          * (moment / radial.dot(turned * radial)), p);
    return p;
}

VectorXd find_steady_state(Model &model, const VectorXd &x, const VectorXd &p, double duration,
                           double dt) {
    if (!(dt > 0) || !(duration >= 0))
        throw std::invalid_argument("a steady state needs a positive step and duration");
    VectorXd held = with(model, p, {"p.winch_brake"}, 1);
    for (const Wing &wing : model.system().wings)
        if (wing.body >= 0) held[field_place(model, "p.body_fix_sphere", 0, wing.body)] = 1;
    Model flying = model;
    flying.run_settings.aero_interval = 1;
    flying.settle_all_modes();
    flying.start(x);
    VectorXd state = x;
    for (int k = 0; k < std::lround(duration / dt); k++) state = flying.step(held, dt);
    return state;
}

} // namespace symawe
