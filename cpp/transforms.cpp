#include "transforms.hpp"

#include <cmath>
#include <set>
#include <stdexcept>

#include "network.hpp"
#include "schema.hpp"
#include "wing.h"

namespace symawe {

using namespace vsm;
namespace {

constexpr double MIN_ARM = 1e-6; ///< [m] of the object from its base

template <typename Component>
std::map<std::string, int> index_of(const std::vector<Component> &list) {
    std::map<std::string, int> index;
    for (const Component &one : list) index.emplace(one.name, index.size());
    return index;
}

Vector3d mean(const WeightedPoints &points, const std::vector<Vector3d> &of) {
    Vector3d sum = Vector3d::Zero();
    for (auto [point, weight] : points) sum += weight * of[point];
    return sum;
}

/// A turn of a system in some pose.
class Turn {
public:
    Turn(Pose &pose, const KiteSystem &system, const std::vector<Transform> &all,
         const Transform &transform)
        : pose(pose), system(system), all(all), transform(transform) {}

    Vector3d base() const {
        if (transform.base_transform < 0) return pose.pos[transform.base_point];
        return object_of(all[transform.base_transform]);
    }

    /// From the base towards where the object goes.
    Vector3d radial() const {
        auto [elevation, azimuth] = std::pair(transform.elevation, transform.azimuth);
        return {std::cos(elevation) * std::cos(azimuth),
                std::cos(elevation) * std::sin(azimuth), std::sin(elevation)};
    }

    /// Carry what turns along with the base, which moved from where it was in `before`.
    void carry(Pose &before) {
        Vector3d moved = base() - Turn(before, system, all, transform).base();
        for (int k : transform.points) pose.pos[k] = before.pos[k] + moved;
        for (int k : transform.bodies) pose.body_pos[k] = before.body_pos[k] + moved;
    }

    void turn() {
        Vector3d about = base();
        Quaternion turned = rotation();
        for (int k : transform.points) {
            pose.pos[k] = about + turned * (pose.pos[k] - about);
            pose.vel[k] = turned * pose.vel[k];
        }
        for (int k : transform.bodies) {
            pose.body_pos[k] = about + turned * (pose.body_pos[k] - about);
            pose.body_vel[k] = turned * pose.body_vel[k];
            pose.body_quat[k] = (turned * pose.body_quat[k]).normalized();
            pose.body_spin[k] = turned * pose.body_spin[k];
        }
    }

    void spin() {
        double azimuth = transform.azimuth;
        Vector3d about = base();
        Vector3d spin = transform.elevation_vel * Vector3d(std::sin(azimuth), -std::cos(azimuth), 0)
                        + transform.azimuth_vel * Vector3d::UnitZ()
                        + transform.turn_rate * radial();
        for (int k : transform.points) pose.vel[k] = spin.cross(pose.pos[k] - about);
        for (int k : transform.bodies) {
            pose.body_vel[k] = spin.cross(pose.body_pos[k] - about);
            pose.body_spin[k] = spin;
        }
    }

    /// From the base to the object.
    Vector3d arm() const { return object_of(transform) - base(); }

private:
    Vector3d object_of(const Transform &one) const {
        if (!one.object.empty()) return mean(one.object, pose.pos);
        return pose.body_pos[one.body]
               + pose.body_quat[one.body] * system.bodies[one.body].com_offset;
    }

    /// The smallest rotation of the object onto the radial, then the one about the radial that
    /// gives the nose its heading.
    Quaternion rotation() const {
        Vector3d arm = this->arm(), towards = radial();
        if (arm.norm() < MIN_ARM)
            throw std::invalid_argument("transform " + transform.name + ": what it turns is at "
                                        "its base, so it has no elevation or azimuth");
        Quaternion onto = Quaternion::FromTwoVectors(arm, towards);
        if (!transform.heads) return onto;
        double heading = evaluate(kernel_heading, {onto * nose(), towards})(0, 0);
        return Quaternion(Eigen::AngleAxisd(transform.heading - heading, towards)) * onto;
    }

    Vector3d nose() const {
        if (transform.body >= 0) return pose.body_quat[transform.body] * Vector3d::UnitX();
        return fitted_axes(system.wings[transform.wing], pose.pos).col(0);
    }

    Pose &pose;
    const KiteSystem &system;
    const std::vector<Transform> &all;
    const Transform &transform;
};

/// Reads the transforms of one system.
class TransformReader {
public:
    explicit TransformReader(const KiteSystem &system)
        : system(system), points(index_of(system.points)), bodies(index_of(system.bodies)) {}

    std::vector<Transform> read(const Value &list) {
        std::vector<Transform> transforms;
        for (const Value &row : list.items()) {
            transforms.push_back(read_one(row));
            names.emplace(transforms.back().name, names.size());
        }
        return transforms;
    }

private:
    static double radians(const Value &degrees) { return degrees.number() * M_PI / 180; }
    static double rate(const Value &degrees) { return degrees.number(0) * M_PI / 180; }

    Transform read_one(const Value &row) const {
        Transform transform{.name = row["name"].given() ? row["name"].text()
                                                        : std::to_string(names.size()),
                            .elevation = radians(row["elevation"]),
                            .azimuth = radians(row["azimuth"]),
                            .heading = 0,
                            .elevation_vel = rate(row["elevation_vel"]),
                            .azimuth_vel = rate(row["azimuth_vel"]),
                            .turn_rate = rate(row["turn_rate"])};
        read_object(row, transform);
        if (transform.heads) transform.heading = radians(row["heading"]);
        read_base(row, transform);
        read_members(row, transform);
        return transform;
    }

    void read_object(const Value &row, Transform &transform) const {
        Value body = row["body"], rot_point = row["rot_point"];
        auto named = std::ranges::find(system.wings, body.given() ? body.text() : "", &Wing::name);
        if (!body.given() && !system.wings.empty()) named = system.wings.begin();
        bool of_wing = named != system.wings.end();
        if (of_wing) transform.wing = named - system.wings.begin();
        if (body.given() && !of_wing) transform.body = find(bodies, body);
        if (of_wing && !rot_point.given()) transform.body = named->body;
        if (rot_point.given())
            transform.object = {{find(points, rot_point), 1.0}};
        else if (of_wing)
            transform.object = named->origin; // none for a rigid wing, its body
        else if (!body.given())
            row.refuse("must give the rot_point or the body it turns");
        transform.heads = body.given() || (of_wing && !rot_point.given());
    }

    void read_base(const Value &row, Transform &transform) const {
        if (row["base_transform"].given()) {
            transform.base_transform = find(names, row["base_transform"]);
            if (row["base_point"].given() || row["base_pos"].given())
                row.refuse("has a base_point or base_pos besides its base_transform");
            return;
        }
        if (row["base_point"].given())
            transform.base_point = find(points, row["base_point"]);
        else if (!system.wings.empty() && system.wings[transform.wing].base_point >= 0)
            transform.base_point = system.wings[transform.wing].base_point;
        else
            row.refuse("must give the base_point it turns about");
        if (!row["base_pos"].given()) return;
        std::vector<double> at = row["base_pos"].numbers();
        if (at.size() != 3) row["base_pos"].refuse("must have 3 numbers");
        transform.base_pos = Vector3d(at[0], at[1], at[2]);
    }

    void read_members(const Value &row, Transform &transform) const {
        bool all = !row["points"].given() && !row["bodies"].given();
        if (all) {
            for (size_t k = 0; k < system.points.size(); k++)
                if (!system.points[k].fixed) transform.points.push_back(k);
            transform.bodies = range(system.bodies.size());
            return;
        }
        std::set<int> turned;
        if (row["bodies"].given())
            for (const Value &name : row["bodies"].items()) turned.insert(find(bodies, name));
        std::set<int> members;
        if (row["points"].given())
            for (const Value &name : row["points"].items()) members.insert(find(points, name));
        for (size_t k = 0; k < system.points.size(); k++)
            if (turned.contains(system.points[k].body)) members.insert(k);
        transform.points.assign(members.begin(), members.end());
        transform.bodies.assign(turned.begin(), turned.end());
    }

    const KiteSystem &system;
    std::map<std::string, int> points, bodies, names;
};

} // namespace

Eigen::Matrix3d fitted_axes(const Wing &wing, const std::vector<Vector3d> &pos) {
    std::vector<MatrixXd> references;
    for (const WeightedPoints *group : {&wing.z_from, &wing.z_to, &wing.y_from, &wing.y_to})
        references.push_back(mean(*group, pos));
    return evaluate(kernel_placed_wing, references).reshaped(3, 3);
}

Quaternion frame_quaternion(const Vector3d &x_dir, const Vector3d &ref, bool ref_is_y) {
    Vector3d x = x_dir.normalized(), square = ref - ref.dot(x) * x;
    if (!(x_dir.norm() > 0) || !(square.norm() > 1e-12 * ref.norm()))
        throw std::invalid_argument("a frame needs an x axis and a reference that is not "
                                    "along it");
    square.normalize();
    Eigen::Matrix3d axes;
    if (ref_is_y)
        axes << x, square, x.cross(square);
    else
        axes << x, square.cross(x), square;
    return Quaternion(axes);
}

Pose::Pose(const KiteSystem &system)
    : pos(column(system.points, &Point::pos)), vel(column(system.points, &Point::vel)),
      body_pos(column(system.bodies, &Body::pos)), body_vel(column(system.bodies, &Body::vel)) {
    for (const Body &body : system.bodies) {
        body_quat.push_back(quaternion_of(body.quat));
        body_spin.push_back(body_quat.back() * body.omega_b);
    }
}

std::vector<Transform> read_transforms(std::string_view text, const KiteSystem &system) {
    Document document(text, "the transforms");
    return TransformReader(system).read(document["transforms"]);
}

void place(KiteSystem &system, const std::vector<Transform> &transforms) {
    Pose pose(system), before = pose;
    for (const Transform &transform : transforms) {
        if (transform.base_pos) pose.pos[transform.base_point] = *transform.base_pos;
        Turn turn(pose, system, transforms, transform);
        turn.carry(before);
        turn.turn();
    }
    for (size_t k = 0; k < system.points.size(); k++) {
        system.points[k].pos = pose.pos[k];
        system.points[k].vel = pose.vel[k];
    }
    for (size_t k = 0; k < system.bodies.size(); k++) {
        system.bodies[k].pos = pose.body_pos[k];
        system.bodies[k].vel = pose.body_vel[k];
        system.bodies[k].omega_b = pose.body_quat[k].conjugate() * pose.body_spin[k];
        system.bodies[k].quat = scalar_first(pose.body_quat[k]);
    }
}

void raise(KiteSystem &system, double elevation) {
    int base = system.wings.empty() ? -1 : system.wings[0].base_point;
    if (base < 0 && !system.winches.empty()) base = system.winches[0].point;
    if (base < 0)
        throw std::invalid_argument("an initial elevation needs a winch or a fixed point that "
                                    "the wing's lines lead to, from where it is seen");
    Transform transform{.name = "elevation",
                        .elevation = elevation,
                        .base_point = base,
                        .heads = false,
                        .bodies = range(system.bodies.size())};
    if (!system.wings.empty()) {
        transform.object = system.wings[0].origin; // none for a rigid wing, its body
        transform.body = system.wings[0].body;
    } else {
        const Tether &tether = system.tethers[system.winches[0].tethers[0]];
        transform.object = {{tether.start == base ? tether.end : tether.start, 1.0}};
    }
    for (size_t k = 0; k < system.points.size(); k++)
        if (!system.points[k].fixed) transform.points.push_back(k);
    Pose pose(system);
    Vector3d arm = Turn(pose, system, {}, transform).arm();
    transform.azimuth = std::atan2(arm.y(), arm.x());
    place(system, {transform});
}

void reposition(Pose &pose, const KiteSystem &system, const std::vector<Transform> &transforms) {
    for (const Transform &transform : transforms) Turn(pose, system, transforms, transform).turn();
}

void set_velocities(Pose &pose, const KiteSystem &system,
                    const std::vector<Transform> &transforms) {
    for (const Transform &transform : transforms) Turn(pose, system, transforms, transform).spin();
}

} // namespace symawe
