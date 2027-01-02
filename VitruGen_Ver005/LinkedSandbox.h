#pragma once

#include "LinkedParticleAsset.h"
#include "particleRotation.cuh"
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace vitru {

// Compound contacts in grid units. With the upright gyro, FRAME_Z50 can
// shorten each leg against the floor. Spring calculations use SI units.
struct LinkedSandbox {
    using V = glm::dvec3;
    using M = glm::dmat3;
    using Q = glm::dquat;
    static constexpr double step = 1.0 / 480.0;
    static constexpr double metersPerUnit = 100.0;
    struct Gravity { const char* name; double acceleration; };
    static constexpr std::array<Gravity, 4> presets{{
        { "EARTH-G", 9.80665 }, { "MOON-G", 1.62 }, { "MARS-G", 3.71 }, { "ZERO-G", 0.0 }
    }};
    int preset = 0;
    const Gravity& gravity() const { return presets[preset]; }
    static constexpr double skin = 1.e-6;

    struct Part {
        V offset, axes;
        Q rotation;
        CollisionKind3D kind;
        double radius;

        // Same support points as particleContact.cuh::wallArm, in local space.
        V support(V n) const {
            if (kind == CollisionKind3D::Sphere) return radius * n;
            if (kind == CollisionKind3D::Capsule) {
                const double half = radius - axes.x;
                const double end = std::abs(n.y * half) <= 1.e-6 * radius ?
                    0.0 : std::copysign(half, n.y);
                return axes.x * n + V(0, end, 0);
            }
            return axes * axes * n / glm::length(axes * n);
        }
    };
    struct Contact {
        int node;
        V arm, normal;
        double load = 0;
        V friction{0};
        bool compliant = false;
    };
    std::vector<Part> parts;
    std::vector<Contact> contacts;
    V center{0}, velocity{0}, momentum{0};
    Q rotation{1, 0, 0, 0};
    M inverseBody{0};
    double invYaw = 0, invMass = 0, halfBox = 0, height = 0;
    double time = 0, remainder = 0, gap = 0;
    bool running = false, gyro = true;

    static V vectorOf(float3 p) { return V(p.x, p.y, p.z); }

    double uniformScale = 1.0, compression = 0;

    using Rig = LinkedParticleAsset;
    struct Leg {
        int foot = -1;
        double touchdown = 0; // COM/MASTER height at unloaded foot contact, grid units
        double k = 0, damping = 0, travel = 0;
        double stroke = 0, peak = 0, force = 0;
        bool hitStop = false;
    };
    std::array<Leg, 2> legs{};
    std::shared_ptr<const Rig> rig;
    double viewHeight = 0;
    static constexpr std::array<double,7> dropMeters{{-1., 0., .25, .5, 1., 2., 5.}};
    int dropIndex = 0;
    double startGap = 0;
    bool springRequested = true;
    bool springAvailable() const { return legs[0].travel > 0 || legs[1].travel > 0; }

    bool spawn(const LinkedParticleAsset& asset, double boxSize, bool stabilize = true,
        int environment = 0, double instanceScale = 1.0, double strokeMeters = 0, bool springs = true, int drop = 0) {
        *this = LinkedSandbox{};
        if (!(instanceScale > 0) || !std::isfinite(instanceScale)) return false;
        uniformScale = instanceScale;
        gyro = stabilize;
        const int count = static_cast<int>(presets.size());
        preset = (environment % count + count) % count;
        halfBox = boxSize * .5;
        springRequested = springs && strokeMeters == 0;
        LinkedParticleAsset::States joints;
        compression = asset.compressLegs(joints, asset.suspension, 3, strokeMeters, metersPerUnit * uniformScale);
        V low, high;
        if (!assemble(asset, joints, low, high)) return false;
        viewHeight = height;
        if (!(height > 0 && height < boxSize && high.x - low.x < boxSize &&
            high.z - low.z < boxSize)) return false;
        gap = (std::min)(.8 * height, .5 * (boxSize - height));
        const int size = static_cast<int>(dropMeters.size());
        dropIndex = (drop % size + size) % size;
        if (dropIndex) gap = (std::min)(dropMeters[dropIndex] / metersPerUnit, boxSize - height);
        startGap = gap * metersPerUnit;
        // No pre-rotation. Authored +Z stays forward and +Y stays up.
        center += V(-.5 * (high.x + low.x), -halfBox + gap - low.y, -.5 * (high.z + low.z));
        if (gyro && asset.suspensionEnabled()) {
            for (int i = 0; i < 2; ++i) {
                const auto& cfg = asset.suspension[i];
                auto& leg = legs[i];
                leg.foot = i ? Rig::Z50RightFoot : Rig::Z50LeftFoot;
                const Part& foot = parts[leg.foot];
                const V sole = foot.offset + foot.rotation *
                    foot.support(glm::conjugate(foot.rotation) * V(0,-1,0));
                leg.touchdown = parts[0].offset.y - sole.y - halfBox;
                if (cfg.mode != SuspensionMode::Passive && cfg.mode != SuspensionMode::Hybrid) continue;
                Rig::States limit;
                leg.travel = asset.compressLegs(limit, asset.suspension, 1 << i,
                    .01 * cfg.travelCm, metersPerUnit * uniformScale);
                if (leg.travel < .0001) { leg.travel = 0; continue; }
                leg.k = 1000. * cfg.stiffnessKNm;
                // Damping ratio for each side referenced to half the assembled mass.
                leg.damping = .02 * cfg.dampingPercent * std::sqrt(leg.k * .5 / invMass);
            }
            if (springAvailable() && springRequested)
                rig = std::make_shared<Rig>(asset);
        }
        return true;
    }

    // Shared by spawn, manual poses, and loaded poses. Returns the local mass
    // center in center. Runtime callers restore the world-space root afterward.
    bool assemble(const Rig& asset, const Rig::States& joints, V& low, V& high) {
        const auto poses = asset.evaluate(make_float3(0.f), joints);
        center = V(0);
        parts.clear();
        double mass = 0;
        for (int i = 0; i < asset.nodeCount(); ++i) {
            const auto& node = asset.nodes[i];
            const auto& pose = poses[i];
            const auto q = pose.orientation;
            const auto shape = node.collision(pose);
            if (!(node.mass > 0 && node.radius > 0)) return false;
            // Scale resolved geometry after the authoring minimum on collision axes.
            parts.push_back({ uniformScale * vectorOf(pose.center),
                uniformScale * vectorOf(vgrotation::axes(shape, node.radius)),
                glm::normalize(Q(q.w, q.x, q.y, q.z)), shape.kind, uniformScale * node.radius });
            center += double(node.mass) * parts.back().offset;
            mass += node.mass;
        }
        if (!(mass > 0)) return false;
        invMass = 1.0 / mass;
        center *= invMass;
        low = V(1.e30); high = V(-1.e30);
        M tensor(0);
        for (int i = 0; i < asset.nodeCount(); ++i) {
            auto& part = parts[i];
            const auto& node = asset.nodes[i];
            // Mass stays fixed. The parallel-axis term below already uses scaled offsets.
            const V diag = (uniformScale * uniformScale) *
                vectorOf(vgrotation::inertia(node.collision(poses[i]), node.radius, node.mass));
            M local(0);
            for (int k = 0; k < 3; ++k) {
                local[k][k] = diag[k];
                const V n = M(1)[k];
                const double extent = (part.rotation * part.support(glm::conjugate(part.rotation) * n))[k];
                low[k] = (std::min)(low[k], part.offset[k] - extent);
                high[k] = (std::max)(high[k], part.offset[k] + extent);
            }
            part.offset -= center;
            const V r = part.offset;
            const M R = glm::mat3_cast(part.rotation);
            tensor += R * local * glm::transpose(R) +
                double(node.mass) * (M(glm::dot(r, r)) - glm::outerProduct(r, r));
        }
        height = high.y - low.y;
        if (!(glm::determinant(tensor) > 0)) return false;
        inverseBody = glm::inverse(tensor);
        invYaw = 1.0 / tensor[1][1];
        return true;
    }

    // The gyro constrains pitch/roll, so the two unilateral struts share
    // one vertical root speed. Solve the implicit spring/damper step on the
    // predicted root position. A separating foot cannot pull on the floor.
    void supportFloor() {
        const V root = center + rotation * parts[0].offset;
        double freeStroke[2]{};
        double maxRise = 0;
        for (int i = 0; i < 2; ++i) {
            auto& l = legs[i];
            freeStroke[i] = (l.touchdown - root.y) * metersPerUnit;
            maxRise = (std::max)(maxRise, freeStroke[i]);
        }
        if (maxRise <= 0 && legs[0].stroke == 0 && legs[1].stroke == 0) return;

        auto reaction = [&](int i, double rise) {
            const auto& l = legs[i];
            const double x = freeStroke[i] - rise;
            if (x <= 0 || !l.travel) return 0.;
            return (std::max)(0., l.k * x + l.damping * (x - l.stroke) / step);
        };
        // For a free prediction y*, find dy = dt^2 * sum(F(y*+dy)) / mass.
        // The residual is monotone even as one of the feet loses contact.
        double lo = 0, hi = maxRise;
        for (int j = 0; j < 36 && hi > 0; ++j) {
            const double mid = .5 * (lo + hi);
            const double rise = step * step * invMass * (reaction(0,mid) + reaction(1,mid));
            if (rise > mid) lo = mid;
            else hi = mid;
        }
        double rise = .5 * (lo + hi);
        velocity.y += rise / (step * metersPerUnit);
        if (std::abs(velocity.y) < 1.e-10) velocity.y = 0;
        // The first limit reached constrains both legs. A disabled or locked
        // leg is a zero-travel support. Leave its impulse to the rigid solver.
        const double stop = (std::max)(freeStroke[0] - legs[0].travel,
                                        freeStroke[1] - legs[1].travel);
        if (rise < stop) {
            rise = stop;
            for (int i = 0; i < 2; ++i) {
                auto& l = legs[i];
                if (l.travel && freeStroke[i] - l.travel >= stop - 1.e-8) {
                    l.hitStop = true;
                    velocity.y = (std::max)(0., velocity.y);
                }
            }
        }
        center.y += rise / metersPerUnit;
        bool changed = false;
        double target[2]{};
        for (int i = 0; i < 2; ++i) {
            auto& l = legs[i];
            target[i] = std::clamp(freeStroke[i] - rise, 0., l.travel);
            if (target[i] < 1.e-10) target[i] = 0;
            l.force = target[i] > 0 ? reaction(i,rise) : 0;
            changed |= std::abs(target[i]-l.stroke) > 1.e-9 || (target[i] == 0 && l.stroke > 0);
        }
        if (!changed) return;

        Rig::States joints = rig->jointPose(rig->behaviors.front().pose);
        for (int i = 0; i < 2; ++i) {
            auto& l = legs[i];
            if (!l.travel) continue;
            Rig::States solved;
            l.stroke = rig->compressLegs(solved, rig->suspension, 1 << i, target[i],
                metersPerUnit * uniformScale);
            l.peak = (std::max)(l.peak, l.stroke);
            for (int j = l.foot - 3; j <= l.foot; ++j) joints[j] = solved[j];
        }
        // The world-space master drives translation. Re-centering local
        // inertia must not drag either planted foot along the floor.
        V low, high;
        assemble(*rig, joints, low, high);
        center = root + V(0,rise / metersPerUnit,0) - rotation * parts[0].offset;
    }

    double tilt() const {
        return glm::degrees(std::acos(std::clamp((rotation * V(0, 1, 0)).y, -1., 1.)));
    }

    void collide() {
        contacts.clear();
        gap = 2 * halfBox;
        V correction(0);
        for (int i = 0; i < int(parts.size()); ++i) {
            const auto& p = parts[i];
            const V r = rotation * p.offset;
            const Q q = rotation * p.rotation;
            for (int k = 0; k < 3; ++k) for (double sign : {-1., 1.}) {
                const V n = M(1)[k] * sign;
                const V arm = r + q * p.support(glm::conjugate(q) * n);
                const double distance = halfBox - sign * (center[k] + arm[k]);
                if (n.y < 0) gap = (std::min)(gap, distance);
                if (distance > skin) continue;
                // Spring support has already changed vertical speed. Keep the
                // contact and its friction budget without a second normal impulse.
                const Leg* support = nullptr;
                if (rig && n.y < 0) for (const auto& l : legs)
                    if (l.foot == i && l.travel > 0 && distance >= -skin) support = &l;
                if (support) {
                    contacts.push_back({i, arm, -n, support->force * step / metersPerUnit, V(0), true});
                    continue;
                }
                contacts.push_back({i, arm, -n});
                if (distance < -std::abs(correction[k])) correction[k] = sign * distance;
            }
        }
        center += correction;
        gap += correction.y;
        if (rig && std::abs(gap) <= skin) gap = 0;
        if (contacts.empty()) return;

        // Ideal COM/MASTER gyro absorbs pitch/roll torque. Yaw and translation remain free.
        const M R = glm::mat3_cast(rotation);
        M inv = R * inverseBody * glm::transpose(R);
        if (gyro) { inv = M(0); inv[1][1] = invYaw; }
        for (int pass = 0; pass < 12; ++pass) for (auto& c : contacts) {
            auto effective = [&](V axis) {
                const V a = glm::cross(c.arm, axis);
                return invMass + glm::dot(a, inv * a);
            };
            auto apply = [&](V impulse) {
                velocity += invMass * impulse;
                momentum += glm::cross(c.arm, impulse);
                if (gyro) momentum.x = momentum.z = 0;
            };
            auto speed = [&]() { return velocity + glm::cross(inv * momentum, c.arm); };
            if (!c.compliant) {
                const double old = c.load;
                c.load = (std::max)(0., old - glm::dot(speed(), c.normal) / effective(c.normal));
                apply((c.load - old) * c.normal);
            }
            const V v = speed();
            const V slip = v - c.normal * glm::dot(v, c.normal);
            if (glm::length(slip) < 1.e-12) continue;
            V next = c.friction - slip / effective(glm::normalize(slip));
            const double limit = .65 * c.load;
            if (glm::length(next) > limit) next = limit * glm::normalize(next);
            apply(next - c.friction);
            c.friction = next;
        }
    }

    void update(double dt) {
        if (!running || !(dt > 0)) return;
        remainder += (std::min)(dt, .1);
        // Equivalent frame schedules can land a few ulps below a tick boundary.
        while (remainder + 1.e-12 >= step) {
            remainder -= step;
            time += step;
            velocity.y -= gravity().acceleration * step / metersPerUnit;
            center += step * velocity;
            const M R = glm::mat3_cast(rotation);
            const V spin = gyro ? V(0, invYaw * momentum.y, 0) :
                R * inverseBody * glm::transpose(R) * momentum;
            const double rate = glm::length(spin);
            if (rate > 1.e-12)
                rotation = glm::normalize(glm::angleAxis(rate * step, spin / rate) * rotation);
            if (rig) supportFloor();
            collide();
        }
    }
};
} // namespace vitru
