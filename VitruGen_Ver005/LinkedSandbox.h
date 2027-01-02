#pragma once

#include "LinkedParticleAsset.h"
#include "particleRotation.cuh"
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace vitru {

// A pose-resolved compound body. Rebuild all colliders and inertia for manual
// suspension tests. Contact-driven articulation is not part of this solver.
// All positions are in grid units. Gravity presets use m/s^2.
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

    bool spawn(const LinkedParticleAsset& asset, double boxSize, bool stabilize = true,
        int environment = 0, double instanceScale = 1.0, double strokeMeters = 0) {
        *this = LinkedSandbox{};
        if (!(instanceScale > 0) || !std::isfinite(instanceScale)) return false;
        uniformScale = instanceScale;
        gyro = stabilize;
        const int count = static_cast<int>(presets.size());
        preset = (environment % count + count) % count;
        halfBox = boxSize * .5;
        LinkedParticleAsset::States joints;
        compression = asset.compressLegs(joints, asset.suspension, 3, strokeMeters, metersPerUnit * uniformScale);
        const auto poses = asset.evaluate(make_float3(0.f), joints);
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
        V low(1.e30), high(-1.e30);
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
        if (!(height > 0 && height < boxSize && high.x - low.x < boxSize &&
            high.z - low.z < boxSize && glm::determinant(tensor) > 0)) return false;
        inverseBody = glm::inverse(tensor);
        invYaw = 1.0 / tensor[1][1];
        gap = (std::min)(.8 * height, .5 * (boxSize - height));
        // No pre-rotation. Authored +Z stays forward and +Y stays up.
        center += V(-.5 * (high.x + low.x), -halfBox + gap - low.y, -.5 * (high.z + low.z));
        return true;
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
                contacts.push_back({i, arm, -n});
                if (distance < -std::abs(correction[k])) correction[k] = sign * distance;
            }
        }
        center += correction;
        gap += correction.y;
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
            const double old = c.load;
            c.load = (std::max)(0., old - glm::dot(speed(), c.normal) / effective(c.normal));
            apply((c.load - old) * c.normal);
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
            collide();
        }
    }
};
} // namespace vitru
