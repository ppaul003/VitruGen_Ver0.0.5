#ifndef PARTICLE_DIAGNOSTICS_H
#define PARTICLE_DIAGNOSTICS_H

#include "LinkedParticleAsset.h"
#include "particleRotation.cuh"
#include <glm/glm.hpp>
#include <cmath>

namespace vitru {
    // Host-side measurements of the anchored linked preview. No solver writes.
    struct DiagnosticSettings {
        double metersPerUnit = 1.0;
        double gravity = 9.80665; // magnitude along -Y, for potential energy only
        bool includeBase = true;
    };

    struct LinkSample {
        glm::dvec3 velocity{ 0.0 }, omega{ 0.0 }; // world axes, m/s and rad/s
        glm::dvec3 spin{ 0.0 };                  // about this link's own center
        double translation = 0, rotation = 0, potential = 0;
        bool included = false;
    };

    struct EntitySample {
        std::array<LinkSample, LinkedParticleAsset::MaxNodes> links{};
        int count = 0;
        double mass = 0;
        glm::dvec3 center{ 0.0 }; // meters relative to MASTER, in world axes
        glm::dvec3 velocity{ 0.0 }, momentum{ 0.0 }, angularMomentum{ 0.0 };
        double translation = 0, rotation = 0, potential = 0;
        double kinetic() const { return translation + rotation; }
        double mechanical() const { return kinetic() + potential; }
        bool valid = false;
    };

    inline EntitySample measureEntity(const LinkedParticleAsset& rig, 
        const LinkedParticleAsset::States& states, const DiagnosticSettings& settings = {}) {

        using Rig = LinkedParticleAsset;
        using V = glm::dvec3;
        const double scale = settings.metersPerUnit;
        const double gravity = settings.gravity;
        auto vec = [](float3 a) { return V(a.x, a.y, a.z); };
        auto finite3 = [](const V& v) {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        };
        if (!rig.nodes[Rig::Master].enabled || !std::isfinite(scale) || scale <= 0 ||
            !std::isfinite(gravity) || gravity < 0) return {};

        // Validate before indexing through the parent-first skeleton tree.
        for (int i = 0; i < rig.nodeCount(); i++) {
            const auto& n = rig.nodes[i];
            if (!n.enabled) continue;
            if (i && (n.parent < 0 || n.parent >= i || !rig.nodes[n.parent].enabled)) return {};
            if (!(n.mass > 0 && n.radius > 0) || !std::isfinite(n.mass) ||
                !std::isfinite(n.radius) || n.offset.axis > 2 ||
                !std::isfinite(states[i].velocity) || !std::isfinite(states[i].position)) return {};
            for (const auto& q : states[i].extra)
                if (!std::isfinite(q.velocity) || !std::isfinite(q.position)) return {};
        }

        // Evaluate near zero to avoid subtracting the workspace placement from small offsets.
        Rig::JointRates relativeOmega{};
        const auto pose = rig.evaluate({}, states, -1, nullptr, &relativeOmega);
        EntitySample out;
        for (int i = 0; i < rig.nodeCount(); i++) {
            const auto& n = rig.nodes[i];
            if (!n.enabled || (rig.isPlatform(i) && !settings.includeBase)) continue;
            const auto& p = pose[i];
            const V x = scale * vec(p.center);
            auto& link = out.links[i];
            if (i != Rig::Master) {
                const auto& parent = out.links[n.parent];
                const auto& frame = pose[n.parent];
                const V pivot = scale * vec(p.pivot);
                V pivotVelocity = parent.velocity + glm::cross(parent.omega, pivot - scale * vec(frame.center));
                link.omega = parent.omega + vec(relativeOmega[i]);
                if (n.offset.kind == JointKind3D::Prismatic) {
                    const V axis = vec(vgrotation::rotate(frame.orientation, vgjoint::direction(n.offset.axis)));
                    pivotVelocity += axis * (scale * states[i].velocity);
                }
                // Even a fixed child inherits motion when its parent turns.
                link.velocity = pivotVelocity + glm::cross(link.omega, x - pivot);
            }

            // Apply Phase 5's proxy size floor in engine units before converting I to kg m^2.
            const auto moments = vgrotation::inertia(n.collision(p), n.radius, n.mass);
            if (!vgrotation::valid(moments)) return {};
            const auto w = make_float3(float(link.omega.x), float(link.omega.y), float(link.omega.z));
            link.spin = (scale * scale) * vec(vgrotation::apply(p.orientation, moments, w));
            const double m = n.mass;
            link.translation = 0.5 * m * glm::dot(link.velocity, link.velocity);
            link.rotation = 0.5 * glm::dot(link.omega, link.spin);
            link.potential = m * gravity * x.y;
            link.included = true;
            out.count++;
            out.mass += m;
            out.center += m * x;
            out.momentum += m * link.velocity;
            out.translation += link.translation;
            out.rotation += link.rotation;
            out.potential += link.potential;
        }

        out.center /= out.mass;
        out.velocity = out.momentum / out.mass;
        for (int i = 0; i < rig.nodeCount(); i++) {
            const auto& link = out.links[i];
            if (!link.included) continue;
            const V r = scale * vec(pose[i].center) - out.center;
            out.angularMomentum += link.spin + glm::cross(r, double(rig.nodes[i].mass) * link.velocity);
        }
        if (!finite3(out.center) || !finite3(out.momentum) || !finite3(out.angularMomentum) ||
            !std::isfinite(out.mechanical())) return {};
        out.valid = true;
        return out;
    }
}


#endif
