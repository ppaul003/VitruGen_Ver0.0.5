#ifndef VITRUGEN_LINKED_IMPACT_H
#define VITRUGEN_LINKED_IMPACT_H

#include "componentDamage.h"
#include "particleRotation.cuh"
#include <glm/glm.hpp>

namespace vitru {
    struct LinkedHit {
        int node = -1;
        double fraction = 2; // segment parameter in [0,1] on a hit
        float3 point{};
    };

    // Sweep a point against the current pose of each finite proxy, in engine units.
    // Resolve closest entry first, breaking exact ties by original node ID.
    inline LinkedHit traceLinked(const LinkedParticleAsset& rig,
        const LinkedParticleAsset::Poses& poses, const ComponentDamage& state,
        float3 start, float3 end) {
        using V = glm::dvec3;
        auto vec = [](float3 p) { return V(p.x,p.y,p.z); };
        LinkedHit result;
        const float3 step = end - start;
        const double length2 = glm::dot(vec(step),vec(step));
        if (state.destroyed() || !(length2 > 0) || !std::isfinite(length2)) return result;
        for (int i = 0; i < rig.nodeCount(); ++i) {
            const auto& n = rig.nodes[i];
            if (!n.enabled || damageGroup(i,rig.skeletonType()) == Component::None || state.detached(i,rig.skeletonType())) continue;
            const auto inv = vgrotation::conjugate(poses[i].orientation);
            const V p = vec(vgrotation::rotate(inv,start - poses[i].center));
            const V v = vec(vgrotation::rotate(inv,step));
            auto accept = [&](double t) {
                if (t >= 0 && t <= 1 && t < result.fraction)
                    result = { i,t,start + float(t)*step };
            };
            // First root for a sphere (or the XZ disk of the capsule cylinder).
            auto entry = [](V a, V b, double radius) {
                const double c = glm::dot(a,a) - radius*radius;
                if (c <= 0) return 0.;
                const double u = glm::dot(a,b), w = glm::dot(b,b);
                const double disc = u*u - w*c;
                if (!(w > 0) || u >= 0 || disc < 0) return 2.;
                return c / (-u + std::sqrt(disc));
            };
            const V axes = vec(vgrotation::axes(n.collision(poses[i]),n.radius));
            if (n.kind == CollisionKind3D::Sphere) accept(entry(p,v,n.radius));
            else if (n.kind == CollisionKind3D::Ellipsoid) accept(entry(p/axes,v/axes,1.));
            else {
                const double half = n.radius - axes.x;
                const V cap(0,half,0);
                accept(entry(p-cap,v,axes.x));
                accept(entry(p+cap,v,axes.x));
                const double t = entry({p.x,0,p.z},{v.x,0,v.z},axes.x);
                if (std::abs(p.y+t*v.y) <= half) accept(t);
            }
        }
        return result;
    }
}
#endif
