#pragma once

#include "LinkedParticleAsset.h"
#include "particleRotation.cuh"
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace vitru {

// Compound contacts in grid units. With the upright gyro, FRAME_Z50 can
// shorten each leg against a test pad. Support calculations use SI units.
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
        // Test pads are fixed in world space. Inclines supply vertical support
        // (a high-grip stance), not a downhill locomotion model.
        V pad{0}, normal{0,1,0}, anchor{0}, restOffset{0};
        Q restRotation{1,0,0,0};
        double pitch = 0, ankleDelta = 0, target = 0, share = .5;
        bool plant = false, level = false, anchored = false;
        SuspensionMode mode = SuspensionMode::Off;
        bool powered() const { return mode == SuspensionMode::Active || mode == SuspensionMode::Hybrid; }
        double clearance(V point) const { return glm::dot(normal, point-pad) / normal.y; }

        double support(double x, double weight, double mass) const {
            if (x <= 0 || !travel) return 0.;
            const double speed = (x-stroke) / step;
            const double passive = k*x + damping*speed;
            if (!powered()) return (std::max)(0., passive);

            // Engage smoothly over the first centimetre. Signed preload trim
            // can unload the high leg. Ground reaction is always unilateral.
            const double engage = (std::min)(1., x/.01);
            const double trim = level ? share*weight - k*target : 0.;
            const double rated = mass * 9.80665 * .5;
            if (mode == SuspensionMode::Active) {
                // Virtual position servo. Finite total actuator authority.
                return std::clamp(passive + trim*engage, 0., 4.*rated);
            }
            // A hybrid retains the mechanical spring and damper when the
            // levelling actuator saturates, including during a hard landing.
            return (std::max)(0., passive + std::clamp(trim, -2.*rated, 2.*rated)*engage);
        }
    };
    std::array<Leg, 2> legs{};
    std::shared_ptr<const Rig> rig;
    double viewHeight = 0;
    static constexpr std::array<double,7> dropMeters{{-1., 0., .25, .5, 1., 2., 5.}};
    int dropIndex = 0;
    double startGap = 0;
    bool springRequested = true;
    bool springAvailable() const { return legs[0].travel > 0 || legs[1].travel > 0; }

    struct Ground { const char* label; double left, right, pitch; };
    static constexpr std::array<Ground, 7> grounds{{
        {"FLAT",0,0,0}, {"LEFT +10 cm",.10,0,0}, {"LEFT +20 cm",.20,0,0},
        {"RIGHT +10 cm",0,.10,0}, {"RIGHT +20 cm",0,.20,0},
        {"TOES UP 6 deg",0,0,-6}, {"TOES DOWN 6 deg",0,0,6}
    }};
    int ground = 0;
    bool limited = false;
    static constexpr double padDepth = 2.5 / metersPerUnit; // half length
    bool controlled() const { return rig && (legs[0].powered() || legs[1].powered()); }

    bool spawn(const LinkedParticleAsset& asset, double boxSize, bool stabilize = true,
        int environment = 0, double instanceScale = 1.0, double strokeMeters = 0, bool springs = true,
        int drop = 0, int terrain = 0) {
        *this = LinkedSandbox{};
        if (!(instanceScale > 0) || !std::isfinite(instanceScale)) return false;
        uniformScale = instanceScale;
        gyro = stabilize;
        const int count = static_cast<int>(presets.size());
        preset = (environment % count + count) % count;
        halfBox = boxSize * .5;
        springRequested = springs && strokeMeters == 0;
        const int profiles = static_cast<int>(grounds.size());
        const bool dynamic = gyro && springRequested && asset.suspensionEnabled();
        if (dynamic) ground = (terrain % profiles + profiles) % profiles;
        const auto& surface = grounds[ground];
        std::shared_ptr<Rig> aligned;
        if (surface.pitch) {
            // Aim the sole at the known pad before touchdown. Only the sandbox
            // snapshot is changed. The IK solver then holds this pitch.
            aligned = std::make_shared<Rig>(asset);
            const auto idle = asset.jointPose(asset.behaviors.front().pose);
            const auto rest = asset.evaluate(make_float3(0.f), idle);
            for (int i = 0; i < 2; ++i) {
                const int foot = i ? Rig::Z50RightFoot : Rig::Z50LeftFoot;
                const auto& cfg = asset.suspension[i];
                const auto& node = asset.nodes[foot];
                const auto axis = node.revoluteAxes()[0];
                if (!axis.enabled || !cfg.ankle || (cfg.mode != SuspensionMode::Active &&
                    cfg.mode != SuspensionMode::Hybrid)) continue;
                const auto q = rest[foot].orientation;
                const V up = Q(q.w,q.x,q.y,q.z) * V(0,1,0);
                const double pitch = std::atan2(up.z,up.y);
                const float start = idle[foot].atAxis(0,node.offset.axis).position;
                const double wanted = glm::radians(surface.pitch) - pitch;
                const float adjusted = std::clamp(float(start+wanted), axis.lower, axis.upper);
                aligned->behaviors.front().pose[{foot,-1,0}] = adjusted;
                legs[i].ankleDelta = adjusted-start;
                if (std::abs(legs[i].ankleDelta-wanted) > .0001) limited = true;
            }
        }
        const Rig& reference = aligned ? *aligned : asset;
        LinkedParticleAsset::States joints;
        compression = reference.compressLegs(joints, asset.suspension, 3, strokeMeters, metersPerUnit * uniformScale);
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
            double lift = 0;
            const double slope = glm::radians(surface.pitch);
            const double base = padDepth * std::abs(std::tan(slope));
            for (int i = 0; i < 2; ++i) {
                const auto& cfg = asset.suspension[i];
                auto& leg = legs[i];
                leg.foot = i ? Rig::Z50RightFoot : Rig::Z50LeftFoot;
                const Part& foot = parts[leg.foot];
                leg.pitch = slope;
                leg.restRotation = foot.rotation;
                leg.restOffset = foot.offset - parts[0].offset;
                leg.normal = V(0,std::cos(slope),std::sin(slope));
                leg.pad = center + foot.offset;
                leg.pad.y = -halfBox + base + (i ? surface.right : surface.left)/metersPerUnit;
                const V sole = foot.offset + foot.rotation *
                    foot.support(glm::conjugate(foot.rotation) * -leg.normal);
                const double distance = leg.clearance(center+sole);
                lift = (std::max)(lift, gap-distance);
                leg.touchdown = center.y + parts[0].offset.y - distance;
                if (cfg.mode == SuspensionMode::Off) continue;
                Rig::States limit;
                leg.travel = reference.compressLegs(limit, asset.suspension, 1 << i,
                    .01 * cfg.travelCm, metersPerUnit * uniformScale);
                if (leg.travel < .0001) {
                    limited = true;
                    leg.travel = 0;
                    continue;
                }
                leg.mode = cfg.mode;
                leg.plant = cfg.plant && leg.powered();
                leg.level = cfg.level && leg.powered();
                leg.k = 1000. * cfg.stiffnessKNm;
                // Damping ratio for each side referenced to half the assembled mass.
                leg.damping = .02 * cfg.dampingPercent * std::sqrt(leg.k * .5 / invMass);
            }
            if (springAvailable() && springRequested) {
                rig = aligned ? aligned : std::make_shared<Rig>(asset);
                // Measure the requested drop from the first surface contacted.
                if (lift + height > boxSize) return false;
                center.y += lift;
                const double excess = (std::max)(0., lift + height + gap - boxSize);
                center.y -= excess;
                gap -= excess;
                startGap = gap * metersPerUnit;
                // A common root height keeps the pelvis level with different
                // leg lengths. Reserve 20% of the shared stroke for standing sag.
                const double top = (std::min)(legs[0].touchdown,legs[1].touchdown);
                double range = 1.e6;
                for (auto& l : legs) {
                    l.target = (l.touchdown-top)*metersPerUnit;
                    range = (std::min)(range, l.travel-l.target);
                }
                if (range <= 0 && controlled()) limited = true;
                for (auto& l : legs)
                    l.target = std::clamp(l.target + .20*(std::max)(0.,range), 0., l.travel);
            }
            else if (ground) {
                // A locked rig must not keep an artificial ankle pose.
                return spawn(asset,boxSize,stabilize,environment,instanceScale,strokeMeters,springs,drop,0);
            }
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
            if (l.pitch != 0) {
                // Project from the unloaded pose so motion along a ramp changes
                // available travel without feeding the last IK residual back.
                const Q q = rotation * l.restRotation;
                const V sole = root + rotation*l.restOffset +
                    q*parts[l.foot].support(glm::conjugate(q) * -l.normal);
                freeStroke[i] = -l.clearance(sole)*metersPerUnit;
            }
            maxRise = (std::max)(maxRise, freeStroke[i]);
        }
        if (maxRise <= 0 && legs[0].stroke == 0 && legs[1].stroke == 0) return;

        // Balance the roll moment at the mass center. The upright gyro takes
        // any residual torque, including intervals of single-foot contact.
        const double left = parts[legs[0].foot].offset.x;
        const double right = parts[legs[1].foot].offset.x;
        if (std::abs(right-left) > 1.e-8) {
            legs[0].share = std::clamp(right/(right-left), 0., 1.);
            legs[1].share = 1.-legs[0].share;
        }
        auto reaction = [&](int i, double rise) {
            return legs[i].support(freeStroke[i]-rise, gravity().acceleration/invMass, 1./invMass);
        };
        // For a free prediction y*, find dy = dt^2 * sum(F(y*+dy)) / mass.
        // Bisection brackets the solution across clipping and contact changes.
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
                Leg* pad = nullptr;
                if (rig && n.y < 0) for (auto& l : legs) if (l.foot == i) pad = &l;
                const V arm = r + q * p.support(glm::conjugate(q) * (pad ? -pad->normal : n));
                const double distance = pad ? pad->clearance(center+arm) :
                    halfBox - sign * (center[k] + arm[k]);
                if (pad && (distance > skin || pad->force <= 0)) pad->anchored = false;
                if (n.y < 0) gap = (std::min)(gap, distance);
                if (distance > skin) continue;
                // Spring support has already changed vertical speed. Keep the
                // contact and its friction budget without a second normal impulse.
                if (pad && pad->travel > 0 && distance >= -skin) {
                    if (pad->plant && !pad->anchored && pad->force > 0) {
                        pad->anchor = center+arm;
                        pad->anchored = true;
                    }
                    contacts.push_back({i, arm, -n, pad->force * step / metersPerUnit, V(0), true});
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
            V slip = v - c.normal * glm::dot(v, c.normal);
            // Recover small lateral drift within the same friction cone.
            if (c.compliant) for (const auto& l : legs) if (l.foot == c.node && l.anchored) {
                V drift = center + c.arm - l.anchor;
                drift.y = 0;
                slip += 12. * drift;
            }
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
