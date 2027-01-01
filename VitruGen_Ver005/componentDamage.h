#ifndef VITRUGEN_COMPONENT_DAMAGE_H
#define VITRUGEN_COMPONENT_DAMAGE_H

#include "simulationEvents.h"
#include "LinkedParticleAsset.h"
#include <algorithm>
#include <cmath>

namespace vitru {
    // A slot ID only identifies a component within its own skeleton template.
    inline Component damageGroup(int id, LinkedSkeleton skeleton = LinkedSkeleton::MsTest) {
        using R = LinkedParticleAsset;
        if (skeleton == LinkedSkeleton::FrameZ50) {
            switch (id) {
            case R::Z50Master: case R::Z50Chest: case R::Z50Pelvis: return Component::Body;
            case R::Z50Neck: case R::Z50Head: return Component::Head;
            case R::Z50LeftShoulder: case R::Z50LeftUpperArm: case R::Z50LeftElbow:
            case R::Z50LeftForearm: case R::Z50LeftHand: return Component::LeftArm;
            case R::Z50RightShoulder: case R::Z50RightUpperArm: case R::Z50RightElbow:
            case R::Z50RightForearm: case R::Z50RightHand: return Component::RightArm;
            case R::Z50LeftThigh: case R::Z50LeftKnee: case R::Z50LeftShin:
            case R::Z50LeftFoot: return Component::LeftLeg;
            case R::Z50RightThigh: case R::Z50RightKnee: case R::Z50RightShin:
            case R::Z50RightFoot: return Component::RightLeg;
            default: return Component::None;
            }
        }
        switch (id) {
        case R::Master: case R::Chest: case R::LeftStow: case R::RightStow: return Component::Body;
        case R::Head: case R::Neck: return Component::Head;
        case R::LeftArm: case R::LeftHand: return Component::LeftArm;
        case R::RightArm: case R::RightHand: return Component::RightArm;
        default: return Component::None;
        }
    }

    struct Impact {
        std::uint64_t id = 0; // issue in con tact-resolution order, starting at one per entity
        int node = -1;
        Component group = Component::None;
        double energyKJ = 0;
        double passiveKJ = 0;
    };

    // Host owner per entity. All mutations run on the simulation thread.
    // The numbers below are editable gameplay defaults, independent of solver units.
    class ComponentDamage {
        static constexpr std::size_t count = static_cast<std::size_t>(Component::None);
        std::array<double, count> hp{100,100,100,100,100,100};
        SimulationEvents journal;
        std::uint64_t lastImpact = 0;
        double clock = 0, charge = 1000, lockout = 0, rechargeDelay = 0;
        bool powered = true;

        void emit(EventKind kind, const Impact& hit = {}, double energy = 0) {
            journal.publish({0,hit.id,clock,kind,hit.group,hit.node,energy,integrity(hit.group),charge});
        }
    public:
        static constexpr double capacityKJ = 1000;
        static constexpr double overloadKJ = 500;
        static constexpr double structuralKJ = 1000; // energy for 100% loss
        const SimulationEvents& events() const { return journal; }
        std::uint64_t nextImpact() const { return lastImpact + 1; }
        double integrity(Component g) const {
            const auto i = static_cast<std::size_t>(g);
            return i < count ? hp[i] : 0;
        }
        bool destroyed() const { return integrity(Component::Body) <= 0; }
        bool immobilized() const {
            return integrity(Component::LeftLeg) <= 0 || integrity(Component::RightLeg) <= 0;
        }
        bool detached(int node, LinkedSkeleton skeleton = LinkedSkeleton::MsTest) const {
            const auto g = damageGroup(node, skeleton);
            return g != Component::Body && g != Component::None && integrity(g) <= 0;
        }
        double chargeKJ() const { return charge; }
        double cooldown() const { return lockout; }
        bool enabled() const { return powered; }
        bool online() const { return powered && !destroyed() && lockout <= 0 && charge > 0; }
        void setEnabled(bool on) { powered = on; }

        void advance(double dt) {
            if (!std::isfinite(dt) || dt <= 0 || destroyed()) return;
            clock += dt;
            const bool locked = lockout > 0;
            lockout = (std::max)(0.,lockout-dt);
            const double seconds = (std::max)(0.,dt-rechargeDelay);
            rechargeDelay = (std::max)(0.,rechargeDelay-dt);
            charge = (std::min)(capacityKJ, charge + seconds * 100.);
            if (locked && lockout == 0) emit(EventKind::Recovered);
        }

        // The caller supplies ONE resolved contact per ordered impact. A replay
        // or stale ID cannot consume the bank or damage the same part twice.
        bool apply(const Impact& hit) {
            if (destroyed() || hit.id <= lastImpact || hit.node < 0 || integrity(hit.group) <= 0 ||
                !std::isfinite(hit.energyKJ) || hit.energyKJ <= 0 ||
                !std::isfinite(hit.passiveKJ) || hit.passiveKJ < 0) return false;
            lastImpact = hit.id;
            emit(EventKind::Impact,hit,hit.energyKJ);
            if (hit.energyKJ < hit.passiveKJ) {
                emit(EventKind::Deflected,hit,hit.energyKJ);
                return true;
            }
            // PAR is a threshold, not a second pool. Equality activates AAPSA.
            double residual = hit.energyKJ;
            if (online()) {
                const bool overload = residual >= overloadKJ;
                const double absorbed = (std::min)(charge,residual * (overload ? .5 : 1.));
                charge -= absorbed;
                residual -= absorbed;
                rechargeDelay = 1.;
                emit(EventKind::Absorbed,hit,absorbed);
                if (overload || charge == 0) {
                    lockout = overload ? 5. : 3.;
                    emit(overload ? EventKind::Overloaded : EventKind::Depleted,hit);
                }
            }
            if (residual <= 0) return true;
            const bool stopped = immobilized();
            auto& remaining = hp[static_cast<std::size_t>(hit.group)];
            remaining = (std::max)(0.,remaining - residual / structuralKJ * 100.);
            if (remaining < 1.e-9) remaining = 0;
            emit(EventKind::Damaged,hit,residual);
            if (remaining == 0) {
                emit(EventKind::Destroyed,hit);
                emit(destroyed() ? EventKind::UnitLost : EventKind::Detached,hit);
                if (!stopped && immobilized()) emit(EventKind::MobilityLost,hit);
            }
            return true;
        }

        bool repair(Component g) {
            const auto i = static_cast<std::size_t>(g);
            if (destroyed() || i >= count || hp[i] == 100) return false;
            hp[i] = 100;
            emit(EventKind::Repaired,{0,-1,g});
            return true;
        }
        void restore() {
            hp.fill(100);
            charge = capacityKJ;
            lockout = rechargeDelay = 0;
            powered = true;
            emit(EventKind::Reset);
        }
        bool miss(std::uint64_t id) {
            if (destroyed() || id <= lastImpact) return false;
            lastImpact = id;
            emit(EventKind::Miss,{id});
            return true;
        }

        bool hitNode(const LinkedParticleAsset& rig, int node, double energyKJ, std::uint64_t id) {
            if (node < 0 || node >= rig.nodeCount() || !rig.nodes[node].enabled) return false;
            return apply({id,node,damageGroup(node,rig.skeletonType()),energyKJ,double(rig.nodes[node].passiveKJ)});
        }
    };
}
#endif
