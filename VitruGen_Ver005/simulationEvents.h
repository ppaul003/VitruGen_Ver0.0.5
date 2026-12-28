#ifndef VITRUGEN_SIMULATION_EVENTS_H
#define VITRUGEN_SIMULATION_EVENTS_H

#include <array>
#include <cstddef>
#include <cstdint>

namespace vitru {
    enum class Component { Body, Head, LeftArm, RightArm, LeftLeg, RightLeg, None };
    enum class EventKind {
        Impact, Deflected, Absorbed, Overloaded, Depleted, Recovered, Damaged,
        Destroyed, Detached, MobilityLost, UnitLost, Repaired, Reset, Miss
    };

    struct SimulationEvent {
        std::uint64_t sequence = 0;  // per entity, increasing even across a repair/reset
        std::uint64_t impact = 0;    // shared by all consequences of a hit, zero for controls
        double timeSeconds = 0;
        EventKind kind = EventKind::Reset;
        Component group = Component::None;
        int node = -1;              // original contact node, not a sorted particle index
        double energyKJ = 0;        // incoming, absorbed or residual, according to kind
        double integrity = 0;       // percent after this event
        double chargeKJ = 0;
    };

    // Bounded stream. Each consumer keeps its own sequence cursor. A slow reader
    // can detect evicted events from the gap between its cursor and oldest().
    class SimulationEvents {
    public:
        static constexpr std::size_t capacity = 64;
        std::uint64_t latest() const { return last; }
        std::uint64_t oldest() const { return last > capacity ? last - capacity + 1 : 1; }
        std::size_t size() const { return static_cast<std::size_t>(last - oldest() + 1); }
        void publish(SimulationEvent e) {
            e.sequence = ++last;
            entries[(last - 1) % capacity] = e;
        }
        const SimulationEvent* find(std::uint64_t sequence) const {
            if (sequence < oldest() || sequence > last) return nullptr;
            return &entries[(sequence - 1) % capacity];
        }
    private:
        std::array<SimulationEvent, capacity> entries{};
        std::uint64_t last = 0;
    };
}
#endif
