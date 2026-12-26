#ifndef VITRUGEN_LINKED_PARTICLES_WORKSPACE_H
#define VITRUGEN_LINKED_PARTICLES_WORKSPACE_H

#include "TheArbiter.h"
#include "IWorkspace.h"
#include <glm/glm.hpp>
#include <array>
#include <memory>

namespace vitru { struct StaticParticleAsset; }

class LinkedParticlesWorkspace final : public IWorkspace {
public:
    LinkedParticlesWorkspace();
    ~LinkedParticlesWorkspace() override;
    bool initialize(WorkspaceServices&) override;
    void enter(WorkspaceServices&) override;
    void exit(WorkspaceServices&) override;
    void shutdown();
    void update(const WorkspaceFrameContext&, WorkspaceServices&) override;
    void render(const WorkspaceFrameContext&, WorkspaceServices&) override;
    bool handleInput(const WorkspaceInputEvent&, WorkspaceServices&) override;
    bool allowsInputRepeat(const WorkspaceInputEvent&) const override;
    WorkspacePresentation buildPresentation() const override;
    WorkspacePresentation buildLayer1TransitionPresentation() const;
    WorkspaceMenuPresentation buildMenu() const override;
    bool handleMenuCommand(int, WorkspaceServices&) override;
    bool takeNodeLoad();
    bool assignNodeAsset(const vitru::StaticParticleAsset&, WorkspaceServices&);

private:
    enum NodeId { Master, Chest, Neck, Head, LeftArm, RightArm, LeftHand, RightHand,
                  LeftStow, RightStow, Base, NodeCount };
    enum class Page { Skeleton, Joint, Mesh };
    enum class DisplayMode { Render, RenderAndCollision, Wireframe, Count };
    enum SkeletonRow { SelectParticleRow, LoadMeshRow, ClearMeshRow,
        RadiusRow, DisplayModeRow, CageRow, ChildNodeRow, ReturnRow, SkeletonRowCount };

    // Match SINGLE_PARTICLE's 64-cell, +/-1 world and 16 radius steps.
    static constexpr float kParticleRadiusMax = 0.5f * (2.0f / 64.0f);
    static constexpr float kParticleRadiusMin = 0.25f * kParticleRadiusMax;
    static constexpr float kParticleRadiusDefault = 0.5f * (kParticleRadiusMin + kParticleRadiusMax);
    static constexpr float kParticleRadiusStep = (kParticleRadiusMax - kParticleRadiusMin) / 16.0f;
    struct Visual;
    struct Connection {
        glm::vec3 joint{0}; // parent center -> pivot
        glm::vec3 child{0}; // pivot -> child center
    };
    struct Node {
        const char* name;
        int parent;
        Connection offset;
        bool enabled = false;
        std::unique_ptr<Visual> visual;
        float radius = kParticleRadiusDefault;
        bool radiusConfigured = false;
        DisplayMode displayMode = DisplayMode::Render;
        bool renderCage = true;
    };
    struct Target { double x = 0, y = 0, radius = 0, depth = 1; };
    std::array<Node, NodeCount> nodes;
    std::array<Target, NodeCount> targets{};
    TheArbiter* arbiter = nullptr;
    int skeleton = 0, slice = 0, height = 0;
    int row = 0, selected = Master, candidate = Base;
    bool armed = false, picked = false, panel = false, loadRequested = false;
    Page page = Page::Skeleton;
    Connection draft{};
    static constexpr float kOffsetStep = 0.001f;
    void camera(WorkspaceServices&) const;
    void select(int id);
    void cycleChild(int direction);
    std::string childDirection(int id) const;
    void startEdit(int id);
    void back(WorkspaceServices&);
    void advance(WorkspaceServices&);
    void adjust(int direction, WorkspaceServices&);
    void moveRow(int direction);
    bool available(int index) const;
    bool active() const;
    WorkspacePresentation buildLayer1Presentation() const;
};
#endif
