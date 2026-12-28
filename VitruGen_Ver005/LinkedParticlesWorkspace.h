#ifndef VITRUGEN_LINKED_PARTICLES_WORKSPACE_H
#define VITRUGEN_LINKED_PARTICLES_WORKSPACE_H

#include "TheArbiter.h"
#include "IWorkspace.h"
#include "LinkedParticleAsset.h"
#include <glm/glm.hpp>
#include <array>
#include <memory>

namespace vitru { struct StaticParticleAsset; struct EntitySample; }

class LinkedParticlesWorkspace final : public IWorkspace, private vitru::LinkedParticleAsset {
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
    using DisplayMode = vitru::LinkedDisplay;
    enum class Page { Skeleton, Joint, Mesh, Configure, Preview, Physics, SubLink, Diagnostics };
    enum SkeletonRow {
        SelectParticleRow, LoadMeshRow, ClearMeshRow,
        RadiusRow, DisplayModeRow, CageRow, ChildNodeRow, PhysicsRow, PreviewRow, ReturnRow, SkeletonRowCount
    };

    // Match SINGLE_PARTICLE's 64-cell, +/-1 world and 16 radius steps.
    static constexpr float kParticleRadiusMax = 0.5f * (2.0f / 64.0f);
    static constexpr float kParticleRadiusMin = 0.25f * kParticleRadiusMax;
    static constexpr float kParticleRadiusDefault = 0.5f * (kParticleRadiusMin + kParticleRadiusMax);
    static constexpr float kParticleRadiusStep = (kParticleRadiusMax - kParticleRadiusMin) / 16.0f;
    struct Visual;
    std::array<std::unique_ptr<Visual>, NodeCount> visuals;
    States states{};
    int lengthPreset = 0, gravityPreset = 0;
    bool includeBase = true;
    double peakKinetic = 0;
    vitru::EntitySample sampleDiagnostics() const;
    void openDiagnostics();
    void adjustDiagnostics(int direction);
    ParticleActuator3D draftDrive{};
    int slot = 1, axis = 0, subIndex = 0;
    std::string status;
    std::filesystem::path project;
    bool occupied = false, confirmLoad = false;
    void refreshSlot();
    void loadAssembly(WorkspaceServices&);
    void saveAssembly();
    void preview();
    void resetPose();
    void adjustPreview(int direction);
    void adjustJoint(int direction);
    void adjustPhysics(int direction);
    void adjustSub(int direction);
    bool editing() const;
    int rowCount() const;
    struct Target { double x = 0, y = 0, radius = 0, depth = 1; };
    std::array<Target, NodeCount> targets{};
    TheArbiter* arbiter = nullptr;
    int skeleton = 0;
    int row = 0, selected = Master, candidate = Base;
    bool armed = false, picked = false, panel = false, loadRequested = false;
    Page page = Page::Skeleton;
    ParticleJoint3D draft{};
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
