#ifndef VITRUGEN_LINKED_PARTICLES_WORKSPACE_H
#define VITRUGEN_LINKED_PARTICLES_WORKSPACE_H

#include "TheArbiter.h"
#include "TextEntry.h"
#include "ViewPort.h"
#include "IWorkspace.h"
#include "LinkedParticleAsset.h"
#include "componentDamage.h"
#include <glm/glm.hpp>
#include <array>
#include <memory>

namespace vitru { struct StaticParticleAsset; struct EntitySample; struct LinkedSandbox; }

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
    bool handleProjectKey(unsigned char key);
    const ViewPort::ObjExportPanelData* projectOperationPanel() const;
    // Resolved contacts, in order, on the workspace thread during preview.
    std::uint64_t nextImpactId() const { return damage.nextImpact(); }
    bool submitImpact(int node, double energyKJ, std::uint64_t id);
    const vitru::SimulationEvents& simulationEvents() const { return damage.events(); }
    bool assignNodeAsset(const vitru::StaticParticleAsset&, WorkspaceServices&);

private:
    using DisplayMode = vitru::LinkedDisplay;
    enum class Page { Skeleton, Joint, Mesh, Configure, Preview, Physics, SubLink, Diagnostics, Damage, Cases, StateManager, StatePose, Tracking, Transitions, StatePreview, Suspension, LegMapping, Sandbox, Gait };
    enum ConfigurationRow {
        ZPositionRow, YPositionRow, SaveProjectRow, ClearAssetRow, MultibodyRow,
        SuspensionRow, BehaviorRow, EquipmentRow, OperatorRow, SandboxRow, ConfigurationRowCount
    };
    enum class PendingAction { None, ReplaceDraft, Clear, DeleteState, ResetPose, DiscardPose, DiscardSuspension, DiscardGait };
    enum SkeletonRow {
        SelectParticleRow, LoadMeshRow, ClearMeshRow,
        RadiusRow, DisplayModeRow, CageRow, ChildNodeRow, PhysicsRow, PreviewRow, ReturnRow, SkeletonRowCount
    };

    // Match SINGLE_PARTICLE's 64-cell, +/-1 world and 16 radius steps.
    static constexpr float kParticleRadiusMax = 0.5f * (2.0f / 64.0f);
    static constexpr float kParticleRadiusMin = 0.25f * kParticleRadiusMax;
    static constexpr float kParticleRadiusDefault = 0.5f * (kParticleRadiusMin + kParticleRadiusMax);
    static constexpr float kParticleRadiusStep = (kParticleRadiusMax - kParticleRadiusMin) / 16.0f;
    std::unique_ptr<vitru::LinkedSandbox> sandbox;
    vitru::LegPair suspensionDraft{}, mappingBackup{};
    int legMask = 3, strokeCm = 0, mappingReturn = 8;
    double actualStroke = 0;
    bool suspensionDirty = false, mappingWasDirty = false;
    bool suspensionPage() const { return page == Page::Suspension || page == Page::LegMapping; }
    void sampleSuspension();
    void tuneSuspension(int direction);
    void suspensionCommand(WorkspaceServices&);
    struct WalkPreview {
        vitru::GaitSettings config;
        vitru::GaitFrame frame;
        States rest{};
        std::array<glm::vec3,2> soles{};
        int source = 0;
        bool running = false, changed = false, valid = false;
        double phase = 0, duration = 0, scale = 100;
        std::string problem;
    } walk;
    void openWalk(bool play);
    void validateWalk();
    void sampleWalk();
    void tuneWalk(int d);
    void walkCommand(WorkspaceServices&);
    void drawWalk(glm::vec3 origin) const;
    struct Visual;
    using VisualSet = std::array<std::array<std::unique_ptr<Visual>, vitru::handCases>, MaxNodes>;
    VisualSet visuals{};
    int caseSlot = 0;
    int shownSlot(int id) const;
    Visual* visual(int id) const;
    void adjustCase(int d);
    enum class StateNameEdit { None, Create, Rename };
    StateNameEdit stateNameEdit = StateNameEdit::None;
    int behaviorIndex = 0, creationMode = 0;
    bool previewFromTracking = false;
    vitru::BehaviorPose poseDraft;
    const vitru::IdleSettings& tracking() const { return behaviors[behaviorIndex].tracking; }
    std::string stateLabel() const;
    void finishStateName(std::string id);
    void applyPose(int index, bool draftPose = false);
    void startStatePreview();
    void manageState(WorkspaceServices&);
    void poseCommand(WorkspaceServices&);
    void adjustPose(int d);
    void poseParticle(int id);
    bool hasLinks() const;
    void adjustIdle(int d);
    struct IdlePreview {
        bool running = false, yawTrack = false, pitchTrack = false, haveMouse = false;
        bool cockpit = false;
        int x = 0, y = 0;
        float yawHold = 0, pitchHold = 0;
        float3 headDirection{0,0,1};
        float yaw = 0, pitch = 0, heading = 0, quiet = 0, time = 0;
        float pelvisNeutral = 0;
        vitru::PelvisTurn waist;
    } aim;
    bool pelvisYawMode() const;
    bool pelvisYawReady() const;
    float3 sightAxis() const;
    void tickIdle(float dt);
    void drawReticle(int width, int height) const;
    float angle(int id, int axis) const;
    void clearCase(int id, int slot);
    States states{};
    vitru::ComponentDamage damage;
    int testKJ = 250, pathMode = 0, historyOffset = 0;
    float3 traceStart{}, traceHit{};
    double flashSeconds = 0;
    void openDamage();
    void adjustDamage(int direction);
    void testImpact();
    void restoreDamage();
    bool canHit() const;
    bool usable(int id) const;
    void damagePanel(WorkspacePresentation& p) const;
    int lengthPreset = 0, gravityPreset = 0;
    bool includeBase = true;
    double peakKinetic = 0;
    vitru::EntitySample sampleDiagnostics() const;
    void openDiagnostics();
    void adjustDiagnostics(int direction);
    ParticleActuator3D draftDrive{};
    vitru::RevoluteAxes draftAxes{};
    int previewAxis = 0;
    bool jogging = false;
    int axis = 0, subIndex = 0;
    std::string status;
    std::filesystem::path project;
    PendingAction pending = PendingAction::None;
    bool loadMode = false, focusValue = false, dirty = false, hasSelection = false;
    int projectIndex = 0;
    std::vector<vitru::LinkedProjectEntry> catalog;
    std::string activeName;
    TextEntrySession naming;
    void markDraft() { dirty = true; }
    void resetAssemblySession();
    void refreshCatalog();
    void openProject(WorkspaceServices&);
    void saveAssembly(bool saveAs = false);
    struct ProjectOperation;
    std::unique_ptr<ProjectOperation> operation;
    void beginProjectSave(const std::string& id);
    void advanceProjectOperation(WorkspaceServices&);
    void closeProjectOperation();
    void failProjectOperation(const std::string& error);
    void queueProjectMesh(WorkspaceServices&);
    int attachedNode(int direction = 0) const;
    void clearMesh(int id);
    void preview();
    void resetPose();
    void adjustPreview(int direction);
    void adjustJoint(int direction);
    void adjustPhysics(int direction);
    void adjustSub(int direction);
    bool editing() const;
    int rowCount() const;
    struct Target { double x = 0, y = 0, radius = 0, depth = 1; };
    std::array<Target, MaxNodes> targets{};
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
