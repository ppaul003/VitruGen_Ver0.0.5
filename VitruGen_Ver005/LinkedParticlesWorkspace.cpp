#include "renderer_Euclid.h"
#include "LinkedParticlesWorkspace.h"
#include "LinkedSandbox.h"
#include "Camera.h"
#include "ViewPort.h"
#include "StaticParticleAssetIO.h"
#include "particleRotation.cuh"
#include "particleDiagnostics.h"
#include "linkedImpact.h"
#include <glm/gtc/quaternion.hpp>
#include <stdexcept>
#include "Grid3DSelection.h"
#include <GL/freeglut.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
#include <chrono>
#include <cctype>

using namespace std;
using namespace glm;

namespace {
    using Action = WorkspaceInputAction;
    using Layer = TheArbiter::ApplicationLayer;
    using glm::vec3;

    constexpr const char* modes[] = { "MS_TEST", "FRAME_Z50" };

    enum MenuCommand { 
        PickNode = 100, 
        Load = 200, 
        Clear, 
        Edit, 
        Show, 
        Cancel, 
        OpenPreview, 
        OpenPhysics, 
        SaveRig, 
        ResetRig,
        BackPanel,
        Commit,
        OpenDiagnostics,
        ClearPeak,
        OpenDamage,
        TestHit,
        RestoreDamage
    };

    constexpr double lengthScales[] = { 1, 10, 100, 1000 };
    constexpr double gravityLevels[] = { 9.80665, 1.62, 0 };
    constexpr const char* gravityLabels[] = { "EARTH", "MOON", "ZERO G" };

    string reading(double x) {
        char text[32];
        snprintf(text, sizeof(text), "%.4g", x);
        return text;
    }

    string xyz(const glm::dvec3& v) {
        return reading(v.x) + " / " + reading(v.y) + " / " + reading(v.z);
    }

    const char* componentLabel(vitru::Component group) {
        constexpr const char* labels[] = {"BODY","HEAD","LEFT ARM","RIGHT ARM","LEFT LEG","RIGHT LEG","PLATFORM"};
        return labels[int(group)];
    }

    const char* groupLabel(int node, vitru::LinkedSkeleton skeleton) {
        return componentLabel(vitru::damageGroup(node, skeleton));
    }

    constexpr const char* paths[] = {"DIRECT", "+X", "-X", "+Y", "-Y", "+Z", "-Z"};

    string eventText(const vitru::SimulationEvent& e, const vitru::LinkedParticleAsset& rig) {
        constexpr const char* names[] = {
            "IMPACT","DEFLECTED","ABSORBED","OVERLOAD","DEPLETED","RECOVERED",
            "DAMAGE","DESTROYED","DETACHED","IMMOBILIZED","UNIT LOST","REPAIRED","RESET","MISS"
        };
        string line = "#" + to_string(e.sequence) + "  " + names[int(e.kind)];
        using K = vitru::EventKind;
        if (e.kind == K::Detached || e.kind == K::Destroyed || e.kind == K::Repaired)
            line += string("  ") + componentLabel(e.group);
        else if (e.node >= 0 && e.node < rig.nodeCount())
            line += string("  ") + rig.nodes[e.node].name;
        if (e.energyKJ > 0) line += "  " + reading(e.energyKJ) + " kJ";
        return line;
    }

    string distanceLabel(float value) {
        char text[32];
        snprintf(text, sizeof(text), "%.3f", value);
        return text;
    }

    string radiusLabel(float value) {
        char text[32];
        snprintf(text, sizeof(text), "%.4f", value);
        return text;
    }

    vec3 asVec(float3 a) { 
        return { a.x,a.y,a.z }; 
    }

    float& component(float3& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : v.z; }
    float& component(vitru::Vec3& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : v.z; }

    string unitLabel(float value, JointKind3D kind) {
        if (kind == JointKind3D::Fixed) return "FIXED";
        if (kind == JointKind3D::Prismatic) return distanceLabel(value);
        return std::to_string(int(round(value / vgjoint::rad))) + " DEG";
    }

    const char* jointNames[] = { "FIXED","REVOLUTE","PRISMATIC" };
    const char* shapeNames[] = { "SPHERE","ELLIPSOID","CAPSULE Y" };
    const char* axes[] = { "X","Y","Z" };

    void line(vec3 a, vec3 b) {
        glBegin(GL_LINES);
        glVertex3f(a.x, a.y, a.z);
        glVertex3f(b.x, b.y, b.z);
        glEnd();
    }

    void marker(vec3 p, vec3 color, float size) {
        glPointSize(size);
        glColor3f(color.x, color.y, color.z);
        glBegin(GL_POINTS);
        glVertex3f(p.x, p.y, p.z);
        glEnd();
    }
}

struct LinkedParticlesWorkspace::Visual {
    string name;
    float sourceRadius = 0;
    bool fill = false;
    EuclidRenderer::ParticleMesh base;

    struct Attachment {
        EuclidRenderer::ParticleMesh mesh;
        vitru::SubLinkPreviewPose pose{};
        float scale = 1;
    };

    array<Attachment, vitru::kSubLinkSlotCount> links;
    vector<vitru::SubLinkDefinition> definitions;

    static unique_ptr<Visual> upload(const vitru::StaticParticleAsset& asset, EuclidRenderer& renderer) {
        auto model = make_unique<Visual>();
        model->name = asset.name;
        model->sourceRadius = asset.collision.radius;
        model->fill = asset.anchor.fitMode == vitru::ParticleFitMode::Fill;

        if (!asset.validate() || !(model->sourceRadius > 0) || !isfinite(model->sourceRadius) ||
            !renderer.uploadStaticMesh(asset, model->base)) return {};

        model->definitions = asset.subLinks;
        for (auto& link : model->definitions) {
            auto& part = model->links.at(link.slotIndex);
            if (link.attachment && !renderer.uploadStaticMesh(*link.attachment, part.mesh)) return {};
            part.scale = link.meshScale;
            link.attachment.reset(); // VBO and immutable VSPA bytes already retained
        }
        return model;
    }

    void draw(EuclidRenderer& renderer, float radius, bool selected, bool wireframe, bool restPose) const {
        // Keep the authored fit and uniformly scale the full VSPA assembly,
        // including attachment pivot/center offsets, about the particle center.
        const float ratio = radius / sourceRadius;
        glPushMatrix();
        glScalef(ratio, ratio, ratio);
        // Dense Marching Cubes triangle outlines cover surface shading when
        // selected. Keep the normal filled material pass; highlight wireframe
        // only in wireframe mode. The node selection ring is drawn separately.
        renderer.drawLinkedMesh(base, sourceRadius, fill, 1.0f, selected && wireframe, wireframe);
        for (const auto& def : definitions) {

            const auto& link = links[def.slotIndex];
            const auto pose = vitru::evaluateSubLinkPreview(def, restPose ? vitru::SubLinkPreviewPose{} : link.pose);
            const auto& t = pose.centerOffset;
            const auto& m = pose.motionRotationDegrees;
            const auto& r = pose.restRotationDegrees;

            glPushMatrix();
            glTranslatef(t.x, t.y, t.z);
            glRotatef(m.z, 0, 0, 1);
            glRotatef(m.y, 0, 1, 0);
            glRotatef(m.x, 1, 0, 0);
            glRotatef(r.z, 0, 0, 1);
            glRotatef(r.y, 0, 1, 0);
            glRotatef(r.x, 1, 0, 0);

            renderer.drawLinkedMesh(link.mesh, sourceRadius, false, link.scale, false, wireframe);
            glPopMatrix();
        }
        glPopMatrix();
    }
};

// All workers own their inputs. Only the main thread updates the popup, uploads
// GL meshes, or swaps the staged assembly into the workspace.
struct LinkedParticlesWorkspace::ProjectOperation {
    enum class Phase { Manifest, Mesh, Upload, Save, Done };
    Phase phase = Phase::Done;
    ViewPort::ObjExportPanelData panel;
    string id;
    filesystem::path folder;
    bool saving = false;
    vitru::LinkedSkeleton expected = vitru::LinkedSkeleton::MsTest;
    unique_ptr<vitru::LinkedParticleAsset> staged;
    VisualSet replacement{};
    int slot = 0;
    unique_ptr<vitru::StaticParticleAsset> mesh;
    int next = 0, completed = 0, total = 0;
    chrono::steady_clock::time_point tick = chrono::steady_clock::now();
    std::future<vitru::LinkedParticleAsset> manifestJob;
    std::future<vitru::StaticParticleAsset> meshJob;
    std::future<void> saveJob;

    explicit ProjectOperation(string name, bool save) : id(std::move(name)), saving(save) {
        panel.mode = ViewPort::ObjExportPanelMode::WORKING;
        panel.titleText = saving ? "VITRUGEN LINKED_PARTICLE PROJECT SAVE" : "VITRUGEN LINKED_PARTICLE PROJECT LOAD";
        panel.progressLabel = saving ? "Saving:" : "Loading:";
        panel.operationLabel = saving ? "Linked project save" : "Linked project load";
        panel.indeterminateProgress = true;
        panel.logLines.push_back("[VLPA] " + id);
    }
};

LinkedParticlesWorkspace::LinkedParticlesWorkspace() = default;

void LinkedParticlesWorkspace::resetAssemblySession() {
    behaviorIndex = creationMode = 0;
    stateNameEdit = StateNameEdit::None;
    poseDraft.clear();
    pending = PendingAction::None;
    status.clear();
    resetPose();
    damage = {};
    flashSeconds = 0;
    historyOffset = subIndex = 0;
    peakKinetic = 0;
    includeBase = true;
    targets = {};
    loadRequested = false;
    select(Master);
    armed = picked = panel = hasSelection = false;
}
LinkedParticlesWorkspace::~LinkedParticlesWorkspace() = default;

bool LinkedParticlesWorkspace::initialize(WorkspaceServices & s) {
    arbiter = s.arbiter;
    project = s.projectRoot.empty() ? filesystem::current_path() : s.projectRoot;
    return arbiter != nullptr;
}

bool LinkedParticlesWorkspace::active() const { return arbiter && arbiter->isActiveWorkspace(); }

void LinkedParticlesWorkspace::camera(WorkspaceServices & s) const {
    if (!s.camera || !arbiter) return;
    const auto mode = arbiter->isDomainSelection() ? CameraProcessor::CAM_STANDARD_3D_ORBIT :
        armed ? CameraProcessor::CAM_SINGLE_PARTICLE_WORKPLANE_LOCKED :
        CameraProcessor::CAM_SINGLE_PARTICLE_ORBIT_CLOSE;
    if (s.camera->getBehaviorMode() != mode) s.camera->setBehaviorMode(mode);
}

void LinkedParticlesWorkspace::enter(WorkspaceServices & s) {
    arbiter = s.arbiter;
    focusValue = false;
    status.clear();
    refreshCatalog();
    row = 0;
    camera(s);
}

void LinkedParticlesWorkspace::exit(WorkspaceServices&) {
    sandbox.reset();
    operation.reset(); // Futures join before destroying any staged GL resources.
    armed = picked = panel = loadRequested = false;
    page = Page::Skeleton;
    resetPose();
    damage = {};
    flashSeconds = 0;
    pending = PendingAction::None;
    targets = {};
}

void LinkedParticlesWorkspace::shutdown() {
    sandbox.reset();
    operation.reset();
    visuals = {};
    naming.reset();
    stateNameEdit = StateNameEdit::None;
    for (auto& node : nodes) { node.bundle.reset(); node.alternatives = {}; }
}

void LinkedParticlesWorkspace::update(const WorkspaceFrameContext& frame, WorkspaceServices& s) {
    if (operation) {
        advanceProjectOperation(s);
        return;
    }
    if (active() && page == Page::Sandbox) {
        sandbox->update(frame.deltaTime);
        return;
    }
    if (active() && page == Page::Gait) {
        if (walk.running && frame.deltaTime > 0 && std::isfinite(frame.deltaTime)) {
            walk.phase += (std::min)(.1, double(frame.deltaTime))/walk.duration;
            if (walk.phase >= 1.) {
                if (walk.config.loop) walk.phase -= std::floor(walk.phase);
                else { walk.phase = 1.; walk.running = false; }
            }
            sampleWalk();
        }
        return;
    }
    if (active() && page == Page::StatePreview) {
        if (aim.running && frame.deltaTime > 0) tickIdle(std::min(float(frame.deltaTime), .05f));
        return;
    }
    if (!active() || (page != Page::Preview && page != Page::SubLink &&
        page != Page::Diagnostics && page != Page::Damage)) return;
    damage.advance(frame.deltaTime);
    if (flashSeconds > 0 && frame.deltaTime > 0) flashSeconds -= frame.deltaTime;
    if (!damage.destroyed()) vitru::LinkedParticleAsset::advance(states, frame.deltaTime);
    if (page == Page::Diagnostics) {
        const auto sample = sampleDiagnostics();
        if (sample.valid) peakKinetic = (std::max)(peakKinetic, sample.kinetic());
    }
}

void LinkedParticlesWorkspace::refreshCatalog() {
    const auto prior = projectIndex < int(catalog.size()) ? catalog[projectIndex].folder : string();
    string error;
    catalog = vitru::linkedProjects(project, error);
    projectIndex = 0;
    for (int i = 0; i < int(catalog.size()); i++)
        if (catalog[i].folder == prior) projectIndex = i;
    if (!error.empty()) status = "Catalog failed: " + error.substr(0, 42);
}

void LinkedParticlesWorkspace::saveAssembly(bool saveAs) {
    pending = PendingAction::None;
    status.clear();
    naming.beginAssetName("PROJECT NAME", saveAs || !vitru::validLinkedName(activeName)
        ? string() : activeName, vitru::kLinkedNameLimit);
}

bool LinkedParticlesWorkspace::handleProjectKey(unsigned char key) {
    if (operation) {
        const auto lowered = static_cast<unsigned char>(std::tolower(key));
        if (operation->phase == ProjectOperation::Phase::Done &&
            (lowered == 'e' || lowered == 'q' || key == 13 || key == 27))
            closeProjectOperation();
        return true;
    }
    if (!naming.isActive()) return false;
    const auto action = naming.handleRawKey(key);
    if (action == TextEntryAction::Committed) {
        const auto id = naming.getNormalizedText();
        naming.reset();
        if (stateNameEdit != StateNameEdit::None) finishStateName(id);
        else beginProjectSave(id);
    }
    else if (action == TextEntryAction::Cancelled) {
        naming.reset();
        status = stateNameEdit != StateNameEdit::None ? "State name cancelled" : "Save cancelled";
        stateNameEdit = StateNameEdit::None;
    }
    else if (action == TextEntryAction::Rejected) status = naming.getStatusMessage();
    else status.clear();
    return true;
}

const ViewPort::ObjExportPanelData* LinkedParticlesWorkspace::projectOperationPanel() const {
    return operation ? &operation->panel : nullptr;
}

void LinkedParticlesWorkspace::failProjectOperation(const string& error) {
    auto& job = *operation;
    job.phase = ProjectOperation::Phase::Done;
    job.panel.mode = ViewPort::ObjExportPanelMode::FAILED;
    job.panel.indeterminateProgress = false;
    job.panel.logLines.push_back("[ERROR] " + error);
    job.panel.logLines.push_back(job.saving ? "[VLPA] Save failed" : "[VLPA] Previous workspace retained");
    job.panel.statusText = "E / Q: Close";
    status = (job.saving ? "Save failed: " : "Load failed: ") + error.substr(0, 44);
    // Discard staged GPU resources on the GL thread.
    job.replacement = {};
    job.staged.reset();
    job.mesh.reset();
}

void LinkedParticlesWorkspace::closeProjectOperation() {
    const bool retryName = operation->saving && operation->panel.mode == ViewPort::ObjExportPanelMode::FAILED;
    const auto id = operation->id;
    operation.reset();
    if (retryName) naming.beginAssetName("PROJECT NAME", id, vitru::kLinkedNameLimit);
}

void LinkedParticlesWorkspace::beginProjectSave(const string& id) {
    operation = make_unique<ProjectOperation>(id, true);
    auto& job = *operation;
    job.phase = ProjectOperation::Phase::Save;
    job.panel.statusText = "Writing project and embedded VSPA files";
    job.panel.logLines.push_back("[VLPA] Validating and staging authored rest pose");
    try {
        // A user can only update the project they opened, never an unrelated folder.
        const bool replace = id == activeName;
        job.saveJob = std::async(std::launch::async,
            [asset = static_cast<const vitru::LinkedParticleAsset&>(*this), root = project, id, replace]() {
                string error;
                if (!vitru::saveLinkedProject(asset, root, id, replace, error)) throw runtime_error(error);
            });
    }
    catch (const exception& e) { failProjectOperation(e.what()); }
}

void LinkedParticlesWorkspace::openProject(WorkspaceServices&) {
    if (dirty && pending != PendingAction::ReplaceDraft) {
        pending = PendingAction::ReplaceDraft;
        return;
    }
    pending = PendingAction::None;
    if (!loadMode) {
        static_cast<vitru::LinkedParticleAsset&>(*this) = vitru::LinkedParticleAsset(static_cast<vitru::LinkedSkeleton>(skeleton));
        visuals = {};
        activeName.clear();
        dirty = false;
        resetAssemblySession();
        arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION);
        row = ZPositionRow;
        return;
    }
    if (projectIndex < 0 || projectIndex >= int(catalog.size())) return;
    const auto entry = catalog[projectIndex];
    operation = make_unique<ProjectOperation>(entry.folder, false);
    auto& job = *operation;
    job.folder = project / "OUTPUT" / "LINKED_PARTICLES" / job.id;
    job.expected = entry.skeleton;
    job.phase = ProjectOperation::Phase::Manifest;
    job.panel.statusText = "Reading and validating project";
    job.panel.logLines.push_back("[VLPA] Reading skeleton, joints and embedded asset dependencies");
    try {
        job.manifestJob = std::async(std::launch::async, [folder = job.folder, expected = job.expected]() {
            vitru::LinkedParticleAsset staged(expected);
            string error;
            if (!vitru::readLinkedFolder(folder, staged, error)) throw runtime_error(error);
            if (staged.skeletonType() != expected) throw runtime_error("Skeleton changed on disk");
            return staged;
        });
    }
    catch (const exception& e) { failProjectOperation(e.what()); }
}

void LinkedParticlesWorkspace::queueProjectMesh(WorkspaceServices& s) {
    auto& job = *operation;
    const auto& nodes = job.staged->nodes;
    while (job.next < job.staged->nodeCount() && !nodes[job.next].mesh(job.slot)) {
        if (++job.slot == vitru::handCases) { job.slot = 0; ++job.next; }
    }
    if (job.next == job.staged->nodeCount()) {
        // Commit only after every node has been successfully uploaded.
        static_cast<vitru::LinkedParticleAsset&>(*this) = std::move(*job.staged);
        visuals.swap(job.replacement);
        job.replacement = {};
        job.staged.reset();
        activeName = job.id;
        dirty = false;
        skeleton = int(skeletonType());
        resetAssemblySession();
        arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION);
        row = MultibodyRow;
        camera(s);
        job.panel.progressPercent = 100;
        job.panel.mode = ViewPort::ObjExportPanelMode::COMPLETE;
        job.panel.logLines.push_back("[VLPA] Skeleton, joints, meshes and sub-links ready");
        job.panel.statusText = "E / Q: Continue";
        job.phase = ProjectOperation::Phase::Done;
        return;
    }
    const auto& node = nodes[job.next];
    auto folder = job.folder / (job.slot ? "cases" : "particles") / to_string(job.next);
    if (job.slot) folder /= to_string(job.slot);
    const auto path = folder / node.mesh(job.slot)->manifest;
    job.panel.statusText = "Reading node " + to_string(job.completed + 1) + " / " + to_string(job.total);
    job.panel.logLines.push_back("[VSPA] Reading " + string(node.name));
    job.phase = ProjectOperation::Phase::Mesh;
    job.meshJob = std::async(std::launch::async, [path, name = string(node.name)]() {
        vitru::StaticParticleAsset asset;
        vitru::StaticAssetOperationReport report;
        if (!vitru::readStaticParticleSource(path, asset, report)) {
            string error = "VSPA error at " + name;
            if (!report.errors.empty()) error += ": " + report.errors.front();
            throw runtime_error(error);
        }
        return asset;
    });
}

void LinkedParticlesWorkspace::advanceProjectOperation(WorkspaceServices& s) {
    auto& job = *operation;
    using Phase = ProjectOperation::Phase;
    using Mode = ViewPort::ObjExportPanelMode;
    if (job.phase == Phase::Done) return;
    const auto now = chrono::steady_clock::now();
    if (now - job.tick >= chrono::milliseconds(100)) {
        job.panel.spinnerFrame = (job.panel.spinnerFrame + 1) % 4;
        job.tick = now;
    }
    auto ready = [](auto& future) {
        return future.valid() && future.wait_for(chrono::milliseconds(0)) == future_status::ready;
    };
    try {
        if (job.phase == Phase::Manifest && ready(job.manifestJob)) {
            job.staged = make_unique<vitru::LinkedParticleAsset>(job.manifestJob.get());
            for (const auto& node : job.staged->nodes)
                for (int k = 0; k < vitru::handCases; ++k) if (node.mesh(k)) ++job.total;
            job.panel.indeterminateProgress = false;
            job.panel.progressPercent = 0;
            job.panel.logLines.push_back("[VLPA] Validated " + string(job.staged->name()) +
                " - " + to_string(job.total) + " mesh nodes");
            queueProjectMesh(s);
        }
        else if (job.phase == Phase::Mesh && ready(job.meshJob)) {
            job.mesh = make_unique<vitru::StaticParticleAsset>(job.meshJob.get());
            job.panel.statusText = "Uploading node " + to_string(job.completed + 1) + " / " + to_string(job.total);
            job.phase = Phase::Upload;
            // Let the next idle/display cycle present this stage before GL work.
        }
        else if (job.phase == Phase::Upload) {
            const auto& node = job.staged->nodes[job.next];
            if (!s.renderer || !(job.replacement[job.next][job.slot] = Visual::upload(*job.mesh, *s.renderer)))
                throw runtime_error(string("GPU upload failed at ") + node.name);
            job.mesh.reset();
            job.completed++;
            job.panel.logLines.push_back("[GPU] Ready: " + string(node.name));
            job.panel.progressPercent = 100 * job.completed / job.total;
            if (++job.slot == vitru::handCases) { job.slot = 0; ++job.next; }
            queueProjectMesh(s);
        }
        else if (job.phase == Phase::Save && ready(job.saveJob)) {
            job.saveJob.get();
            // Persistence completed before changing editor state.
            dirty = false;
            activeName = job.id;
            status = "Saved " + job.id + " (rest pose)";
            refreshCatalog();
            loadMode = true;
            for (int i = 0; i < int(catalog.size()); i++)
                if (catalog[i].folder == job.id) projectIndex = i;
            job.panel.indeterminateProgress = false;
            job.panel.progressPercent = 100;
            job.panel.mode = Mode::COMPLETE;
            job.panel.statusText = "E / Q: Close";
            job.panel.logLines.push_back("[VLPA] Project and embedded assets saved");
            job.phase = Phase::Done;
        }
    }
    catch (const exception& e) { failProjectOperation(e.what()); }
}

int LinkedParticlesWorkspace::attachedNode(int direction) const {
    const int count = nodeCount();
    const int step = direction < 0 ? -1 : 1;
    for (int k = 0; k < count; k++) {
        const int id = (selected + direction + k * step + 2 * count) % count;
        if (nodes[id].enabled && nodes[id].mesh(nodes[id].defaultCase)) return id;
    }
    return -1;
}

void LinkedParticlesWorkspace::clearMesh(int id) {
    clearCase(id, nodes[id].defaultCase);
}

int LinkedParticlesWorkspace::shownSlot(int id) const {
    return page == Page::Cases && id == selected ? caseSlot : nodes[id].defaultCase;
}

LinkedParticlesWorkspace::Visual* LinkedParticlesWorkspace::visual(int id) const {
    return visuals[id][shownSlot(id)].get();
}

void LinkedParticlesWorkspace::clearCase(int id, int slot) {
    visuals[id][slot].reset();
    nodes[id].mesh(slot).reset();
    nodes[id].alignment[slot] = {};
    nodes[id].chooseFallback();
    markDraft();
}

void LinkedParticlesWorkspace::resetPose() {
    states = {};
    jogging = false;
    aim = {};
    for (auto& slots : visuals)
        for (auto& v : slots) if (v) for (auto& link : v->links) link.pose = {};
}

void LinkedParticlesWorkspace::preview() {
    page = Page::Preview;
    panel = true;
    row = 0;
    pending = PendingAction::None;
}

bool LinkedParticlesWorkspace::editing() const {
    return page == Page::Joint || page == Page::Mesh || page == Page::Configure;
}

bool LinkedParticlesWorkspace::takeNodeLoad() {
    const bool requested = loadRequested;
    loadRequested = false;
    return requested;
}

bool LinkedParticlesWorkspace::assignNodeAsset(const vitru::StaticParticleAsset & asset, WorkspaceServices & s) {
    if (!active() || !picked || (page != Page::Skeleton && page != Page::Cases) || !s.renderer ||
        !asset.validate() || !isfinite(asset.collision.radius) || 
        asset.collision.radius <= 0) return false;

    auto bundle = vitru::captureVspa(asset);
    if (!bundle) return false;

    auto model = Visual::upload(asset, *s.renderer);
    if (!model) return false;

    auto& node = nodes[selected];
    // First successful load adopts the asset radius unless the user already
    // set it. Subsequent mesh replacements and CLEAR MESH retain node settings.
    if (!node.radiusConfigured) {
        node.radius = clamp(asset.collision.radius, kParticleRadiusMin, kParticleRadiusMax);
        node.radiusConfigured = true;
    }

    // Seed a fresh node only. Replacements and saved VLPA overrides own their proxy.
    if (!node.mesh(node.defaultCase) && node.kind == CollisionKind3D::Sphere && node.scale.x == 1.f &&
        node.scale.y == 1.f && node.scale.z == 1.f) {
        using Shape = vitru::CollisionProxy::Shape;
        node.kind = asset.collision.shape == Shape::Capsule ? CollisionKind3D::Capsule :
            asset.collision.shape == Shape::Ellipsoid ? CollisionKind3D::Ellipsoid : CollisionKind3D::Sphere;
        const auto& a = asset.collision.scale;
        node.scale = make_float3(a.x, a.y, a.z);
    }
    markDraft();
    const int slot = shownSlot(selected);
    node.mesh(slot) = move(bundle);
    visuals[selected][slot] = move(model);
    node.chooseFallback();
    return true;
}

void LinkedParticlesWorkspace::cycleChild(int direction) {
    const int count = nodeCount();
    const int start = candidate < 0 ? (direction > 0 ? -1 : 0) : candidate;
    for (int n = 1; n <= count; n++) {
        const int i = (start + n * direction + 2 * count) % count;
        if (nodes[i].parent == selected) { 
            candidate = i; 
            return; 
        }
    }
    candidate = -1;
}

string LinkedParticlesWorkspace::childDirection(int id) const {
    if (id < 0) return "NONE";
    if (isPlatform(id)) return "TO BASE";
    string name = nodes[id].name;
    replace(name.begin(), name.end(), ' ', '_');
    return "TO " + name;
}

void LinkedParticlesWorkspace::select(int id) {
    selected = id;
    previewAxis = int(nodes[id].offset.axis);
    jogging = false;
    candidate = 0;
    cycleChild(1);
    if (id == Master) candidate = skeletonType() == vitru::LinkedSkeleton::MsTest ? int(Base) : int(Z50Pelvis);
    armed = false;
    picked = hasSelection = true;
    row = 0;
    page = Page::Skeleton;
}

void LinkedParticlesWorkspace::startEdit(int id) {
    if (id <= Master || id >= nodeCount() || !nodes[nodes[id].parent].enabled) return;
    selected = nodes[id].parent;
    previewAxis = int(nodes[selected].offset.axis);
    candidate = id;
    draft = nodes[id].offset;
    draftDrive = nodes[id].drive;
    draftAxes = nodes[id].revoluteAxes();
    page = Page::Joint;
    panel = true;
    row = 0;
}

int LinkedParticlesWorkspace::rowCount() const {
    if (arbiter->isDomainSelection()) return 3;
    if (arbiter->isWorkspaceConfiguration()) return ConfigurationRowCount;
    switch (page) {
    case Page::Cases: return 11;
    case Page::Suspension: return 12;
    case Page::LegMapping: return 11;
    case Page::Gait: return 13;
    case Page::StateManager: return 11;
    case Page::StatePose: return 12;
    case Page::Tracking: return 12;
    case Page::Joint: return 4;
    case Page::Mesh: return 5;
    case Page::Configure: return 10;
    case Page::Physics: return 7;
    case Page::Preview: return 10;
    case Page::Damage: return 9;
    case Page::Diagnostics: return 7;
    case Page::SubLink: return 7;
    default: return SkeletonRowCount;
    }
}

bool LinkedParticlesWorkspace::available(int i) const {
    if (arbiter->isDomainSelection()) return i != 2 || !loadMode || !catalog.empty();
    if (arbiter->isWorkspaceConfiguration()) {
        switch (i) {
        case ZPositionRow: case YPositionRow: case SaveProjectRow: case MultibodyRow: return true;
        case ClearAssetRow: return attachedNode() >= 0;
        case SuspensionRow:
        case SandboxRow: return skeletonType() == vitru::LinkedSkeleton::FrameZ50 &&
            vitru::linkedProgress(*this).multibody;
        // Editors are reserved until their data can be authored.
        case BehaviorRow: return nodes[Chest].enabled && nodes[Head].enabled;
        case EquipmentRow: case OperatorRow:
        default: return false;
        }
    }

    const auto& node = nodes[selected];
    if (page == Page::Gait) return true;
    if (page == Page::LegMapping) return i == 0 || i >= 5;
    if (page == Page::Suspension) {
        using Mode = vitru::SuspensionMode;
        if (i < 2 || i >= 10) return true;
        for (int k = 0; k < 2; ++k) {
            if (!(legMask & (1 << k))) continue;
            const auto mode = suspensionDraft[k].mode;
            if (mode == Mode::Off) continue;
            if (i >= 5 && i <= 7 && mode == Mode::Passive) continue;
            return true;
        }
        return false;
    }
    if (page == Page::StateManager) {
        if (i == 1) return behaviors.size() < vitru::maxBehaviors && nextBehaviorId < 1000000000;
        if (i == 2 || i == 3) return behaviorIndex != 0;
        if (i == 6) return skeletonType() == vitru::LinkedSkeleton::FrameZ50;
        return true;
    }
    if (page == Page::Tracking) {
        if (i == 9) return skeletonType() == vitru::LinkedSkeleton::FrameZ50;
        if (i == 3 && pelvisYawMode()) return false; // no timer-driven follow
        return true;
    }
    if (page == Page::StatePose) {
        if (i == 1 || i == 2) return selected != Master && node.offset.kind != JointKind3D::Fixed;
        if (i >= 3 && i <= 8) {
            if (!hasLinks()) return false;
            const auto& def = visual(selected)->definitions[subIndex];
            if (i >= 4 && i <= 6)
                return def.jointType == vitru::SubLinkJointType::Revolute && def.axisLimits[i-4].enabled;
            if (i == 7) return def.jointType == vitru::SubLinkJointType::Slide;
            if (i == 8) return available(4) || available(5) || available(6) || available(7);
        }
        return true;
    }
    if (page == Page::Skeleton) {
        if (i == ClearMeshRow) return visual(selected) != nullptr;
        if (i == ChildNodeRow) return node.hardpoint() || candidate >= 0;
    }
    else if (page == Page::Cases) {
        return i < 2 || i == 10 || visual(selected);
    }
    else if (page == Page::Configure) {
        if (i == 0 && isPlatform(candidate)) return false;
        if (i >= 2 && i <= 4 && draft.kind == JointKind3D::Revolute)
            return draftAxes[draft.axis].enabled;
        if (i >= 1 && i <= 4) return draft.kind != JointKind3D::Fixed;
    }
    else if (page == Page::Physics) {
        if (i == 5) return !isPlatform(selected);
        if (i >= 2 && i <= 4) return node.kind == CollisionKind3D::Ellipsoid ||
            (i == 2 && node.kind == CollisionKind3D::Capsule);
    }
    else if (page == Page::Damage) {
        if (i == 3) return canHit();
        if (i == 4) return !damage.destroyed();
        if (i == 5) return !damage.destroyed() && !isPlatform(selected) &&
            damage.integrity(vitru::damageGroup(selected, skeletonType())) < 100;
        if (i == 7) return damage.events().size() > 0;
    }
    else if (page == Page::Diagnostics) {
        if (i == 1) return usable(selected) && node.offset.kind != JointKind3D::Fixed;
        if (i == 4) return isPlatform(Base) && nodes[Base].enabled;
    }
    else if (page == Page::Preview) {
        if (i == 1) return usable(selected) && node.offset.kind != JointKind3D::Fixed;
        if (i == 2) return usable(selected) && visual(selected) && !visual(selected)->definitions.empty();
        if (i == 4) return vitru::validLinkedName(activeName);
    }
    else if (page == Page::SubLink) {
        const auto& def = visual(selected)->definitions[subIndex];
        if (i >= 1 && i <= 3) return def.jointType == vitru::SubLinkJointType::Revolute && def.axisLimits[i - 1].enabled;
        if (i == 4) return def.jointType == vitru::SubLinkJointType::Slide;
    }

    return true;
}
void LinkedParticlesWorkspace::moveRow(int d) {
    focusValue = false;
    const int count = rowCount();
    do { row = (row + d + count) % count; } while (!available(row));
}
void LinkedParticlesWorkspace::back(WorkspaceServices & s) {
    if (active() && page == Page::Gait) {
        panel = true;
        walk.running = false;
        if (walk.changed && pending != PendingAction::DiscardGait) {
            pending = PendingAction::DiscardGait;
            status = "Q again: discard gait edits    [12]: Commit";
            return;
        }
        pending = PendingAction::None;
        page = Page::StateManager;
        row = 6;
        applyPose(behaviorIndex);
        return;
    }
    if (active() && suspensionPage()) {
        panel = true;
        if (page == Page::LegMapping) {
            suspensionDraft = mappingBackup;
            suspensionDirty = mappingWasDirty;
            strokeCm = 0;
            page = Page::Suspension;
            row = available(mappingReturn) ? mappingReturn : 0;
            sampleSuspension();
            return;
        }
        if (suspensionDirty && pending != PendingAction::DiscardSuspension) {
            pending = PendingAction::DiscardSuspension;
            status = "Q again: discard suspension draft    [11]: commit";
            return;
        }
        pending = PendingAction::None;
        resetPose();
        page = Page::Skeleton;
        arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION);
        row = SuspensionRow;
        picked = panel = false;
        camera(s);
        return;
    }
    if (page == Page::StatePose && pending == PendingAction::DiscardPose) {
        pending = PendingAction::None;
        poseDraft = behaviors[behaviorIndex].pose;
    }
    if (pending == PendingAction::ReplaceDraft) {
        pending = PendingAction::None;
        arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION);
        row = SaveProjectRow;
        camera(s);
        return;
    }
    if (pending != PendingAction::None) { pending = PendingAction::None; return; }
    if (focusValue) { focusValue = false; return; }

    if (arbiter->isDomainSelection()) {
        arbiter->requestReturnToGlobalShell(TheArbiter::WorkspaceDomain::GRID_3D);
    }
    else if (arbiter->isWorkspaceConfiguration()) {
        arbiter->setApplicationLayer(Layer::DOMAIN_SELECTION);
        refreshCatalog();
        row = available(2) ? 2 : 1;
    }
    else if (page != Page::Skeleton) {
        panel = true;
        if (page == Page::StatePose || page == Page::Tracking) {
            if (page == Page::StatePose && poseDraft != behaviors[behaviorIndex].pose) {
                pending = PendingAction::DiscardPose;
                status = "Q again: discard pose draft    [11]: commit";
                return;
            }
            row = page == Page::StatePose ? 4 : 5;
            page = Page::StateManager;
            applyPose(behaviorIndex);
        }
        else if (page == Page::StateManager) {
            resetPose();
            select(selected);
            row = BehaviorRow;
            panel = picked = false;
            arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION);
            camera(s);
        }
        else if (page == Page::Cases) { page = Page::Skeleton; row = ChildNodeRow; }
        else if (page == Page::Configure) { page = Page::Mesh; row = 3; }
        else if (page == Page::Mesh) { page = Page::Joint; row = 3; }
        else if (page == Page::SubLink) { page = Page::Preview; row = 2; }
        else if (page == Page::Diagnostics) { page = Page::Preview; row = 8; }
        else if (page == Page::Damage) { page = Page::Preview; row = 9; flashSeconds = 0; }
        else {
            row = page == Page::Physics ? PhysicsRow : page == Page::Preview ? PreviewRow : ChildNodeRow;
            page = Page::Skeleton;
            resetPose();
            damage = {};
            flashSeconds = 0;
        }
    }
    else if (panel) panel = false;
    else if (picked || armed) picked = armed = false;
    else { 
        arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION); 
        row = MultibodyRow; pending = PendingAction::None;
    }
    camera(s);
}

string LinkedParticlesWorkspace::stateLabel() const {
    const auto& current = behaviors[behaviorIndex];
    return "STATE_" + to_string(current.id) + " / " + current.name;
}

void LinkedParticlesWorkspace::finishStateName(string id) {
    for (auto& c : id) c = char(std::toupper(static_cast<unsigned char>(c)));
    const bool create = stateNameEdit == StateNameEdit::Create;
    bool unique = vitru::validBehaviorName(id);
    for (const auto& other : behaviors)
        if (other.name == id && (create || other.id != behaviors[behaviorIndex].id)) unique = false;
    if (!unique) {
        naming.beginAssetName("STATE NAME", id, 24);
        status = "Invalid or duplicate state name";
        return;
    }
    stateNameEdit = StateNameEdit::None;
    if (create) {
        vitru::BehaviorState item;
        item.id = nextBehaviorId++;
        item.inheritIdle = creationMode == 0;
        if (creationMode == 2) item.pose = resolvedPose(behaviorIndex);
        item.tracking = behaviors[creationMode == 2 ? behaviorIndex : 0].tracking;
        behaviors.push_back(std::move(item));
        behaviorIndex = int(behaviors.size()) - 1;
    }
    behaviors[behaviorIndex].name = id;
    markDraft();
    row = 0;
    applyPose(behaviorIndex);
    status = (create ? "Created " : "Renamed ") + stateLabel();
}

void LinkedParticlesWorkspace::applyPose(int index, bool draftPose) {
    resetPose();
    const auto& pose = draftPose ? poseDraft : behaviors[index].pose;
    vitru::BehaviorPose resolved;
    if (behaviors[index].inheritIdle) resolved = behaviors.front().pose;
    for (const auto& v : pose) resolved[v.first] = v.second;
    states = jointPose(resolved);
    for (int i = 0; i < nodeCount(); ++i) {
        auto* v = visual(i);
        if (!v || !nodes[i].enabled) continue;
        for (const auto& def : v->definitions) {
            auto& link = v->links[def.slotIndex].pose;
            for (int k = 0; k < 4; ++k) {
                auto it = resolved.find({i, int(def.slotIndex), k});
                if (it == resolved.end()) continue;
                if (k == 3) link.slide = it->second;
                else component(link.rotationDegrees, k) = it->second;
            }
            link = vitru::clampSubLinkPreviewPose(def, link);
        }
    }
}

void LinkedParticlesWorkspace::openWalk(bool play) {
    walk = WalkPreview{};
    walk.source = behaviorIndex;
    // IDLE is never converted into a movement state. Reuse WALKING when
    // present, otherwise stage its inherited pose without mutating the table.
    if (!behaviorIndex) for (int i=1; i<int(behaviors.size()); ++i)
        if (behaviors[i].name == "WALKING") { walk.source=i; break; }
    walk.config = behaviors[walk.source].gait;
    walk.scale = vitru::LinkedSandbox::metersPerUnit * arbiter->sandboxScale();
    applyPose(walk.source);
    walk.rest = states;
    page = Page::Gait;
    panel = true;
    row = 0;
    validateWalk();
    walk.running = play && walk.valid;
}

void LinkedParticlesWorkspace::sampleWalk() {
    walk.frame = vitru::gaitFrame(walk.config,walk.phase);
    if (!solveGait(states,walk.rest,walk.config,walk.frame,walk.scale)) {
        walk.running = walk.valid = false;
        walk.problem = "IK LIMIT: Shorten step or reduce clearance";
        states = walk.rest;
    }
}

void LinkedParticlesWorkspace::validateWalk() {
    walk.valid = walk.running = false;
    walk.phase = 0;
    states = walk.rest;
    walk.problem = "Check both leg chains and local X hinges";
    const auto rest = evaluate(make_float3(0.f),walk.rest);
    for (int side=0; side<2; ++side) {
        const int foot = side ? Z50RightFoot : Z50LeftFoot;
        for (int j=foot-3; j<=foot; ++j) {
            const auto axis = nodes[j].revoluteAxes()[0];
            if (!nodes[j].enabled || !axis.enabled || !(axis.maxSpeed>0)) return;
        }
        const auto& n = nodes[foot];
        const auto shape = n.collision(rest[foot]);
        const auto q = rest[foot].orientation;
        using Box = vitru::LinkedSandbox;
        Box::Part p{Box::vectorOf(rest[foot].center),Box::vectorOf(vgrotation::axes(shape,n.radius)),
            glm::normalize(Box::Q(q.w,q.x,q.y,q.z)),shape.kind,n.radius};
        walk.soles[side] = vec3(p.offset+p.rotation*p.support(glm::conjugate(p.rotation)*Box::V(0,-1,0)));
    }
    if (std::abs(walk.soles[0].y-walk.soles[1].y)*walk.scale > .005) {
        walk.problem = "Level both foot colliders in the starting pose";
        return;
    }
    // Find the slowest hinge over the whole cycle, then scale one common
    // clock. Clamping individual joints during playback would slide the feet.
    constexpr int samples = 240;
    double seconds = 120./walk.config.stepsPerMinute;
    States previous{}, current{};
    for (int k=0; k<=samples; ++k) {
        const auto frame = vitru::gaitFrame(walk.config,double(k)/samples);
        if (!solveGait(current,walk.rest,walk.config,frame,walk.scale)) {
            walk.problem = "IK LIMIT at " + to_string(k*100/samples) + "%: Check reach / X limits";
            return;
        }
        if (k) for (int j=Z50LeftThigh; j<=Z50RightFoot; ++j) {
            const auto axis = nodes[j].offset.axis;
            const double delta = current[j].atAxis(0,axis).position-previous[j].atAxis(0,axis).position;
            seconds = (std::max)(seconds,1.02*samples*std::abs(delta)/nodes[j].revoluteAxes()[0].maxSpeed);
        }
        previous = current;
    }
    walk.duration = seconds;
    walk.valid = true;
    walk.problem.clear();
    sampleWalk();
}

void LinkedParticlesWorkspace::tuneWalk(int d) {
    auto& g = walk.config;
    if (row == 0) {
        if (!walk.valid) return;
        if (walk.phase >= 1.) {
            walk.phase=0;
            sampleWalk();
            if (!walk.valid) return;
        }
        walk.running = !walk.running;
        return;
    }
    if (row == 1 || row == 2) {
        walk.running = false;
        walk.phase = row == 2 ? 0. : std::clamp(walk.phase+.01*d,0.,1.);
        if (walk.valid) sampleWalk();
        return;
    }
    switch (row) {
    case 3: g.loop = !g.loop; break;
    case 4: g.backward = !g.backward; break;
    case 5: g.rightFirst = !g.rightFirst; break;
    case 6: g.stepCm = std::clamp(g.stepCm+10*d,10,400); break;
    case 7: g.clearanceCm = std::clamp(g.clearanceCm+5*d,5,120); break;
    case 8: g.crouchCm = std::clamp(g.crouchCm+5*d,5,80); break;
    case 9: g.stepsPerMinute = std::clamp(g.stepsPerMinute+5*d,10,120); break;
    case 10: g.doubleSupport = std::clamp(g.doubleSupport+5*d,0,50); break;
    default: return;
    }
    walk.changed = true;
    validateWalk();
}

void LinkedParticlesWorkspace::walkCommand(WorkspaceServices& s) {
    if (row == 12) { back(s); return; }
    pending = PendingAction::None;
    if (row != 11) {
        if (row <= 5) tuneWalk(row==1 ? 0 : 1);
        return;
    }
    if (!walk.valid) { status = walk.problem; return; }
    if (!walk.source) {
        if (behaviors.size() >= vitru::maxBehaviors || nextBehaviorId >= 1000000000) {
            status = "State table full";
            return;
        }
        vitru::BehaviorState item;
        item.id = nextBehaviorId++;
        item.name = "WALKING";
        item.inheritIdle = true;
        item.tracking = behaviors.front().tracking;
        behaviors.push_back(std::move(item));
        walk.source = int(behaviors.size())-1;
    }
    behaviorIndex = walk.source;
    walk.config.authored = true;
    behaviors[behaviorIndex].gait = walk.config;
    walk.changed = false;
    markDraft();
    back(s);
    status = "Gait committed to " + behaviors[behaviorIndex].name + "    [10]: Save As";
}

void LinkedParticlesWorkspace::drawWalk(vec3 origin) const {
    const auto& g = walk.config;
    const float meter = 1.f / float(walk.scale);
    const float scroll = g.loop ? float(walk.frame.progress) : 0.f;
    const float floorY = origin.y + walk.soles[0].y;
    const float spacing = g.loop ? .005f*g.stepCm : 1.f;
    const float shift = std::fmod(scroll,spacing);
    glPushAttrib(GL_ENABLE_BIT | GL_CURRENT_BIT | GL_LINE_BIT | GL_POINT_BIT);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_LIGHTING);
    glDisable(GL_TEXTURE_2D);
    glDisable(GL_POINT_SPRITE_ARB);
    glDisable(GL_VERTEX_PROGRAM_POINT_SIZE_NV);
    glColor3f(.24f,.38f,.48f);
    glBegin(GL_LINES);
    for (int i=-5; i<=5; ++i) {
        glVertex3f(origin.x+i*meter,floorY,origin.z-6*meter);
        glVertex3f(origin.x+i*meter,floorY,origin.z+6*meter);
    }
    for (int i=-int(6/spacing); i<=int(6/spacing); ++i) {
        const float z = origin.z + (i*spacing-shift)*meter;
        glVertex3f(origin.x-5*meter,floorY,z);
        glVertex3f(origin.x+5*meter,floorY,z);
    }
    glEnd();
    glDisable(GL_DEPTH_TEST);
    glLineWidth(2);
    glPointSize(8);
    for (int side=0; side<2; ++side) {
        const vec3 base = origin + walk.soles[side];
        auto vertex = [&](const vitru::GaitFrame& f, int cycle) {
            glVertex3f(base.x,base.y+meter*float(f.lift[side]),
                base.z+meter*float(f.footZ[side]+cycle*.02*g.stepCm-scroll));
        };
        if (side) glColor3f(1,.69f,.19f);
        else glColor3f(.18f,.88f,1);
        const int copies = g.loop ? 1 : 0;
        for (int i=-copies; i<=copies; ++i) {
            glBegin(GL_LINE_STRIP);
            for (int k=0; k<=80; ++k) vertex(vitru::gaitFrame(g,k/80.),i);
            glEnd();
        }
        if (side != walk.frame.swing) glColor3f(.34f,1,.6f);
        glBegin(GL_POINTS);
        vertex(walk.frame,0);
        glEnd();
    }
    glPopAttrib();
}

void LinkedParticlesWorkspace::startStatePreview() {
    if (page != Page::StatePreview) previewFromTracking = page == Page::Tracking;
    page = Page::StatePreview;
    applyPose(behaviorIndex);
    aim.yaw = aim.yawHold = angle(Chest, 1);
    aim.pitch = aim.pitchHold = angle(Chest, 0);
    if (pelvisYawMode()) aim.pelvisNeutral = angle(Z50Pelvis,1);
    aim.running = true;
    panel = false;
}

void LinkedParticlesWorkspace::manageState(WorkspaceServices& s) {
    switch (row) {
    case 0: adjust(1, s); break;
    case 1: case 2:
        stateNameEdit = row == 1 ? StateNameEdit::Create : StateNameEdit::Rename;
        naming.beginAssetName("STATE NAME", row == 1 ? string() : behaviors[behaviorIndex].name, 24);
        break;
    case 3:
        if (pending != PendingAction::DeleteState) {
            pending = PendingAction::DeleteState;
            status = "E again: delete " + stateLabel() + "    Q: Cancel";
            return;
        }
        pending = PendingAction::None;
        behaviors.erase(behaviors.begin() + behaviorIndex);
        behaviorIndex = row = 0;
        applyPose(0);
        markDraft();
        break;
    case 4:
        page = Page::StatePose;
        poseDraft = behaviors[behaviorIndex].pose;
        poseParticle(selected);
        break;
    case 5: page = Page::Tracking; row = 0; break;
    case 6: openWalk(false); break;
    case 7:
        if (behaviors[behaviorIndex].gait.authored) openWalk(true);
        else startStatePreview();
        break;
    case 8: case 9: saveAssembly(row == 9); break;
    case 10: back(s); break;
    }
}

bool LinkedParticlesWorkspace::hasLinks() const {
    return visual(selected) && !visual(selected)->definitions.empty();
}

void LinkedParticlesWorkspace::poseParticle(int id) {
    selected = id;
    previewAxis = int(nodes[id].offset.axis);
    row = subIndex = 0;
    jogging = false;
}

void LinkedParticlesWorkspace::adjustPose(int d) {
    const auto& joint = nodes[selected].offset;
    if (row == 0) {
        int id = selected;
        do { id = (id + d + nodeCount()) % nodeCount(); } while (!nodes[id].enabled);
        poseParticle(id);
    }
    else if (row == 1) {
        adjustPreview(d);
        if (!jogging && joint.kind == JointKind3D::Revolute) return;
        auto& q = states[selected].atAxis(previewAxis, joint.axis);
        q.position = q.target;
        const int k = joint.kind == JointKind3D::Prismatic ? 3 : previewAxis;
        poseDraft[{selected, -1, k}] = q.target;
    }
    else if (row >= 3 && row <= 7) {
        const auto& model = *visual(selected);
        if (row == 3) {
            const int n = int(model.definitions.size());
            subIndex = (subIndex + d + n) % n;
            return;
        }
        const auto& def = model.definitions[subIndex];
        auto& p = visual(selected)->links[def.slotIndex].pose;
        const int k = row - 4;
        if (k == 3) p.slide += d * .001f;
        else component(p.rotationDegrees, k) += float(d);
        p = vitru::clampSubLinkPreviewPose(def, p);
        poseDraft[{selected, int(def.slotIndex), k}] = k == 3 ? p.slide : component(p.rotationDegrees, k);
    }
}

void LinkedParticlesWorkspace::poseCommand(WorkspaceServices& s) {
    const auto& joint = nodes[selected].offset;
    if (row == 0 || row == 3) { adjustPose(1); return; }
    if (row == 1) {
        if (joint.kind == JointKind3D::Revolute) jogging = !jogging;
        else adjustPose(1);
        return;
    }
    if (row == 2) {
        const int k = joint.kind == JointKind3D::Prismatic ? 3 : previewAxis;
        poseDraft.erase({selected, -1, k});
    }
    else if (row >= 4 && row <= 8) {
        const auto slot = int(visual(selected)->definitions[subIndex].slotIndex);
        for (int k = 0; k < 4; ++k)
            if (row == 8 || row == k + 4) poseDraft.erase({selected, slot, k});
    }
    else if (row == 9) {
        if (pending != PendingAction::ResetPose) {
            pending = PendingAction::ResetPose;
            status = "E again: clear this pose's overrides    Q: Cancel";
            return;
        }
        pending = PendingAction::None;
        poseDraft.clear();
    }
    else if (row == 10) {
        auto& current = behaviors[behaviorIndex];
        current.pose = poseDraft;
        current.tracking.authored = true;
        markDraft();
        status = "Pose committed to " + current.name + "    Save project to keep";
        back(s);
        return;
    }
    else if (row == 11) { back(s); return; }
    applyPose(behaviorIndex, true);
}

void LinkedParticlesWorkspace::adjustIdle(int d) {
    auto& idle = behaviors[behaviorIndex].tracking;
    switch (row) {
    case 0: idle.width = std::clamp(idle.width + d, 5, 60); break;
    case 1: idle.height = std::clamp(idle.height + d, 5, 45); break;
    case 2: idle.edge = std::clamp(idle.edge + d, 50, 100); break;
    case 3: idle.delayMs = std::clamp(idle.delayMs + d * 50, 0, 2000); break;
    case 4: idle.turnRate = std::clamp(idle.turnRate + d * 5, 5, 180); break;
    case 5: idle.follow = !idle.follow; break;
    case 6: idle.arm = (idle.arm + d + 4) % 4; break;
    case 7: idle.sway = std::clamp(idle.sway + d, 0, 5); break;
    case 8: idle.period = std::clamp(idle.period + d, 2, 12); break;
    case 9: idle.pelvisYaw = !idle.pelvisYaw; break;
    default: return;
    }
    idle.authored = true;
    markDraft();
}

float LinkedParticlesWorkspace::angle(int id, int k) const {
    return states[id].atAxis(k, nodes[id].offset.axis).position / vgjoint::rad;
}

bool LinkedParticlesWorkspace::pelvisYawMode() const {
    return skeletonType() == vitru::LinkedSkeleton::FrameZ50 && tracking().pelvisYaw;
}

bool LinkedParticlesWorkspace::pelvisYawReady() const {
    if (!pelvisYawMode()) return false;
    const auto& p = nodes[Z50Pelvis];
    const auto axes = p.revoluteAxes();
    // Root yaw is about COM/MASTER's centerline. A displaced pivot would
    // translate the lower body as it counter-rotates. Keep that rig in the
    // original controller until pivot compensation is implemented.
    return p.enabled && p.parent == Master && p.motion == ParticleMotion3D::Kinematic &&
        axes[1].enabled && axes[1].maxSpeed > 0 &&
        std::abs(p.offset.joint.x) < 1.e-5f && std::abs(p.offset.joint.z) < 1.e-5f &&
        (!axes[2].enabled || std::abs(angle(Z50Pelvis,2)) < .001f);
}

float3 LinkedParticlesWorkspace::sightAxis() const {
    if (const auto* model = visual(Head)) {
        for (const auto& def : model->definitions)
            for (const auto& e : def.emitters)
                if (e.enabled && e.type == vitru::SubLinkEmitterType::Spawn) {
                    const auto link = vitru::evaluateSubLinkPreview(def, {});
                    return vitru::linkedEmitter(ParticlePose3D{}, 1.f, link, e).direction;
                }
    }
    return make_float3(0,0,1);
}

void LinkedParticlesWorkspace::tickIdle(float dt) {
    const auto& idle = tracking();
    constexpr float rad = vgjoint::rad;
    aim.time += dt;
    aim.quiet += dt;
    const auto limits = nodes[Chest].revoluteAxes();
    auto drive = [&](int k, float degrees) {
        const auto& axis = limits[k];
        if (!axis.enabled) return 0.f;
        auto& state = states[Chest].atAxis(k, nodes[Chest].offset.axis);
        state.target = std::clamp(degrees * rad, axis.lower, axis.upper);
        return state.target / rad;
    };
    const bool z50 = skeletonType() == vitru::LinkedSkeleton::FrameZ50;
    if (pelvisYawMode()) {
        if (pelvisYawReady() && (aim.yawTrack || aim.waist.following)) {
            const auto axis = nodes[Z50Pelvis].revoluteAxes()[1];
            const double desired = double(aim.yaw)-aim.yawHold;
            aim.waist.advance(desired, aim.pelvisNeutral-axis.upper/rad,
                aim.pelvisNeutral-axis.lower/rad, axis.maxSpeed/rad,
                idle.turnRate, idle.follow, dt);
            aim.heading = float(aim.waist.torso);
            auto& q = states[Z50Pelvis].atAxis(1,nodes[Z50Pelvis].offset.axis);
            // Apply the two coordinated targets in the same tick so that
            // the planted lower body does not lag the counter-rotation.
            q.position = q.target = std::clamp(float((aim.pelvisNeutral-aim.waist.twist())*rad),
                axis.lower,axis.upper);
            if (!aim.waist.following && std::abs(desired-aim.waist.torso)<.001)
                aim.yawTrack = false;
        }
    }
    else {
        const float want = aim.yaw - aim.heading;
        const float local = drive(1, aim.yawTrack ? want : aim.yawHold);
        const float twist = angle(Chest,1);
        const bool caught = std::abs(want - twist) < .05f;
        if (z50 && idle.follow && aim.yawTrack) {
            // Turn on reaching a stop. Once centered, unwind at a speed the
            // chest can cancel so that the sight stays on the original bearing.
            const bool limit = std::abs(want - local) > .01f && std::abs(local - twist) < .05f;
            if (limit || (caught && aim.quiet * 1000 >= idle.delayMs)) {
                float speed = float(idle.turnRate);
                if (!limit && limits[1].enabled) speed = std::min(speed, limits[1].maxSpeed / rad);
                aim.heading += std::clamp(want, -speed * dt, speed * dt);
                drive(1, aim.yaw - aim.heading);
            }
        }
        aim.yawHold = twist;
        if (caught && (!idle.follow || !z50 || std::abs(want) < .05f)) aim.yawTrack = false;
    }
    if (aim.pitchTrack) {
        aim.pitchHold = drive(0, aim.pitch);
        if (std::abs(aim.pitchHold - angle(Chest,0)) < .1f) aim.pitchTrack = false;
    }
    const float sway = idle.sway * sinf(6.2831853f * aim.time / idle.period);
    drive(0, aim.pitchHold + (aim.pitchTrack ? 0.f : sway));

    // Directional IK: optimize the end direction about each enabled local
    // hinge, transporting the axis through the same Z/Y/X order as FK.
    const float yaw = (aim.yaw - aim.heading) * rad, pitch = aim.pitch * rad;
    const float3 target = make_float3(sinf(yaw)*cosf(pitch), -sinf(pitch), cosf(yaw)*cosf(pitch));
    auto solve = [&](int end, float3 axis) {
        if (!nodes[end].enabled) return;
        auto work = states;
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = end; i != Chest && i > Master; i = nodes[i].parent) {
                const auto config = nodes[i].revoluteAxes();
                for (int k = 0; k < 3; ++k) {
                    const auto& c = config[k];
                    if (!c.enabled) continue;
                    auto& q = work[i].atAxis(k, nodes[i].offset.axis).position;
                    const float initial = q;
                    const auto pose = evaluate(make_float3(0.f), work);
                    const auto parent = pose[nodes[i].parent].orientation;
                    glm::quat basis(parent.w, parent.x, parent.y, parent.z);
                    for (int j = 2; j > k; --j) if (config[j].enabled)
                        basis = basis * glm::angleAxis(work[i].atAxis(j, nodes[i].offset.axis).position,
                            asVec(vgjoint::direction(j)));
                    const vec3 hinge = basis * asVec(vgjoint::direction(k));
                    const vec3 from = asVec(vgrotation::rotate(pose[end].orientation, axis));
                    const vec3 to = asVec(target);
                    const float x = glm::dot(from,to) - glm::dot(from,hinge)*glm::dot(to,hinge);
                    const float y = glm::dot(hinge,glm::cross(from,to));
                    if (x*x + y*y > 1.e-8f) {
                        const float best = initial + atan2f(y,x);
                        q = std::clamp(best, c.lower, c.upper);
                        if (best < c.lower || best > c.upper) {
                            // Crossing the wrap can make the opposite stop closer.
                            if (cosf(best-c.lower) > cosf(best-c.upper)) q = c.lower;
                            else q = c.upper;
                        }
                    }
                    states[i].atAxis(k,nodes[i].offset.axis).target = q;
                }
            }
        }
    };
    const auto sight = sightAxis();
    solve(Head, sight);
    for (int side = 0; side < 2; ++side) {
        if (!(idle.arm & (1 << side))) continue;
        int hand = z50 ? (side ? int(Z50LeftHand) : int(Z50RightHand)) :
            (side ? int(LeftHand) : int(RightHand));
        if (!nodes[hand].enabled) hand = nodes[hand].parent;
        if (hand > Master) solve(hand, make_float3(0,0,1));
    }
    vitru::LinkedParticleAsset::advance(states, dt);
    aim.headDirection = vgrotation::rotate(evaluate(make_float3(0.f),states)[Head].orientation,sight);
}

void LinkedParticlesWorkspace::drawReticle(int w, int h) const {
    const auto& idle = tracking();
    const float rad = vgjoint::rad;
    float sx = tanf(idle.width * rad), sy = tanf(idle.height * rad);
    const float scale = .34f * std::min(w/sx, h/sy);
    const float x = scale*sx, y = scale*sy;
    const float dy = angle(Chest,1), dp = angle(Chest,0);
    const auto view = glm::inverse(glm::quat(glm::radians(vec3(dp,dy,0))));
    auto point = [&](vec3 dir, bool sight) {
        const auto v = view * dir;
        const float z = std::max(.001f, v.z);
        const float u = std::clamp(-scale*v.x/z,-x,x), b = std::clamp(scale*v.y/z,-y,y);
        if (sight) {
            glColor3f(1,.77f,.22f);
            glBegin(GL_LINE_LOOP);
            for (int j=0; j<24; ++j) glVertex2f(u+7*cosf(15*j*rad),b+7*sinf(15*j*rad));
            glEnd();
        }
        else {
            glColor3f(1,.27f,.25f);
            glBegin(GL_LINES);
            glVertex2f(u-11,b); glVertex2f(u+11,b);
            glVertex2f(u,b-11); glVertex2f(u,b+11);
            glEnd();
        }
    };
    glUseProgram(0);
    glDisable(GL_DEPTH_TEST); glDisable(GL_LIGHTING); glDisable(GL_TEXTURE_2D);
    glMatrixMode(GL_PROJECTION); glLoadIdentity();
    glOrtho(-w*.5,w*.5,-h*.5,h*.5,-1,1);
    glMatrixMode(GL_MODELVIEW); glLoadIdentity();
    glLineWidth(2);
    glColor3f(.35f,1,.75f);
    for (int side : {-1,1}) {
        glBegin(GL_LINE_STRIP);
        glVertex2f(side*x*.88f,y); glVertex2f(side*x,y*.85f);
        glVertex2f(side*x,-y*.85f); glVertex2f(side*x*.88f,-y);
        glEnd();
    }
    const float yaw = (aim.yaw-aim.heading)*rad, pitch = aim.pitch*rad;
    point(asVec(aim.headDirection),true);
    point(vec3(sinf(yaw)*cosf(pitch),-sinf(pitch),cosf(yaw)*cosf(pitch)),false);
}

void LinkedParticlesWorkspace::adjustCase(int d) {
    if (!row) caseSlot = (caseSlot + vitru::handCases + d) % vitru::handCases;
    if (row < 3 || row > 8) return;
    auto& c = nodes[selected].alignment[caseSlot];
    const bool pos = row < 6;
    float& v = component(pos ? c.position : c.degrees, (row - 3) % 3);
    const float lim = pos ? 1.f : 180.f;
    v = std::clamp(v + d * (pos ? kOffsetStep : 1.f), -lim, lim);
    markDraft();
}

void LinkedParticlesWorkspace::adjustJoint(int d) {
    if (row == 0) {
        draft.kind = JointKind3D((int(draft.kind) + d + 3) % 3);
        draft.upper = draft.kind == JointKind3D::Fixed ? 0.f : draft.kind == JointKind3D::Revolute ? 90.f * vgjoint::rad : .025f;
        draft.lower = -draft.upper;
        draftDrive.maxSpeed = draft.kind == JointKind3D::Prismatic ? .05f : 90.f * vgjoint::rad;
        if (draft.kind == JointKind3D::Revolute &&
            !draftAxes[0].enabled && !draftAxes[1].enabled && !draftAxes[2].enabled)
            draftAxes[draft.axis].enabled = true;
    }
    else if (row == 1) draft.axis = (int(draft.axis) + d + 3) % 3;
    else if (row <= 4) {
        const bool rev = draft.kind == JointKind3D::Revolute;
        const float step = rev ? vgjoint::rad : .001f, extent = rev ? 180.f * step : 1.f;
        auto& a = draftAxes[draft.axis];
        auto& lower = rev ? a.lower : draft.lower;
        auto& upper = rev ? a.upper : draft.upper;
        auto& speed = rev ? a.maxSpeed : draftDrive.maxSpeed;
        if (row == 2) lower = clamp(lower + d * step, -extent, 0.f);
        if (row == 3) upper = clamp(upper + d * step, 0.f, extent);
        if (row == 4) speed = clamp(speed + d * step, step, extent * 2);
    }
    else if (row < 8) {
        auto& value = component(draft.restDegrees, row - 5);
        value = std::clamp(value + d, -180.f, 180.f);
    }
}

void LinkedParticlesWorkspace::adjustPhysics(int d) {
    auto& n = nodes[selected];
    if (row < 6) markDraft();
    if (row == 0) {
        const float steps[] = { 1.f,10.f,100.f,1000.f };
        n.mass = clamp(n.mass + d * steps[axis], 1.f, 1.e8f);
    }
    else if (row == 1) n.kind = CollisionKind3D((int(n.kind) + d + 3) % 3);
    else if (row <= 4) {
        auto& v = component(n.scale, row - 2);
        v = std::clamp(v + .05f * d, .25f, 1.f);
    }
    else if (row == 5) n.passiveKJ = std::clamp(n.passiveKJ + 10*d, 0, 400);
}

void LinkedParticlesWorkspace::adjustPreview(int d) {
    if (row == 0) {
        int i = selected;
        do { i = (i + d + nodeCount()) % nodeCount(); } while (!nodes[i].enabled);
        const auto previous = page;
        select(i);
        if (previous == Page::Preview) preview();
        else page = previous;
    }

    else if (row == 1) {
        const auto& node = nodes[selected];
        const auto& joint = node.offset;
        if (joint.kind == JointKind3D::Revolute) {
            const auto config = node.revoluteAxes();
            if (!jogging) {
                do { previewAxis = (previewAxis + d + 3) % 3; } while (!config[previewAxis].enabled);
                return;
            }
            const auto& a = config[previewAxis];
            auto& q = states[selected].atAxis(previewAxis, joint.axis);
            q.target = clamp(q.target + d * vgjoint::rad, a.lower, a.upper);
        }
        else {
            auto& target = states[selected].target;
            target = vgjoint::limit(joint, target + d * .001f);
        }
    }

}

vitru::EntitySample LinkedParticlesWorkspace::sampleDiagnostics() const {
    const vitru::DiagnosticSettings settings{ lengthScales[lengthPreset], gravityLevels[gravityPreset], includeBase };
    if (damage.events().size() == 0) return vitru::measureEntity(*this, states, settings);
    auto live = static_cast<const vitru::LinkedParticleAsset&>(*this);
    for (int i = 0; i < nodeCount(); ++i)
        if (damage.detached(i, skeletonType())) live.nodes[i].enabled = false;
    return vitru::measureEntity(live, states, settings);
}

void LinkedParticlesWorkspace::openDiagnostics() {
    page = Page::Diagnostics;
    panel = true;
    row = 0;
    peakKinetic = 0;
}

void LinkedParticlesWorkspace::adjustDiagnostics(int d) {
    if (row <= 1) adjustPreview(d);
    else if (row == 2) {
        lengthPreset = (lengthPreset + d + 4) % 4;
        peakKinetic = 0;
    }
    else if (row == 3) gravityPreset = (gravityPreset + d + 3) % 3;
    else if (row == 4) {
        includeBase = !includeBase;
        peakKinetic = 0;
    }
}

bool LinkedParticlesWorkspace::usable(int id) const {
    return id >= 0 && id < nodeCount() && nodes[id].enabled && !damage.destroyed() && !damage.detached(id, skeletonType());
}

bool LinkedParticlesWorkspace::canHit() const {
    return !isPlatform(selected) && usable(selected);
}

void LinkedParticlesWorkspace::openDamage() {
    page = Page::Damage;
    panel = true;
    row = historyOffset = 0;
    if (isPlatform(selected)) {
        select(Master);
        page = Page::Damage;
    }
}

void LinkedParticlesWorkspace::restoreDamage() {
    damage.restore();
    row = historyOffset = 0;
    flashSeconds = 0;
}

void LinkedParticlesWorkspace::adjustDamage(int d) {
    if (row == 0) {
        int i = selected;
        do { i = (i + d + nodeCount()) % nodeCount(); } while (isPlatform(i) || !nodes[i].enabled);
        select(i);
        page = Page::Damage;
        flashSeconds = 0;
    }
    else if (row == 1) testKJ = std::clamp(testKJ + d*50, 50, 2500);
    else if (row == 2) {
        pathMode = (pathMode + d + 7) % 7;
        flashSeconds = 0;
    }
    else if (row == 4) damage.setEnabled(!damage.enabled());
    else if (row == 7) historyOffset = std::clamp(historyOffset+d,0,int(damage.events().size())-1);
}

void LinkedParticlesWorkspace::testImpact() {
    if (!canHit()) return;
    const auto poses = evaluate({},states);
    const auto id = damage.nextImpact();
    int hit = selected;
    traceHit = traceStart = poses[selected].center;
    if (pathMode) {
        // Start outside the assembled rig. The ray may intercept a different part.
        const float sign = pathMode % 2 ? 1.f : -1.f;
        const auto direction = vgjoint::direction((pathMode-1)/2);
        float reach = 0;
        for (int i = 0; i < nodeCount(); ++i)
            if (nodes[i].enabled) reach = (std::max)(reach,
                length(poses[i].center - traceHit) + nodes[i].radius);
        traceStart = traceHit - sign * (reach + .01f) * direction;
        const auto contact = vitru::traceLinked(*this,poses,damage,traceStart,traceHit);
        hit = contact.node;
        if (hit >= 0) traceHit = contact.point;
    }
    if (hit < 0) {
        damage.miss(id);
        historyOffset = 0;
        flashSeconds = 0;
    }
    else if (submitImpact(hit,testKJ,id)) flashSeconds = .55;
}

bool LinkedParticlesWorkspace::submitImpact(int node, double energyKJ, std::uint64_t id) {
    if (!active() || (page != Page::Preview && page != Page::Diagnostics &&
        page != Page::Damage && page != Page::SubLink)) return false;
    if (!damage.hitNode(*this,node,energyKJ,id)) return false;
    historyOffset = 0;
    flashSeconds = 0;
    if (page == Page::SubLink && !usable(selected)) {
        page = Page::Preview;
        row = 0;
    }
    for (int i = 0; i < nodeCount(); ++i) {
        if (damage.detached(i, skeletonType()) || damage.destroyed()) {
            states[i].target = states[i].position;
            states[i].velocity = 0;
            for (auto& q : states[i].extra) {
                q.target = q.position;
                q.velocity = 0;
            }
            if (selected == i) jogging = false;
        }
    }
    if (!available(row)) row = 0;
    return true;
}

void LinkedParticlesWorkspace::damagePanel(WorkspacePresentation& p) const {
    p.panelContextLine = string(name()) + " - COMPONENT DAMAGE / EVENTS";
    const auto& log = damage.events();
    auto& control = p.sections.emplace_back();
    control.heading = "Test impact";
    int index = 0;
    auto add = [&](string label, string value = {}) {
        const int i = index++;
        control.rows.push_back({ "[" + to_string(i+1) + "]: " + label,value,available(i),row == i && available(i) });
    };
    add("AIM AT",nodes[selected].name);
    add("IMPACT kJ",to_string(testKJ));
    add("PATH",paths[pathMode]);
    add("TEST IMPACT");
    add("AAPSA SWITCH",damage.enabled() ? "ON" : "OFF");
    add("REPAIR GROUP",groupLabel(selected, skeletonType()));
    add("RESTORE ALL");
    add("EVENT HISTORY",historyOffset ? to_string(historyOffset) + " BACK" : "LIVE");
    add("BACK TO PREVIEW");

    const auto power = damage.destroyed() ? string("UNIT LOST") : !damage.enabled() ? string("OFF") :
        damage.online() ? string("ONLINE") : string("LOCKED ") + reading(damage.cooldown()) + " s";
    auto& health = p.sections.emplace_back();
    health.heading = "AAPSA   /   " + power + "   /   " + reading(damage.chargeKJ()) + " kJ";
    using C = vitru::Component;
    auto integrity = [&](C group) {
        bool present = false;
        for (int i = 0; i < nodeCount(); ++i)
            if (nodes[i].enabled && vitru::damageGroup(i, skeletonType()) == group) present = true;
        const double hp = damage.integrity(group);
        return !present ? string("--") : hp == 0 ? string("LOST") : reading(hp) + "%";
    };
    health.rows.push_back({ "Body / head",integrity(C::Body) + " / " + integrity(C::Head),false,false });
    health.rows.push_back({ "Left / right arm",integrity(C::LeftArm) + " / " + integrity(C::RightArm),false,false });
    if (skeletonType() == vitru::LinkedSkeleton::FrameZ50)
        health.rows.push_back({ "Left / right leg",integrity(C::LeftLeg) + " / " + integrity(C::RightLeg),false,false });
    health.rows.push_back({ "Selected PAR",to_string(nodes[selected].passiveKJ) + " kJ",false,false });

    auto& recent = p.sections.emplace_back();
    recent.heading = "Events   /   newest first";
    if (!log.size()) recent.rows.push_back({ "Press E on TEST IMPACT","",false,false });
    for (int k = historyOffset; k < historyOffset+3 && k < int(log.size()); ++k)
        recent.rows.push_back({ eventText(*log.find(log.latest()-k),*this),"",false,false });

    auto& hud = p.runtimeStatus;
    hud.objectLine = "AAPSA " + power + "    " + (log.size() ? eventText(*log.find(log.latest()),*this) : "READY");
    hud.helpLine = panel ? "W/S: Select    A/D: Adjust    E: Activate    TAB: Hide    Q: Preview" :
        "TAB: Show panel    RMB: Test menu    Q: Preview";
    p.footerLine1 = "A/D: Adjust    E: Activate    History: D older / A newer / E live";
    p.footerLine2 = "Q: Preview    Leaving Preview for Skeleton clears damage. Saves keep authored parts.";
}

void LinkedParticlesWorkspace::adjustSub(int d) {
    auto& v = *visual(selected);

    if (row == 0) {
        const int count = int(v.definitions.size());
        subIndex = (subIndex + d + count) % count;
        return;
    }

    const auto& def = v.definitions[subIndex];
    auto& pose = v.links[def.slotIndex].pose;
    if (row <= 3) component(pose.rotationDegrees, row - 1) += float(d);
    if (row == 4) pose.slide += d * .001f;
    pose = vitru::clampSubLinkPreviewPose(def, pose);
}

void LinkedParticlesWorkspace::sampleSuspension() {
    applyPose(0);
    actualStroke = compressLegs(states, suspensionDraft, legMask, strokeCm * .01,
        vitru::LinkedSandbox::metersPerUnit * arbiter->sandboxScale());
}

void LinkedParticlesWorkspace::tuneSuspension(int d) {
    const bool mapping = page == Page::LegMapping;
    const int first = legMask == 2 ? 1 : 0;
    auto value = suspensionDraft[first];
    if (row == (mapping ? 0 : 1)) {
        legMask = 1 + (legMask - 1 + d + 3) % 3;
        strokeCm = 0;
    }
    else if (mapping && row == 8) {
        strokeCm = std::clamp(strokeCm + d * 5, 0, 150);
    }
    else {
        using Mode = vitru::SuspensionMode;
        if (mapping) {
            if (row == 5) value.reverse = !value.reverse;
            else if (row == 6 || row == 7)
                value.kneeAPercent = std::clamp(value.kneeAPercent + (row == 6 ? d : -d) * 5, 0, 100);
            else return;
        }
        else switch (row) {
        case 0: value.mode = Mode((int(value.mode) + d + 4) % 4); break;
        case 2: value.stiffnessKNm = std::clamp(value.stiffnessKNm + d * 50, 500, 5000); break;
        case 3: value.dampingPercent = std::clamp(value.dampingPercent + d * 5, 10, 150); break;
        case 4: value.travelCm = std::clamp(value.travelCm + d * 5, 10, 150); break;
        case 5: value.plant = !value.plant; break;
        case 6: value.level = !value.level; break;
        case 7: value.ankle = !value.ankle; break;
        default: return;
        }
        // BOTH links only the field being edited. Keep independent tuning elsewhere.
        for (int i = 0; i < 2; ++i) if (legMask & (1 << i)) {
            auto& l = suspensionDraft[i];
            if (mapping) {
                if (row == 5) l.reverse = value.reverse;
                else l.kneeAPercent = value.kneeAPercent;
            }
            else switch (row) {
            case 0: l.mode = value.mode; break;
            case 2: l.stiffnessKNm = value.stiffnessKNm; break;
            case 3: l.dampingPercent = value.dampingPercent; break;
            case 4: l.travelCm = value.travelCm; break;
            case 5: l.plant = value.plant; break;
            case 6: l.level = value.level; break;
            case 7: l.ankle = value.ankle; break;
            }
        }
        suspensionDirty = true;
    }
    sampleSuspension();
}

void LinkedParticlesWorkspace::suspensionCommand(WorkspaceServices& s) {
    if (page == Page::LegMapping) {
        if (row == 9) {
            page = Page::Suspension;
            row = available(mappingReturn) ? mappingReturn : 0;
            strokeCm = 0;
            sampleSuspension();
            status = "Mapping applied to draft. [11] commits suspension.";
        }
        else if (row == 10) back(s);
        else if (row == 8) { strokeCm = 0; sampleSuspension(); }
        else tuneSuspension(1);
    }
    else if (row == 8 || row == 9) {
        mappingBackup = suspensionDraft;
        mappingWasDirty = suspensionDirty;
        mappingReturn = row;
        page = Page::LegMapping;
        row = mappingReturn == 9 ? 8 : 0;
        strokeCm = row == 8 ? 10 : 0;
        sampleSuspension();
    }
    else if (row == 10) {
        if (suspensionDirty) {
            suspension = suspensionDraft;
            suspensionAuthored = true;
            suspensionDirty = false;
            markDraft();
            status = "Suspension committed. Save project to keep changes.";
        }
        else status = "No pending suspension changes";
    }
    else if (row == 11) back(s);
    else tuneSuspension(1);
}

void LinkedParticlesWorkspace::adjust(int d, WorkspaceServices & s) {
    if (!available(row)) return;

    if (arbiter->isDomainSelection()) {
        if (row == 0) vitru::cycleGrid3DWorkspace(*arbiter, d);
        if (row == 1) {
            if (!focusValue) {
                loadMode = !loadMode;
                if (loadMode) refreshCatalog();
            }
            else if (!loadMode) skeleton = (skeleton + d + 2) % 2;
            else if (!catalog.empty()) {
                const int count = int(catalog.size());
                projectIndex = (projectIndex + d + count) % count;
            }
        }
    }
    else if (arbiter->isWorkspaceConfiguration()) {
        if (row == ZPositionRow || row == YPositionRow) {
            auto& position = row == ZPositionRow ? slice : height;
            const int next = std::clamp(position + d, -63, 63);
            if (position != next) markDraft();
            position = next;
        }
        if (row == ClearAssetRow) {
            selected = attachedNode();
            selected = attachedNode(d);
        }
    }
    else if (page == Page::Gait) tuneWalk(d);
    else if (suspensionPage()) tuneSuspension(d);
    else if (page == Page::Cases) adjustCase(d);
    else if (page == Page::StateManager) {
        if (row == 0) {
            const int n = int(behaviors.size());
            behaviorIndex = (behaviorIndex + d + n) % n;
            applyPose(behaviorIndex);
        }
        if (row == 1) creationMode = (creationMode + d + 3) % 3;
    }
    else if (page == Page::StatePose) adjustPose(d);
    else if (page == Page::Tracking) adjustIdle(d);
    else if (page == Page::Skeleton) {
        auto& node = nodes[selected];
        if (row == RadiusRow || row == DisplayModeRow || row == CageRow) markDraft();
        switch (row) {
        case SelectParticleRow: {
            int i = selected;
            do { i = (i + d + nodeCount()) % nodeCount(); } while (!nodes[i].enabled);
            select(i);
            break;
        }
        case RadiusRow:
            node.radius = clamp(node.radius + d * kParticleRadiusStep, kParticleRadiusMin, kParticleRadiusMax);
            node.radiusConfigured = true;
            break;
        case DisplayModeRow: {
            const int count = static_cast<int>(DisplayMode::Count);
            node.displayMode = static_cast<DisplayMode>((static_cast<int>(node.displayMode) + d + count) % count);
            break;
        }
        case CageRow: node.renderCage = !node.renderCage; break;
        case ChildNodeRow: cycleChild(d); break;
        }
    }
    else if (page == Page::Configure) adjustJoint(d);
    else if (page == Page::Physics) adjustPhysics(d);
    else if (page == Page::Preview) adjustPreview(d);
    else if (page == Page::Diagnostics) adjustDiagnostics(d);
    else if (page == Page::Damage) adjustDamage(d);
    else if (page == Page::SubLink) adjustSub(d);
    else if (row < 3) {
        auto& v = page == Page::Joint ? draft.joint : draft.child;
        auto& value = component(v, row);
        value = clamp(value + d * kOffsetStep, -1.0f, 1.0f);
    }
}
void LinkedParticlesWorkspace::advance(WorkspaceServices & s) {
    if (!available(row)) return;

    if (arbiter->isDomainSelection()) {
        if (row == 1) focusValue = !focusValue;
        if (row == 2) openProject(s);
    }
    else if (arbiter->isWorkspaceConfiguration()) {
        if (row == SaveProjectRow) saveAssembly();
        else if (row == ClearAssetRow) {
            if (pending != PendingAction::Clear) { pending = PendingAction::Clear; return; }
            pending = PendingAction::None;
            const int id = attachedNode();
            clearMesh(id);
            status = string("Cleared ") + nodes[id].name + " mesh. Joint preserved.";
            row = MultibodyRow;
        }
        else if (row == SandboxRow) {
            auto test = std::make_unique<vitru::LinkedSandbox>();
            if (!s.renderer || !test->spawn(*this, s.renderer->getSimBoxSize(), true, 0, arbiter->sandboxScale())) {
                status = "Check body mass and collision bounds against grid size";
                return;
            }
            sandbox = std::move(test);
            if (s.camera) s.camera->resetParticleWorkspaceZoom();
            applyPose(0);
            armed = picked = false;
            targets = {};
            panel = true;
            page = Page::Sandbox;
            row = 0;
            arbiter->setApplicationLayer(Layer::ACTIVE_WORKSPACE);
            camera(s);
        }
        else if (row == SuspensionRow) {
            arbiter->setApplicationLayer(Layer::ACTIVE_WORKSPACE);
            damage = {};
            page = Page::Suspension;
            suspensionDraft = suspension;
            suspensionDirty = false;
            legMask = 3;
            strokeCm = row = 0;
            armed = false;
            panel = picked = true;
            targets = {};
            sampleSuspension();
            camera(s);
        }
        else if (row == BehaviorRow) {
            arbiter->setApplicationLayer(Layer::ACTIVE_WORKSPACE);
            resetPose();
            damage = {};
            select(Chest);
            page = Page::StateManager;
            applyPose(behaviorIndex);
            panel = true;
            targets = {};
            camera(s);
        }
        else if (row == MultibodyRow) {
            arbiter->setApplicationLayer(Layer::ACTIVE_WORKSPACE);
            const bool resume = !activeName.empty() || hasSelection;
            select(selected);
            picked = panel = hasSelection = resume;
            targets = {};
        }
    }
    else if (page == Page::Skeleton) {
        switch (row) {
        case LoadMeshRow: loadRequested = true; break;
        case ClearMeshRow: clearMesh(selected); row = LoadMeshRow; break;
        case ChildNodeRow:
            if (nodes[selected].hardpoint()) {
                page = Page::Cases;
                caseSlot = nodes[selected].defaultCase;
                row = 0;
            }
            else startEdit(candidate);
            break;
        case PhysicsRow: page = Page::Physics; row = 0; break;
        case PreviewRow: preview(); break;
        case ReturnRow: pending = PendingAction::None; panel = picked = false; row = MultibodyRow;
            arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION); break;
        }
    }
    else if (page == Page::Gait) walkCommand(s);
    else if (suspensionPage()) suspensionCommand(s);
    else if (page == Page::StateManager) manageState(s);
    else if (page == Page::StatePose) poseCommand(s);
    else if (page == Page::Tracking) {
        if (row == 10) startStatePreview();
        else if (row == 11) back(s);
        else if (row == 5 || row == 6 || row == 9) adjustIdle(1);
    }
    else if (page == Page::Cases) {
        if (row == 1) loadRequested = true;
        if (row == 2) { clearCase(selected, caseSlot); row = 1; }
        if (row == 9) { nodes[selected].defaultCase = caseSlot; markDraft(); }
        if (row == 10) back(s);
    }
    else if (page == Page::Joint && row == 3) {
        page = Page::Mesh;
        row = 0;
    }
    else if (page == Page::Mesh && row == 3) {
        page = Page::Configure;
        row = isPlatform(candidate) ? 8 : 0;
    }
    else if (page == Page::Mesh && row == 4) back(s);
    else if (page == Page::Configure) {
        if (row == 1 && draft.kind == JointKind3D::Revolute) {
            auto& enabled = draftAxes[draft.axis].enabled;
            enabled = !enabled;
        }
        else if (row == 8) {
            auto& child = nodes[candidate];
            if (draft.kind == JointKind3D::Revolute) {
                if (!child.setRevoluteAxes(draftAxes)) {
                    status = "Enable at least one axis with E or select FIXED";
                    row = 1;
                    return;
                }
                child.offset.joint = draft.joint;
                child.offset.child = draft.child;
                child.offset.restDegrees = draft.restDegrees;
            }
            else {
                child.offset = draft;
                child.drive = draftDrive;
                child.extraAxes = {};
            }
            markDraft();
            states[candidate] = {};
            child.enabled = true;
            select(candidate);
        }
        else if (row == 9) back(s);
    }
    else if (page == Page::Physics) {
        if (row == 0) axis = (axis + 1) % 4;
        if (row == 6) back(s);
    }
    else if ((page == Page::Preview || page == Page::Diagnostics) && row == 1) {
        if (nodes[selected].offset.kind == JointKind3D::Revolute) jogging = !jogging;
        else states[selected] = {};
    }
    else if (page == Page::Preview) {
        if (row == 2) { page = Page::SubLink; subIndex = 0; row = 0; }
        else if (row == 3) resetPose();
        else if (row == 4 || row == 5) saveAssembly(row == 4);
        else if (row == 6) back(s);
        else if (row == 7) {
            back(s);
            panel = picked = false;
            arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION);
            row = MultibodyRow;
            pending = PendingAction::None;
        }
        else if (row == 8) openDiagnostics();
        else if (row == 9) openDamage();
    }
    else if (page == Page::Damage) {
        if (row == 3) testImpact();
        else if (row == 4) damage.setEnabled(!damage.enabled());
        else if (row == 5) {
            damage.repair(vitru::damageGroup(selected, skeletonType()));
            historyOffset = 0;
            row = 0;
        }
        else if (row == 6) restoreDamage();
        else if (row == 7) historyOffset = 0;
        else if (row == 8) back(s);
    }
    else if (page == Page::Diagnostics) {
        if (row == 5) peakKinetic = 0;
        else if (row == 6) back(s);
    }
    else if (page == Page::SubLink) {
        auto& v = *visual(selected);
        auto& pose = v.links[v.definitions[subIndex].slotIndex].pose;
        if (row >= 1 && row <= 3) component(pose.rotationDegrees, row - 1) = 0;
        if (row == 4) pose.slide = 0;
        if (row == 5) pose = {};
        if (row == 6) back(s);
    }
    camera(s);
}

bool LinkedParticlesWorkspace::allowsInputRepeat(const WorkspaceInputEvent & e) const {
    return !operation && page != Page::Sandbox && (e.action == Action::Increase || e.action == Action::Decrease) &&
        ((arbiter->isWorkspaceConfiguration() && (row == ZPositionRow || row == YPositionRow)) ||
            (active() && panel && (page == Page::Skeleton ? row == RadiusRow :
                page == Page::Cases ? row >= 3 && row <= 8 :
                page == Page::Suspension ? row >= 2 && row <= 4 :
                page == Page::LegMapping ? row >= 6 && row <= 8 :
                page == Page::Gait ? row == 1 || (row >= 6 && row <= 10) :
                page == Page::StateManager ? false :
                page == Page::Tracking ? row <= 4 || row == 7 || row == 8 :
                page == Page::StatePose ? (row == 1 && (jogging || nodes[selected].offset.kind == JointKind3D::Prismatic)) ||
                    (row >= 4 && row <= 7) :
                page == Page::Configure ? row >= 2 && row <= 7 :
                (page == Page::Preview || page == Page::Diagnostics) ?
                    row == 1 && (jogging || nodes[selected].offset.kind == JointKind3D::Prismatic) :
                page == Page::Damage ? row == 1 || row == 7 :
                page == Page::Physics ? row != 1 && row < 6 : page == Page::SubLink ? row >= 1 && row <= 4 : row < 3)));
}

bool LinkedParticlesWorkspace::handleInput(const WorkspaceInputEvent & e, WorkspaceServices & s) {
    if (!arbiter) return false;
    if (operation || naming.isActive()) return true;
    const auto a = e.action;
    if (active() && page == Page::Sandbox) {
        auto restart = [&](bool gyro, int gravity, bool springs, double stroke, int drop, int groundChange = 0) {
            vitru::LinkedSandbox trial;
            if (!trial.spawn(*this, 2*sandbox->halfBox, gyro, gravity, sandbox->uniformScale,
                    stroke, springs, drop, sandbox->ground + groundChange)) {
                status = "OUTSIDE BOX";
                return;
            }
            status = trial.compression + .0001 < stroke ? "IK / TRAVEL LIMIT" : "";
            *sandbox = std::move(trial);
            if (row == 6 && !sandbox->springAvailable()) row = 1;
        };
        if (a == Action::Back) {
            sandbox.reset();
            resetPose();
            if (s.camera) s.camera->resetParticleWorkspaceZoom();
            page = Page::Skeleton;
            panel = false;
            row = SandboxRow;
            arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION);
            camera(s);
        }
        else if (a == Action::Toggle) panel = !panel;
        else if (a == Action::Previous || a == Action::Next) {
            if (panel) {
                auto selectable = [&](int index) {
                    if (index <= 1) return true;
                    if (sandbox->running || !suspensionEnabled()) return false;
                    if (index == 6) return sandbox->springAvailable();
                    if (index == 8) return true;
                    return index == 7;
                };
                do {
                    row = (row + (a == Action::Next ? 1 : 8)) % 9;
                } while (!selectable(row));
            }
        }
        else if (a == Action::Option0) {
            restart(!sandbox->gyro, sandbox->preset, sandbox->springRequested, sandbox->compression, sandbox->dropIndex);
        }
        else if (a == Action::Activate || a == Action::Decrease || a == Action::Increase) {
            const int direction = a == Action::Decrease ? -1 : 1;
            if (panel && row == 0) {
                restart(sandbox->gyro, sandbox->preset + direction, sandbox->springRequested,
                    sandbox->compression, sandbox->dropIndex);
            }
            else if (panel && row == 6) {
                restart(sandbox->gyro, sandbox->preset, !sandbox->rig, 0, sandbox->dropIndex);
            }
            else if (panel && row == 7) {
                // E repeats the current drop, including its scale and gravity.
                restart(sandbox->gyro, sandbox->preset, sandbox->springRequested, sandbox->compression,
                    sandbox->dropIndex + (a == Action::Activate ? 0 : direction));
            }
            else if (panel && row == 8 && sandbox->rig) {
                restart(sandbox->gyro, sandbox->preset, true, 0, sandbox->dropIndex,
                    a == Action::Activate ? -sandbox->ground : direction);
            }
            else if (panel && row == 8) {
                const double request = a == Action::Activate ? 0. :
                    (std::max)(0., sandbox->compression + direction * .05);
                restart(sandbox->gyro, sandbox->preset, false, request, sandbox->dropIndex);
            }
            else {
                if (row >= 6) row = 1;
                sandbox->running = !sandbox->running;
            }
        }
        else return false; // Camera owns orbit and zoom.
        return true;
    }
    if (active() && page == Page::StatePreview && aim.running) {
        const auto& idle = tracking();
        if (a == Action::Activate || a == Action::Back) {
            page = previewFromTracking ? Page::Tracking : Page::StateManager;
            row = previewFromTracking ? 10 : 7;
            applyPose(behaviorIndex);
            panel = true;
        }
        else if (a == Action::Toggle) {
            aim.cockpit = !aim.cockpit;
            aim.haveMouse = false;
        }
        else if (a == Action::PointerMove) {
            if (aim.haveMouse) {
                // +Z forward, +Y up. The pilot's right is local -X.
                aim.yaw -= (e.x - aim.x) * .14f;
                aim.pitch = std::clamp(aim.pitch + (e.y - aim.y) * .14f, -85.f, 85.f);
                if (e.x != aim.x || e.y != aim.y) aim.quiet = 0;
                if (std::abs(aim.yaw - aim.heading - aim.yawHold) >= idle.width * idle.edge * .01f)
                    aim.yawTrack = true;
                if (std::abs(aim.pitch - aim.pitchHold) >= idle.height * idle.edge * .01f)
                    aim.pitchTrack = true;
            }
            aim.x = e.x;
            aim.y = e.y;
            aim.haveMouse = true;
        }
        else if (a == Action::PointerDown && e.button == GLUT_LEFT_BUTTON) {
            const bool cockpit = aim.cockpit;
            startStatePreview();
            aim.cockpit = cockpit;
        }
        return true;
    }
    if (a == Action::Previous || a == Action::Next || a == Action::Decrease || a == Action::Increase) pending = PendingAction::None;
    if (a == Action::Activate || a == Action::Increase || a == Action::Decrease || a == Action::Previous || a == Action::Next || a == Action::Back) status.clear();
    if (jogging) {
        if (a == Action::Previous || a == Action::Next) return true;
        if (a == Action::Back) { jogging = false; return true; }
        if (a == Action::Toggle) jogging = false;
    }
    if (a == Action::Back) { back(s); return true; }
    if (active() && page == Page::Gait && !panel && a == Action::Activate) {
        row = 0;
        walkCommand(s);
        return true;
    }
    if (active() && a == Action::Toggle && picked) { panel = !panel; return true; }

    if (active() && !panel) {
        if (a == Action::Activate) {
            if (page != Page::Skeleton) panel = true;
            else {
                armed = !armed; 
                picked = false; 
                targets = {}; 
                camera(s); 
            }
            return true;
        }
        if ((armed || page == Page::StatePose) && a == Action::PointerDown && e.button == GLUT_LEFT_BUTTON) {
            int best = -1;
            double dist = 1.e20;
            for (int i = 0; i < nodeCount(); i++) {
                const auto& t = targets[i];
                if (t.radius <= 0) continue;
                const double r = hypot(e.x - t.x, e.y - t.y);
                if (r <= t.radius && (r < dist || (r == dist && best >= 0 && t.depth < targets[best].depth))) {
                    dist = r; best = i;
                }
            }
            if (best >= 0) {
                if (page == Page::StatePose) { poseParticle(best); panel = true; }
                else select(best);
                camera(s);
            }
            return true;
        }
        return false;
    }

    if (a == Action::Previous || a == Action::Next) moveRow(a == Action::Previous ? -1 : 1);
    else if (a == Action::Decrease || a == Action::Increase) adjust(a == Action::Decrease ? -1 : 1, s);
    else if (a == Action::Activate) advance(s);
    else return false;

    return true;
}

void LinkedParticlesWorkspace::render(const WorkspaceFrameContext & frame, WorkspaceServices & s) {
    if (!s.renderer || !arbiter || !frame.displayEnabled) return;
    auto& renderer = *s.renderer;
    if (arbiter->isDomainSelection()) { renderer.displayWorkspaceGrid3D(); return; }
    const int w = frame.viewportWidth, h = frame.viewportHeight;
    if (w <= 0 || h <= 0) return;
    const float box = static_cast<float>(renderer.getSimBoxSize());
    // Same slice spacing as EuclidRenderer::workplaneZ, regardless of grid preset.
    const bool dropping = active() && page == Page::Sandbox;
    vec3 origin = dropping ? vec3(0) : vec3(0, height * box / 128.f, slice * box / 128.f);
    const bool setup = arbiter->isWorkspaceConfiguration();
    const auto& idle = tracking();
    // In a bilateral test lower the root as the legs shorten. A single-leg
    // test retracts that leg with the other foot holding its reference height.
    if (!setup && suspensionPage() && legMask == 3 &&
        suspensionDraft[0].mode != vitru::SuspensionMode::Off &&
        suspensionDraft[1].mode != vitru::SuspensionMode::Off)
        origin.y -= float(actualStroke / (vitru::LinkedSandbox::metersPerUnit * arbiter->sandboxScale()));
    const bool walking = !setup && active() && page == Page::Gait;
    const bool playing = walking || dropping || (!setup && (suspensionPage() || (page == Page::StatePreview && aim.running)));
    const bool cockpit = playing && aim.cockpit;
    // Layer 2 previews the authored assembly at its XY workplane placement.
    // Temporary articulation, uncommitted joint edits and test damage stay in Layer 3.
    const bool editing = !setup && this->editing();
    vec3 modelOrigin = origin;
    if (walking && walk.valid) {
        // In loop mode the floor scrolls beneath the body. In step mode
        // the body travels in world space and finishes with both feet down.
        modelOrigin.y -= float(.01*walk.config.crouchCm/walk.scale);
        if (!walk.config.loop) modelOrigin.z += float(walk.frame.progress/walk.scale);
    }
    const auto poses = evaluate(make_float3(modelOrigin.x, modelOrigin.y, modelOrigin.z),
        setup ? States{} : states, editing ? candidate : -1, &draft);
    array<vec3, MaxNodes> centers{}, pivots{};
    array<bool, MaxNodes> visible{};
    array<mat4, MaxNodes> rotations{};

    for (int i = 0; i < nodeCount(); i++) {
        const bool preview = editing && candidate == i;
        visible[i] = i == Master || nodes[i].enabled || (preview && page != Page::Joint);
        if (!setup && !dropping && damage.detached(i, skeletonType())) visible[i] = false;
        centers[i] = asVec(poses[i].center);
        pivots[i] = asVec(poses[i].pivot);
        const auto q = poses[i].orientation;
        rotations[i] = glm::mat4_cast(glm::quat(q.w, q.x, q.y, q.z));
        if (dropping) {
            const auto& part = sandbox->parts[i];
            centers[i] = vec3(sandbox->center + sandbox->rotation * part.offset);
            rotations[i] = mat4(glm::mat4_cast(sandbox->rotation * part.rotation));
        }
    }

    glPushAttrib(GL_ALL_ATTRIB_BITS);
    glViewport(0, 0, w, h);
    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    const float aspect = float(w) / h;
    // Leave room for the panel and the runtime banner without changing pick coordinates.
    if (setup && s.viewport) {
        // Keep the origin clear of the fixed-width menu on narrower windows.
        const float shift = std::clamp(2.f * (s.viewport->mainPanelExtent() + 120.f) / w - 1.f, 0.f, .5f);
        glTranslatef(shift, 0, 0);
    }
    else if (dropping) {
        // Leave the status banner clear throughout the drop, including at 720p.
        const float inset = (std::min)(184.f / h, .35f);
        glTranslatef(panel ? .30f : 0.f, -inset, 0);
        glScalef(1.f - inset, 1.f - inset, 1.f);
    }
    else if (!setup && panel) glTranslatef(.30f, 0, 0);
    const float fov = renderer.getFOV();
    // The cockpit sight spans the configured angular envelope.
    if (cockpit) {
        const double dy = (std::max)(tan(idle.height * double(vgjoint::rad)),
            tan(idle.width * double(vgjoint::rad)) / aspect) / .68;
        gluPerspective(2 * atan(dy) / vgjoint::rad, aspect, .002, 200);
    }
    else gluPerspective(fov, aspect, .002, 200);
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();
    const float zoom = frame.particleWorkspaceZs / 256.f;
    // Keep the previous 45-degree framing while matching the shader's FOV.
    const float framing = std::tan(22.5f * .01745329252f) / std::tan(fov * .00872664626f);
    const float distance = (dropping ? float(3.15 * sandbox->viewHeight) :
        setup ? box * 1.65f : walking ? .32f : .56f) * zoom * framing;
    if (cockpit) {
        glRotatef(180, 0, 1, 0);
        glRotatef(-angle(Chest,0), 1, 0, 0);
        glRotatef(-aim.heading - angle(Chest,1), 0, 1, 0);
        glTranslatef(0, -centers[Head].y + origin.y, 0);
    }
    else glTranslatef(0, 0, -distance);
    if (!armed && !cockpit) {
        glRotatef(frame.phiRad * 57.29578f, 1, 0, 0);
        glRotatef(frame.thetaRad * 57.29578f, 0, 1, 0);
    }
    if (dropping) glTranslatef(0, float(sandbox->halfBox - .86 * sandbox->viewHeight), 0);
    else if (!setup) glTranslatef(0, -origin.y, -origin.z);
    glEnable(GL_DEPTH_TEST);
    renderer.displayWorkspaceGrid3D();
    if (setup || armed) renderer.drawLinkedWorkplane(slice);
    if (playing && !dropping) {
        // Preview yaw rotates the assembly about its own master, never the grid.
        glTranslatef(origin.x, origin.y, origin.z);
        glRotatef(aim.heading, 0, 1, 0);
        glTranslatef(-origin.x, -origin.y, -origin.z);
    }
    glUseProgram(0);
    glDisable(GL_LIGHTING);
    glDisable(GL_TEXTURE_2D);
    glDisable(GL_POINT_SPRITE_ARB);
    glDisable(GL_VERTEX_PROGRAM_POINT_SIZE_NV);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);

    if (dropping) {
        // Keep a world-space reference even when the orbit camera fits the scaled body.
        const float floorY = -box * .5f;
        constexpr float meter = 1.f / float(vitru::LinkedSandbox::metersPerUnit);
        const float span = (std::min)(-floorY, 1.5f * float(sandbox->viewHeight));
        const int ticks = int(span / meter);
        glDisable(GL_BLEND);
        glBegin(GL_LINES);
        for (int i = -ticks; i <= ticks; ++i) {
            const float x = meter * i;
            if (i == 0) glColor3f(.22f, .65f, .69f);
            else if (i % 5 == 0) glColor3f(.22f, .42f, .49f);
            else glColor3f(.17f, .30f, .37f);
            glVertex3f(x, floorY, -span); glVertex3f(x, floorY, span);
            glVertex3f(-span, floorY, x); glVertex3f(span, floorY, x);
        }
        glEnd();
        if (sandbox->ground) {
            // Outline the two foot test surfaces in the same frame as contact.
            const auto& legs = sandbox->legs;
            const double width = (std::min)(1.6 * meter, .45 * std::abs(legs[1].pad.x - legs[0].pad.x));
            const double depth = sandbox->padDepth;
            for (const auto& leg : legs) {
                auto vertex = [&](double x, double z) {
                    glVertex3d(leg.pad.x+x, leg.pad.y-z*std::tan(leg.pitch), leg.pad.z+z);
                };
                glColor3f(.24f,.82f,.78f);
                glBegin(GL_LINE_LOOP);
                vertex(-width,-depth); vertex(width,-depth); vertex(width,depth); vertex(-width,depth);
                glEnd();
                glColor3f(.21f,.55f,.60f);
                glBegin(GL_LINES);
                for (int j=-4; j<=4; ++j) {
                    vertex(-width,j*.2*depth); vertex(width,j*.2*depth);
                }
                for (double x : {-width,width}) for (double z : {-depth,depth}) {
                    vertex(x,z);
                    glVertex3d(leg.pad.x+x,floorY,leg.pad.z+z);
                }
                glEnd();
            }
        }
    }

    // The editor always shows the active proxy, independent of saved display/cage flags.
    auto showProxy = [&](int i) {
        return !setup && !playing && ((page == Page::Physics && i == selected) ||
            nodes[i].displayMode == DisplayMode::RenderAndCollision ||
            nodes[i].displayMode == DisplayMode::Wireframe);
    };

    for (int i = 0; i < nodeCount(); i++) {
        if (!visible[i] || cockpit) continue;
        const auto& node = nodes[i];
        const auto p = centers[i];
        const bool focus = !setup && !playing && picked && (editing ? page != Page::Joint && i == candidate : i == selected);
        const bool wireframe = !setup && !playing && node.displayMode == DisplayMode::Wireframe;
        const bool hasMesh = visual(i) != nullptr;

        const float4 color = 
            node.role == ParticleType3D::GroundContact ? make_float4(0, 1, .25f, 1) :
            node.role == ParticleType3D::Hardpoint ? make_float4(0, .25f, 1, 1) : make_float4(1, 0, 0, 1);

        ParticleProxy3D proxy;
        proxy.position = make_float4(p.x, p.y, p.z, 1);
        const float meshScale = dropping ? float(sandbox->uniformScale) : 1.f;
        proxy.radius = node.radius * meshScale;

        if (hasMesh) {
            glPushMatrix();
            glTranslatef(p.x, p.y, p.z);
            glMultMatrixf(value_ptr(rotations[i]));
            // Centers already include instance scale. Scale local mesh, alignment and sub-links once.
            if (dropping) glScalef(meshScale, meshScale, meshScale);
            const auto& c = node.alignment[shownSlot(i)];
            glTranslatef(c.position.x, c.position.y, c.position.z);
            glRotatef(c.degrees.z, 0, 0, 1);
            glRotatef(c.degrees.y, 0, 1, 0);
            glRotatef(c.degrees.x, 1, 0, 0);
            visual(i)->draw(renderer, node.radius, focus, wireframe, setup);
            glPopMatrix();
        }

        if (!hasMesh && !showProxy(i))
            renderer.drawLinkedParticle(proxy, color, focus, wireframe, true, false, false);

        if (!setup && !playing && node.renderCage) {
            glPushMatrix();
            glTranslatef(p.x, p.y, p.z);
            glMultMatrixf(glm::value_ptr(rotations[i]));
            proxy.position = make_float4(0, 0, 0, 1);
            renderer.drawLinkedParticle(proxy, color, false, false, false, false, true);
            glPopMatrix();
        }
    }

    if (setup || playing) {
        if (walking && walk.valid) {
            glUseProgram(0);
            drawWalk(origin);
        }
        if (dropping) {
            glUseProgram(0);
            glDisable(GL_LIGHTING);
            glDisable(GL_DEPTH_TEST);
            glPointSize(7);
            glColor3f(.25f, 1.f, .62f);
            glBegin(GL_POINTS);
            for (const auto& contact : sandbox->contacts)
                if (contact.normal.y > 0) glVertex3dv(value_ptr(sandbox->center + contact.arm));
            glEnd();
        }
        else if (page == Page::StatePreview) drawReticle(w,h);
        // Keep the workplane preview clean: no selection rings, joint guides,
        // collision proxies, emitter handles, diagnostics or picking targets.
        targets = {};
        glUseProgram(0);
        glPopMatrix();
        glMatrixMode(GL_PROJECTION);
        glPopMatrix();
        glPopAttrib();
        return;
    }

    glUseProgram(0);
    glDisable(GL_VERTEX_PROGRAM_POINT_SIZE_NV);
    glDisable(GL_POINT_SPRITE_ARB);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_POINT_SMOOTH);
    glLineWidth(2);

    for (int i = 1; i < nodeCount(); i++) {
        const bool preview = editing && i == candidate;
        if (!visible[i] && !preview) continue;
        if (preview) glColor3f(1, .8f, .2f);
        else glColor3f(.67f, .74f, .84f);
        line(centers[nodes[i].parent], pivots[i]);

        if (visible[i]) {
            if (preview) glColor3f(.3f, 1, .65f);
            line(pivots[i], centers[i]);
        }
        marker(pivots[i], { 1,.85f,.12f }, 7);
    }

    if ((page == Page::StatePose || page == Page::Preview || page == Page::SubLink || page == Page::Diagnostics) && usable(selected) && visual(selected)) {
        const auto& model = *visual(selected);
        const float ratio = nodes[selected].radius / model.sourceRadius;

        for (const auto& def : model.definitions) {
            const auto t = vitru::evaluateSubLinkPreview(def, model.links[def.slotIndex].pose);

            for (const auto& e : def.emitters) if (e.enabled) {
                auto body = poses[selected];
                const auto& c = nodes[selected].alignment[shownSlot(selected)];
                body.center = body.center + vgrotation::rotate(body.orientation, c.position);
                const auto q = quat_cast(rotations[selected]) * glm::quat(glm::radians(asVec(c.degrees)));
                body.orientation = make_float4(q.x,q.y,q.z,q.w);
                const auto world = vitru::linkedEmitter(body, ratio, t, e);
                const vec3 from = asVec(world.position);
                marker(from, { 1,.63f,.15f }, 5);
                line(from, from + nodes[selected].radius * asVec(world.direction));
            }
        }
    }

    if (isPlatform(Base) && visible[Base]) {
        glColor3f(.22f, .65f, .44f);
        line(centers[Base] - vec3(.065f, 0, 0), centers[Base] + vec3(.065f, 0, 0));
        line(centers[Base] - vec3(0, 0, .065f), centers[Base] + vec3(0, 0, .065f));
    }

    // Project the selected particle sphere into screen space for picking.
    GLdouble model[16], projection[16];
    GLint viewport[4];
    glGetDoublev(GL_MODELVIEW_MATRIX, model);
    glGetDoublev(GL_PROJECTION_MATRIX, projection);
    glGetIntegerv(GL_VIEWPORT, viewport);
    targets = {};

    for (int i = 0; i < nodeCount(); i++) {
        if (!visible[i]) continue;
        const auto p = centers[i];
        const bool focus = !setup && picked && (editing ? page != Page::Joint && i == candidate : i == selected);

        // Draw after all meshes so adjacent links cannot obscure the wireframe.
        if (showProxy(i)) {
            glPushMatrix();
            glTranslatef(p.x, p.y, p.z);
            glMultMatrixf(glm::value_ptr(rotations[i]));
            renderer.drawLocalCollisionShape(nodes[i].collision(poses[i]), nodes[i].radius);
            glPopMatrix();
        }
        else if (focus && visual(i)) {
            // Camera-facing selection ring outside the proxy. It leaves the
            // shaded VSPA surface and the independent cage toggle intact.
            const vec3 right = normalize(vec3(model[0], model[4], model[8]));
            const vec3 up = normalize(vec3(model[1], model[5], model[9]));
            const float r = nodes[i].radius * 1.45f;
            glColor3f(1, .64f, .1f);
            glLineWidth(1.5f);
            glBegin(GL_LINE_LOOP);

            for (int k = 0; k < 64; ++k) {
                const float a = k * (6.28318530718f / 64);
                const vec3 q = p + r * (cos(a) * right + sin(a) * up);
                glVertex3f(q.x, q.y, q.z);
            }

            glEnd();
        }

        Target t;
        if (armed && gluProject(p.x, p.y, p.z, model, projection, viewport, &t.x, &t.y, &t.depth) && t.depth >= 0 && t.depth <= 1) {
            t.y = h - t.y;
            const double ex = model[0] * p.x + model[4] * p.y + model[8] * p.z + model[12];
            const double ey = model[1] * p.x + model[5] * p.y + model[9] * p.z + model[13];
            const double ez = model[2] * p.x + model[6] * p.y + model[10] * p.z + model[14];
            const double distanceToEye = sqrt(ex * ex + ey * ey + ez * ez);
           t.radius = std::max(12.0, .5 * h * nodes[i].radius / (std::max(distanceToEye, .002) * tan(fov * .00872664626f)));
            targets[i] = t;
        }
    }
    if (!setup && page == Page::Diagnostics) {
        const double scale = lengthScales[lengthPreset];
        const auto sample = sampleDiagnostics();
        if (sample.valid) {
            const vec3 com = origin + vec3(sample.center / scale);
            glColor3f(.1f, .92f, 1.f);
            line(origin, com);
            marker(com, { .02f,.07f,.12f }, 20);
            marker(com, { .1f,.95f,1.f }, 16);
            marker(com, { .02f,.07f,.12f }, 10);
            marker(com, { 1,1,1 }, 4);
        }
    }
    if (page == Page::Damage && flashSeconds > 0) {
        const vec3 point = origin + asVec(traceHit);
        glColor3f(1,.55f,.16f);
        if (pathMode) line(origin + asVec(traceStart), point);
        marker(point, {1,.26f,.12f}, 18);
        marker(point, {1,.97f,.75f}, 9);
    }
    // Highlight the joint on top of the particle even at the default zero offset.
    if (editing && page == Page::Joint) {
        marker(pivots[candidate], { 1,.64f,.1f }, 19);
        marker(pivots[candidate], { .04f,.07f,.13f }, 14);
        marker(pivots[candidate], { 1,.85f,.12f }, 9);
    }
    glPopMatrix();
    glMatrixMode(GL_PROJECTION);
    glPopMatrix();
    glPopAttrib();
}

WorkspacePresentation LinkedParticlesWorkspace::buildLayer1TransitionPresentation() const {
    return buildLayer1Presentation();
}
WorkspacePresentation LinkedParticlesWorkspace::buildLayer1Presentation() const {
    auto p = vitru::grid3DSelectionPanel("LINKED_PARTICLES", row == 0);
    auto& list = p.sections.front().rows;
    const auto* entry = loadMode && !catalog.empty() ? &catalog[projectIndex] : nullptr;
    const string value = loadMode ? (entry ? entry->folder : "EMPTY") : modes[skeleton];
    // Keep the project name legible on the 650 px side panel.
    const string mode = loadMode ? "[LOAD]" : "[NEW]";
    const string label = value.size() > 22 ? "[2]: " + mode :
        value.size() > 12 ? "[2]: PROJECT " + mode : "[2]: LOAD WORKSPACE PROJECT " + mode;
    list.push_back({ label, value, true, row == 1 });
    const bool enabled = !loadMode || entry;
    list.push_back({ "[3]: PRESS E TO CONFIGURE SIM","",enabled,row == 2 && enabled });
    p.statusTone = WorkspaceStatusTone::Caution;
    if (pending == PendingAction::ReplaceDraft)
        p.statusLine = "Unsaved changes. E: Discard and open    Q: Resume draft";
    else if (!status.empty()) {
        p.statusLine = status;
        p.statusTone = WorkspaceStatusTone::Warning;
    }
    else if (entry)
        p.statusLine = string("READY: INCOMPLETE ") + vitru::skeletonName(entry->skeleton) + " PROJECT";
    else if (loadMode) p.statusLine = "No saved projects in OUTPUT/LINKED_PARTICLES";
    else {
        p.statusLine = "READY: GLOBAL SHELL CONFIGURATION VALID";
        p.statusTone = WorkspaceStatusTone::Ready;
    }
    if (row == 1) p.layerLabel += focusValue ? (loadMode ? "    /    SELECT PROJECT" :
        "    /    SELECT SKELETON") : "    /    SELECT NEW OR LOAD";
    p.footerLine1 = row == 1 ? (focusValue ? (loadMode ? "A/D: Saved project    E: Edit NEW/LOAD" :
        "A/D: Skeleton    E: Edit NEW/LOAD") : "A/D: NEW/LOAD    E: Edit skeleton or project") :
        "W/S: Select list    A/D: Change value";
    p.footerLine2 = "E on [3]: Configure    Q: Back";
    return p;
}

WorkspacePresentation LinkedParticlesWorkspace::buildPresentation() const {
    if (naming.isActive()) {
        auto p = vitru::grid3DSelectionPanel("LINKED_PARTICLES");
        if (stateNameEdit != StateNameEdit::None) {
            p.workspaceName = stateNameEdit == StateNameEdit::Create ? "CREATE STATE" : "RENAME STATE";
            p.layerLabel = "FRAME / " + string(name()) + "    " + stateLabel();
            auto& section = p.sections.front();
            section.heading = "Behavior state name";
            section.rows = { { "NAME", naming.getBuffer()+"_", true, true } };
            p.statusLine = status.empty() ? "Unique name, up to 24 characters" : status;
            p.statusTone = WorkspaceStatusTone::Caution;
            p.footerLine1 = "Enter: Confirm    Esc: Cancel    Backspace: Erase";
            p.footerLine2 = "Letters, digits, _ or -    Spaces become underscores";
            return p;
        }
        p.workspaceName = "SAVE LINKED_PARTICLE PROJECT";
        p.layerLabel = string("SKELETON: ") + name() + "   /   REST POSE";
        auto& section = p.sections.front();
        section.heading = "OUTPUT / LINKED_PARTICLES";
        section.rows.clear();
        section.rows.push_back({ "NAME", naming.getBuffer() + "_",true,true });
        p.statusLine = status;
        p.statusTone = WorkspaceStatusTone::Warning;
        if (p.statusLine.empty()) {
            p.statusTone = WorkspaceStatusTone::Caution;
            p.statusLine = !activeName.empty() && naming.getBuffer() == activeName ?
                "Update this project. Previous copy goes to .history" :
                "New folder. Use letters, digits, spaces, _ or -";
        }
        p.footerLine1 = "Enter: Save    Esc: Cancel    Backspace: Erase";
        p.footerLine2 = "Up to 28 characters. Spaces become underscores.";
        return p;
    }
    if (!arbiter || arbiter->isDomainSelection()) return buildLayer1Presentation();
    WorkspacePresentation p;
    p.panelVisible = true;
    p.footerLine1 = "W/S: Select    A/D: Change value    E: Activate";
    p.footerLine2 = "Q: Back one layer";
    WorkspacePanelSection list;

    int nextRow = 0;
    auto section = [&](string heading) {
        p.sections.push_back(move(list));
        list = {};
        list.heading = move(heading);
    };

    auto add = [&](string label, string value = {}) {
        const int i = nextRow++;
        list.rows.push_back({ "[" + to_string(i + 1) + "]: " + label,value,available(i), row == i && available(i) });
    };

    if (arbiter->isWorkspaceConfiguration()) {
        p.panelLayout = WorkspacePanelLayout::GroupedMain;
        p.workspaceName = "LAYER 2 -> GRID_3D MODE CONFIGURATION";
        p.layerLabel = string("MODE: LINKED_PARTICLES     /     ") + name();
        const auto progress = vitru::linkedProgress(*this);
        const int attached = attachedNode();
        list.heading = "Workspace Position:";
        add("Z-POSITION", to_string(slice));
        add("Y-POSITION", to_string(height));
        section("Asset Management:");
        add("SAVE LINKED_PARTICLE PROJECT", vitru::validLinkedName(activeName) ? "UPDATE" : "NEW");
        add("CLEAR LOADED ASSET", attached < 0 ? "NONE" : nodes[attached].name);
        section("Asset Configuration:");
        add("MULTIBODY MESH / ARTICULATION", progress.multibody ? "READY" : "WIP");
        add("LINKED_PARTICLE SUSPENSION", available(SuspensionRow) ? name() :
            skeletonType() == vitru::LinkedSkeleton::FrameZ50 ? "NEEDS [5]" : "N/A");
        add("BEHAVIOR / FSM / ANIMATION", available(BehaviorRow) ?
            (behaviors.size() > 1 ? to_string(behaviors.size()) + " STATES" :
                tracking().authored ? "IDLE WIP" : "IDLE PREVIEW") : "NEEDS HEAD");
        add("EQUIPMENT / WEAPON LOADOUT", "RESERVED");
        add("HUD / CAMERA / CONTROLS", "RESERVED");
        section("Simulation:");
        add("PLAY ASSET IN SANDBOX", available(SandboxRow) ?
            (activeName.empty() ? "UNTITLED" : activeName) : "LOCKED");

        if (pending == PendingAction::Clear) {
            p.statusLine = "E again to remove only this mesh. Q cancels.";
            p.statusTone = WorkspaceStatusTone::Caution;
        }
        else if (!status.empty()) {
            p.statusLine = status;
            p.statusTone = row == SandboxRow ? WorkspaceStatusTone::Warning : WorkspaceStatusTone::Ready;
        }
        else if (row == ClearAssetRow) p.statusLine = "A/D: Attached node    E: Clear mesh only";
        else {
            int meshes = 0;
            for (const auto& node : nodes) if (node.enabled && node.mesh(node.defaultCase)) ++meshes;
            p.statusLine = (activeName.empty() ? "UNTITLED" : activeName) +
                (dirty ? " *" : "") + "    |    Meshes " + to_string(meshes) + "/" + to_string(nodeCount());
            p.statusTone = progress.finished() ? WorkspaceStatusTone::Ready : WorkspaceStatusTone::Caution;
        }
        p.footerLine2 = "Q: Back    * Unsaved    Drop preview requires FRAME_Z50 [5] READY";
    }
    else {
        p.panelLayout = WorkspacePanelLayout::SubLayer;
        p.subLayerPanelLayout = WorkspaceSubLayerPanelLayout::SubLinkPreview;
        p.panelVisible = panel;
        p.workspaceName = "LINKED_PARTICLES MODE";
        p.subLayerLabel = "SUB-LAYER_" + to_string(static_cast<int>(page)) + " PANEL";
        p.footerLine2 = "TAB: Hide panel    Q: Back";
        auto& hud = p.runtimeStatus;
        hud.visible = true;
        hud.titleLine = string("LAYER 3 -> LINKED_PARTICLES / ") + name();
        hud.contextLine = p.subLayerLabel;
        hud.objectLine = std::string("MASTER: COM    NODE: ") + nodes[selected].name;

        hud.helpLine = panel ? p.footerLine1 + "    TAB: Hide    Q: Back" :
            armed ? "LMB: Select node    E: Cancel    Q: Back" :
            picked ? "TAB: Open panel    RMB: Node menu    E: Select again    Q: Back" :
            "E: Arm node selection    Q: Configuration";

        if (!status.empty()) hud.objectLine = status;

        auto addActuator = [&]() {
            const auto& node = nodes[selected];
            const auto kind = node.offset.kind;
            add("PARTICLE", node.name);
            if (kind == JointKind3D::Revolute) {
                const auto& q = states[selected].atAxis(previewAxis, node.offset.axis);
                add(string("REVOLUTE { ") + (jogging ? "" : "*") + axes[previewAxis] + " }",
                    string(jogging ? "*" : "") + unitLabel(q.position, kind) + " / " + unitLabel(q.target, kind));
                p.footerLine1 = jogging ? "A/D: Jog target    E or Q: Finish jog    W/S: Locked" :
                    "W/S: Select    Row 2: A/D axis    E: Jog angle";
                if (panel) hud.helpLine = p.footerLine1;
            }
            else {
                const auto& q = states[selected];
                if (kind == JointKind3D::Prismatic)
                    p.footerLine1 = "W/S: Select    Row 2: A/D slide    E: Reset slide";
                add(jointNames[int(kind)], kind == JointKind3D::Fixed ? "LOCKED" :
                    unitLabel(q.position, kind) + " / " + unitLabel(q.target, kind));
            }
        };

        if (page == Page::Sandbox) {
            const auto& test = *sandbox;
            const string id = activeName.empty() ? "UNTITLED" : activeName;
            p.subLayerLabel = "SUB-LAYER_0 PANEL";
            p.panelContextLine = string(name()) + " - SANDBOX PREVIEW";
            p.footerLine1 = "W/S: Select    A/D or E: Change    0: Gyro    TAB: Hide    Q: Back";
            p.footerLine2 = "Gravity / gyro resets drop    1 m grid    Green dots: Contacts";
            hud.titleLine = "LAYER 3 -> GRID_3D MODE SIMULATION";
            hud.contextLine = string("MODE: LINKED_PARTICLES / ") + name() + "   SUB-LAYER_0";
            hud.helpLine = panel && row == 0 ?
                "A/D or E: Gravity    0: Gyro    TAB: Panel    Q: Exit preview" :
                "E: Pause / run    0: Gyro    TAB: Panel    Q: Exit preview";
            const string mode = test.running ? "RUN" : "PAUSE";
            string touching;
            int count = 0;
            for (const auto& c : test.contacts) if (c.normal.y > 0) {
                if (count < 2) touching += (count ? " + " : "") + string(nodes[c.node].name);
                ++count;
            }
            if (count > 2) touching += " ...";
            hud.objectLine = id + "    " + mode + "    " + reading(test.time) + " s    " +
                (count ? "CONTACT " + to_string(count) : "AIRBORNE");
            const string gravityName = test.gravity().name;
            const double scale = test.metersPerUnit;
            hud.inlineDetails = {
                gravityName + "  /  +Z  /  " + reading(scale) + " m per unit  /  " +
                    (test.uniformScale == 1.0 ? "1.00" : reading(test.uniformScale)) +
                    "x  /  H " + reading(scale * test.height) + " m",
                "Floor gap: " + reading(scale * test.gap) + " m    Vertical speed: " +
                    reading(scale * test.velocity.y) + " m/s",
                string("Floor: ") + (count ? touching : "NO CONTACT"),
                "Body tilt: " + reading(test.tilt()) + " deg    COM/MASTER gyro: " + (test.gyro ? "ON" : "OFF")
            };

            list.heading = "Sandbox Settings:";
            list.rows.push_back({ "[1]: GRAVITY", gravityName, true, row == 0 });
            list.rows.push_back({ "[2]: SIMULATION", mode, true, row == 1 });
            section("Enter === " + id + " ===");
            for (string label : {"[3]: FPS MODE", "[4]: TPS MODE", "[5]: RTS MODE"})
                list.rows.push_back({ label, "LOCKED", false, false });
            section("Projectile Analysis:");
            list.rows.push_back({ "[6]: FIRE PROJECTILE", "LOCKED", false, false });
            if (suspensionEnabled()) {
                section("Suspension / drop test");
                const bool paused = !test.running;
                const string response = test.controlled() ? "CONTROLLED" :
                    test.rig ? "SPRING" : test.springAvailable() ? "FIXED" :
                    !test.gyro ? "FIXED / GYRO OFF" : "FIXED / CHECK MODE OR AXES";
                list.rows.push_back({ "[7]: RESPONSE", response, paused && test.springAvailable(), row == 6 });
                list.rows.push_back({ "[8]: DROP HEIGHT", (test.dropIndex ? "" : string("AUTO / ")) +
                    reading(test.startGap) + " m", paused, row == 7 });
                if (test.rig) {
                    list.rows.push_back({ "[9]: GROUND", test.grounds[test.ground].label, paused, row == 8 });
                    for (int i = 0; i < 2; ++i) {
                        const auto& leg = test.legs[i];
                        const string info = !leg.travel ? "RIGID" :
                            reading(100*leg.stroke) + " cm / peak " + reading(100*leg.peak) +
                            " cm / " + reading(.001*leg.force) + " kN" + (leg.hitStop ? " / STOP" : "");
                        const char* drive = leg.mode == vitru::SuspensionMode::Active ? " ACT" :
                            leg.mode == vitru::SuspensionMode::Hybrid ? " HYB" : "";
                        list.rows.push_back({ string(i ? "RIGHT" : "LEFT") + drive, info, false, false });
                    }
                }
                else list.rows.push_back({ "[9]: MANUAL COMPRESSION", reading(test.compression) + " m", paused, row == 8 });
                p.footerLine2 = paused ? "A/D: Change    [8] E: Repeat drop    Changes reset preview" :
                    "Pause to edit    Green dots: Contacts    STOP: Travel limit reached";
                if (row == 8) hud.helpLine = test.rig ?
                    "A/D: Test surface    E: Flat    Q: Exit preview" : "Manual IK    A/D: 5 cm    E: Reset    " + status;
                if (test.limited) p.footerLine2 = "LIMIT: Check leg travel and ankle range    STOP: Travel reached";
                if (row == 7) hud.helpLine = "A/D: Drop height    E: Restart paused    Q: Exit preview";
                if (row == 6) hud.helpLine = "A/D or E: Dynamic / fixed pose    Q: Exit preview";
                if (test.controlled()) {
                    auto angle = [&](int side) { return reading(glm::degrees(test.legs[side].ankleDelta)); };
                    hud.inlineDetails[3] = "Gyro ON    Tilt " + reading(test.tilt()) + " deg    Ankle trim L/R " +
                        angle(0) + " / " + angle(1) + " deg";
                }
            }
        }
        else if (suspensionPage()) {
            const bool mapping = page == Page::LegMapping;
            const auto& l = suspensionDraft[legMask == 2 ? 1 : 0];
            const auto& r = suspensionDraft[legMask == 1 ? 0 : 1];
            auto field = [](const string& a, const string& b) { return a == b ? a : string("MIXED"); };
            auto toggle = [&](bool a, bool b) { return field(a ? "ON" : "OFF", b ? "ON" : "OFF"); };
            const char* sides[] = { "", "LEFT", "RIGHT", "BOTH" };
            const char* types[] = { "OFF", "PASSIVE", "ACTIVE", "HYBRID" };
            const string side = sides[legMask];
            p.panelContextLine = string(name()) + (mapping ? " - LEG ARTICULATION" : " - BIPEDAL SUSPENSION");
            if (status.empty()) hud.objectLine = side + "    IDLE + manual IK    " +
                (suspensionDirty ? "* Draft" : suspensionAuthored ? "Configured" : "Default");
            p.footerLine1 = "W/S: Select    A/D: Adjust    E: Activate    TAB: Hide    Q: Back";
            hud.helpLine = panel ? p.footerLine1 : "TAB: Show panel    Q: Back";
            if (mapping) {
                list.heading = "FRAME_Z50 pivots / local X";
                add("SELECT LEG", side);
                add("HIP JOINT", "THIGH");
                add("KNEE A", "KNEE SERVO");
                add("KNEE B", "SHIN");
                add("ANKLE", "FOOT");
                section("Inverse kinematics");
                add("KNEE BEND", field(l.reverse ? "REVERSE" : "FORWARD", r.reverse ? "REVERSE" : "FORWARD"));
                add("KNEE A CONTRIBUTION", field(to_string(l.kneeAPercent)+"%",to_string(r.kneeAPercent)+"%"));
                add("KNEE B CONTRIBUTION", field(to_string(100-l.kneeAPercent)+"%",to_string(100-r.kneeAPercent)+"%"));
                add("PREVIEW COMPRESSION", reading(actualStroke*100) + " / " + to_string(strokeCm) + " cm");
                section("Suspension draft");
                add("APPLY ARTICULATION");
                add("BACK / CANCEL ARTICULATION");
                p.footerLine2 = "Actual / requested    A/D: 5 cm    E: Reset stroke    [10]: Apply to draft";
                const int hip = legMask == 2 ? Z50RightThigh : Z50LeftThigh;
                auto deg = [&](int i) { return reading(angle(hip+i,0)); };
                hud.inlineDetails = {
                    string(hip == Z50RightThigh ? "RIGHT" : "LEFT") + "    X angles (deg)",
                    "Hip " + deg(0) + "    Ankle " + deg(3),
                    "Knee A " + deg(1) + "    Knee B " + deg(2),
                    l.mode == vitru::SuspensionMode::Off && r.mode == vitru::SuspensionMode::Off ?
                        "Suspension OFF" : actualStroke*100 + .01 < strokeCm ?
                        "LIMIT: check X axes, bend and travel" : "Scale " + reading(arbiter->sandboxScale()) + "x"
                };
            }
            else {
                list.heading = "Suspension configuration";
                add("SUSPENSION TYPE", field(types[int(l.mode)], types[int(r.mode)]));
                add("SELECT LEG", side);
                section("Mechanical properties");
                add("SPRING / SERVO STIFFNESS", field(to_string(l.stiffnessKNm)+" kN/m",to_string(r.stiffnessKNm)+" kN/m"));
                add("DAMPING RATIO", field(reading(.01*l.dampingPercent),reading(.01*r.dampingPercent)));
                add("MAX COMPRESSION", field(to_string(l.travelCm)+" cm",to_string(r.travelCm)+" cm"));
                section("Active stabilization / ACTIVE and HYBRID");
                add("FOOT PLANTING", toggle(l.plant,r.plant));
                add("AUTO LEVEL PELVIS", toggle(l.level,r.level));
                add("ANKLE COMPENSATION", toggle(l.ankle,r.ankle));
                section("Articulation and project");
                add("CONFIGURE LEG ARTICULATION");
                add("PREVIEW SUSPENSION");
                add("COMMIT SUSPENSION");
                add("RETURN TO CONFIGURATION");
                p.footerLine2 = "[11]: Commit    Layer 2 [10]: Drop test    [3]: Save project";
                double kg = 0;
                for (const auto& n : nodes) if (n.enabled) kg += n.mass;
                const double load = .5*kg*9.80665;
                auto sag = [&](const vitru::LegSuspension& x) {
                    return x.mode == vitru::SuspensionMode::Passive ?
                        reading(load / (10.*x.stiffnessKNm)) + " cm" : string("--");
                };
                hud.inlineDetails = { "Earth estimate / equal support",
                    "Per leg " + reading(load/1000.) + " kN",
                    "Passive sag L " + sag(suspensionDraft[0]) + "   R " + sag(suspensionDraft[1]),
                    "Gyro ON    Level target: 20% of shared travel" };
            }
        }
        else if (page == Page::Gait) {
            const auto& g = walk.config;
            const string target = walk.source ? behaviors[walk.source].name : "WALKING";
            const string phase = to_string(int(std::round(100*walk.phase))) + "%";
            p.panelContextLine = "LOCOMOTION / " + target + (walk.changed ? " *" : "");
            list.heading = "Kinematic preview";
            add("PLAYBACK",walk.running ? "RUN" : "PAUSE");
            add("PHASE",phase);
            add("RESET");
            section("Gait settings");
            add("PATTERN",g.loop ? "WALK LOOP" : "STEP + CLOSE");
            add("DIRECTION",g.backward ? "BACKWARD -Z" : "FORWARD +Z");
            add("LEAD FOOT",g.rightFirst ? "RIGHT" : "LEFT");
            add("STEP LENGTH",to_string(g.stepCm)+" cm");
            add("FOOT CLEARANCE",to_string(g.clearanceCm)+" cm");
            add("STANCE DROP",to_string(g.crouchCm)+" cm");
            add("CADENCE",to_string(g.stepsPerMinute)+" steps/min");
            add("DOUBLE SUPPORT",to_string(g.doubleSupport)+"%");
            section("State management");
            add("COMMIT GAIT",walk.source ? target : "CREATE WALKING");
            add("RETURN");
            if (status.empty()) hud.objectLine = walk.valid ? target+"    "+phase+"    "+
                (walk.frame.swing<0 ? "DOUBLE SUPPORT" : walk.frame.swing ? "RIGHT SWING" : "LEFT SWING")
                : walk.problem;
            hud.helpLine = "W/S: Select    A/D: Change    E: Activate    TAB: Panel    Q: Back";
            if (walk.valid) hud.inlineDetails = {
                string(120./walk.duration + .001 < g.stepsPerMinute ? "LIMITED    " : "NORM    ") +
                    reading(120./walk.duration) + " steps/min    Cycle " + reading(walk.duration) + " s",
                "Travel " + reading(walk.frame.progress) + " m    Scale " + reading(walk.scale) + " m/unit",
                "Foot lift L/R   " + reading(100*walk.frame.lift[0]) + " / " + reading(100*walk.frame.lift[1]) + " cm",
                "Cyan: Left    Amber: Right    Green: Planted" };
            p.footerLine1 = "W/S: Select    A/D: Adjust    E: Activate    TAB: Hide    Q: Back";
            p.footerLine2 = "Flat ground    Cadence limited by joint speeds    [12]: Commit";
        }
        else if (page == Page::StateManager) {
            p.panelContextLine = string(name()) + " - FSM STATE MANAGER";
            list.heading = "State management";
            add("SELECT STATE", stateLabel());
            const char* bases[] = { "INHERIT IDLE", "REST POSE", "COPY SELECTED" };
            add("CREATE STATE", bases[creationMode]);
            add("RENAME STATE", behaviorIndex ? "" : "LOCKED");
            add("DELETE STATE", behaviorIndex ? "" : "LOCKED");
            section("State configuration");
            add("DEFAULT ARTICULATION", behaviors[behaviorIndex].inheritIdle ? "IDLE + OVERRIDES" : "REST + OVERRIDES");
            add("BEHAVIOR / TRACKING");
            if (skeletonType() == vitru::LinkedSkeleton::FrameZ50)
                add("PROCEDURAL LOCOMOTION", behaviorIndex ? (behaviors[behaviorIndex].gait.authored ?
                    "EDIT" : "SET UP") : "WALKING");
            else add("STATE TRANSITIONS", "RESERVED");
            add("PREVIEW STATE");
            section("Project management");
            add("SAVE LINKED_PARTICLE PROJECT");
            add("SAVE PROJECT AS");
            add("RETURN TO CONFIGURATION");
            p.footerLine2 = "A/D: State or starting pose    E: Open    TAB: Hide    Q: Configuration";
            if (status.empty()) hud.objectLine = stateLabel() + "    " + to_string(behaviors.size()) +
                " state(s)" + (dirty ? "    * Unsaved" : "");
        }
        else if (page == Page::StatePose) {
            const auto& n = nodes[selected];
            const auto& joint = n.offset;
            p.panelContextLine = "DEFAULT ARTICULATION / " + behaviors[behaviorIndex].name;
            list.heading = "Particle configuration";
            add("SELECT PARTICLE", n.name);
            if (joint.kind == JointKind3D::Revolute && selected != Master) {
                const auto& q = states[selected].atAxis(previewAxis, joint.axis);
                add(string("REVOLUTE { ") + (jogging ? "" : "*") + axes[previewAxis] + " }",
                    string(jogging ? "*" : "") + unitLabel(q.position, joint.kind));
            }
            else if (selected != Master && joint.kind == JointKind3D::Prismatic)
                add("PRISMATIC", distanceLabel(states[selected].position));
            else add("JOINT", "FIXED");
            add("RESET SELECTED AXIS");
            section("Sub-link configuration");
            string id = "NONE";
            vitru::SubLinkPreviewPose link{};
            if (hasLinks()) {
                const auto& def = visual(selected)->definitions[subIndex];
                id = vitru::subLinkSlotName(def.slotIndex);
                link = visual(selected)->links[def.slotIndex].pose;
            }
            add("SELECT SUB-LINK", id);
            for (int k=0; k<3; ++k)
                add(k == 0 ? "PITCH" : k == 1 ? "YAW" : "ROLL",
                    available(4+k) ? reading(component(link.rotationDegrees,k)) + " DEG" : "NONE");
            add("SLIDE", available(7) ? distanceLabel(link.slide) : "NONE");
            add("RESET SELECTED SUB-LINK");
            section("Pose management");
            add("RESET STATE POSE");
            add("COMMIT STATE POSE");
            add("RETURN TO STATE MANAGER");
            p.footerLine1 = jogging ? "A/D: Jog    E or Q: Finish jog" :
                "A/D: Change    E: Jog axis / reset link field / activate    TAB then LMB: Pick";
            p.footerLine2 = "Reset returns to " + string(behaviors[behaviorIndex].inheritIdle ? "IDLE" : "mechanical rest") +
                "    [11]: Commit    Q: Back";
            if (status.empty()) hud.objectLine = stateLabel() + "    " + n.name +
                (poseDraft != behaviors[behaviorIndex].pose ? "    * Draft" : "");
            hud.helpLine = panel ? p.footerLine1 : "LMB: Pick particle    TAB: Show panel    Q: Back";
        }
        else if (page == Page::Tracking || page == Page::StatePreview) {
            const auto& idle = tracking();
            p.panelContextLine = "BEHAVIOR / TRACKING / " + behaviors[behaviorIndex].name;
            list.heading = "Targeting envelope";
            add("HORIZONTAL", to_string(idle.width) + " DEG");
            add("VERTICAL", to_string(idle.height) + " DEG");
            add("EDGE THRESHOLD", to_string(idle.edge) + "%");
            section("Body orientation");
            add("ALIGN DELAY", pelvisYawMode() ? "CHEST MODE ONLY" : to_string(idle.delayMs) + " MS");
            add(pelvisYawMode() ? "PELVIS REALIGN" : "ROOT TURN", to_string(idle.turnRate) + " DEG/S");
            add("LOWER BODY FOLLOW", idle.follow ? (pelvisYawMode() ? "ON LIMIT" : "ON") : "OFF");
            static const char* arms[] = { "OFF", "RIGHT", "LEFT", "BOTH" };
            add("ARM TRACKING", arms[idle.arm]);
            section("Procedural animation");
            add("CHEST SWAY", to_string(idle.sway) + " DEG");
            add("SWAY PERIOD", to_string(idle.period) + " S");
            add("TORSO YAW SOURCE", pelvisYawMode() ? "PELVIS" : "CHEST");
            add("PREVIEW STATE");
            add("RETURN TO STATE MANAGER");
            p.footerLine2 = "Preview: Mouse aim   TAB: Cockpit   LMB: Reset   Q: Stop";
            if (status.empty()) hud.objectLine = stateLabel() +
                (nodes[Chest].revoluteAxes()[1].enabled ? "    Upper chest yaw" :
                    idle.follow && !isPlatform(Base) ? "    Chest Y off / root yaw" : "    Chest Y off / root held");
            if (pelvisYawMode() && status.empty())
                hud.objectLine = stateLabel() + (pelvisYawReady() ?
                    "    Pelvis Y available / torso first" : "    PELVIS Y: check axis, pivot and roll");
            if (aim.running) {
                hud.contextLine = "SUB-LAYER_14    " + stateLabel() + (aim.cockpit ? " / COCKPIT" : " / OBSERVER");
                if (pelvisYawMode()) {
                    const auto& w = aim.waist;
                    hud.objectLine = "TORSO " + to_string(int(round(w.torso))) + "   PELVIS " +
                        to_string(int(round(w.lowerBody))) + "   TWIST " + to_string(int(round(w.twist())));
                    const string phase = !pelvisYawReady() ? "CHECK PELVIS Y" : w.following ?
                        "REALIGN" : aim.yawTrack ? "TWIST / LIMIT" : "HOLD";
                    hud.inlineDetails = { "WAIST CONTROL  /  " + phase,
                        "Torso " + reading(w.torso) + " deg    Pelvis " + reading(w.lowerBody) + " deg",
                        "Twist " + reading(w.twist()) + " deg    Joint Y " + reading(angle(Z50Pelvis,1)) + " deg",
                        "Kinematic preview / no turning steps" };
                }
                else {
                    hud.objectLine = "ROOT " + to_string(int(round(aim.heading))) + "   CHEST Y " +
                    to_string(int(round(angle(Chest,1)))) + "   CHEST X " + to_string(int(round(angle(Chest,0))));
                }
                const float y = (aim.yaw-aim.heading)*vgjoint::rad, x = aim.pitch*vgjoint::rad;
                const float cosine = dot(aim.headDirection, make_float3(sinf(y)*cosf(x),-sinf(x),cosf(y)*cosf(x)));
                hud.objectLine += "   HEAD ERROR " + to_string(int(round(acosf(std::clamp(cosine,-1.f,1.f))/vgjoint::rad))) + " DEG";
                hud.helpLine = "Mouse: Aim   TAB: Change view   LMB: Reset   E / Q: Stop";
            }
        }
        else if (page == Page::Cases) {
            static const char* labels[] = {"OPEN", "FIST", "RANGED GRIP", "MELEE GRIP"};
            const auto& node = nodes[selected];
            const auto& c = node.alignment[caseSlot];
            p.panelContextLine = string(node.name) + " - HARDPOINT CASES";
            list.heading = "Live preview / default CASE_" + to_string(node.defaultCase);
            add("SELECT CASE", "CASE_" + to_string(caseSlot) + " / " + labels[caseSlot]);
            add("LOAD MESH", visual(selected) ? visual(selected)->name.substr(0, 22) : "NONE");
            add("CLEAR THIS CASE");
            section("Mesh alignment in wrist space");
            add("X OFFSET", distanceLabel(c.position.x));
            add("Y OFFSET", distanceLabel(c.position.y));
            add("Z OFFSET", distanceLabel(c.position.z));
            add("PITCH", to_string(int(c.degrees.x)));
            add("YAW", to_string(int(c.degrees.y)));
            add("ROLL", to_string(int(c.degrees.z)));
            section("Assembly");
            add("SET AS DEFAULT");
            add("SKELETON");
            p.footerLine2 = "Q: Return to default   /   Empty cases show the hardpoint";
        }
        else if (page == Page::Skeleton) {
            p.panelContextLine = string(name()) + " - SKELETON";
            list.heading = "Particle and connection";
            const auto& node = nodes[selected];
            add("SELECT PARTICLE", node.name);
            add("LOAD STATIC PARTICLE", visual(selected) ? visual(selected)->name.substr(0, 22) : "NONE");
            add("CLEAR MESH");
            section("Particle Setup:");
            add("ADJUST PARTICLE RADIUS", radiusLabel(node.radius));
            add("DISPLAY MODE", 
                node.displayMode == DisplayMode::Wireframe ? "WIREFRAME" : node.displayMode == DisplayMode::RenderAndCollision ? "RENDER + COLLISION" : "RENDER");
            add("RENDER CAGE", node.renderCage ? "ON" : "OFF");
            section("Next Sub-Layer:");
            if (node.hardpoint()) add("HARDPOINT CASES", "CASE_" + to_string(node.defaultCase));
            else add("CHILD NODE", childDirection(candidate));
            add("MASS AND COLLISION");
            add("PREVIEW / SAVE ASSEMBLY");
            section("Prev Layer:");
            add("RETURN TO CONFIGURATION");
        }
        else if (page == Page::Configure) {
            p.panelContextLine = string(name()) + " - JOINT CONFIGURATION";
            list.heading = std::string(nodes[selected].name) + " -> " + nodes[candidate].name;
            add("JOINT TYPE", jointNames[int(draft.kind)]);
            const bool rev = draft.kind == JointKind3D::Revolute;
            const auto& a = draftAxes[draft.axis];
            if (rev) {
                add(string("LOCAL AXIS { ") + axes[draft.axis] + " } " + (a.enabled ? "[ENABLED]" : "[NONE]"));
                p.footerLine2 = "Row 2: A/D axis    E: Enable / disable    Limits and speed per axis";
            }
            else add("LOCAL AXIS", axes[draft.axis]);
            add("MIN", rev && !a.enabled ? "NONE" : unitLabel(rev ? a.lower : draft.lower, draft.kind));
            add("MAX", rev && !a.enabled ? "NONE" : unitLabel(rev ? a.upper : draft.upper, draft.kind));
            add("MAX SPEED / S", rev && !a.enabled ? "NONE" : unitLabel(rev ? a.maxSpeed : draftDrive.maxSpeed, draft.kind));
            section("Child rest orientation (degrees)");
            add("PITCH", to_string(int(draft.restDegrees.x)));
            add("YAW", to_string(int(draft.restDegrees.y)));
            add("ROLL", to_string(int(draft.restDegrees.z)));
            section("Connection");
            add("COMMIT JOINT");
            add("MESH NODE");
        }
        else if (page == Page::Physics) {
            p.panelContextLine = string(name()) + " - PARTICLE PROPERTIES";
            const auto& n = nodes[selected];
            list.heading = n.name;
            add("MASS KG", to_string(int(n.mass)) + " / STEP " + to_string(int(pow(10, axis))));
            add("COLLISION SHAPE", shapeNames[int(n.kind)]);
            const auto shape = n.collision({});
            add(n.kind == CollisionKind3D::Capsule ? "CAP RADIUS X/Z" : "SCALE X", distanceLabel(shape.scale.x));
            add("SCALE Y", distanceLabel(shape.scale.y));
            add("SCALE Z", distanceLabel(shape.scale.z));
            add(string("PASSIVE kJ / ") + groupLabel(selected, skeletonType()), isPlatform(selected) ? "N/A" : to_string(n.passiveKJ));
            add("SKELETON");
            p.footerLine2 = "E: Change mass step    Q: Back    Collision axes have a 0.0039 floor";
        }
        else if (page == Page::Preview) {
            p.panelContextLine = string(name()) + " - KINEMATIC PREVIEW";
            list.heading = "Actuator";
            addActuator();
            add("SUB-LINKS / EMITTERS");
            add("RESET ALL");
            section("Save linked particle");
            add("SAVE AS", activeName.empty() ? "UNTITLED" : activeName);
            add("SAVE LINKED_PARTICLE PROJECT");
            section("Return");
            add("SKELETON");
            add("RETURN TO CONFIGURATION");
            section("Measurements");
            add("ENTITY COM AND ENERGY");
            add("COMPONENT DAMAGE / EVENTS", damage.destroyed() ? "UNIT LOST" :
                damage.detached(selected, skeletonType()) ? "DETACHED" : "");
            p.footerLine2 = "Current / target    Row 4: Reset all    VLPA saves rest pose";
        }
        else if (page == Page::Damage) {
            damagePanel(p);
            return p;
        }
        else if (page == Page::Diagnostics) {
            const double scale = lengthScales[lengthPreset];
            const auto sample = sampleDiagnostics();
            p.panelContextLine = string(name()) + " - CENTER OF MASS AND ENERGY";
            list.heading = "Kinematic preview";
            p.footerLine1 = "W/S: Select    A/D: Adjust    E: Activate    Q: Preview";
            addActuator();
            add("METERS PER UNIT", reading(scale));
            add("GRAVITY FOR PE", gravityLabels[gravityPreset]);
            add("BASE MASS", !isPlatform(Base) || !nodes[Base].enabled ? "NO BASE" : includeBase ? "INCLUDED" : "EXCLUDED");
            add("CLEAR PEAK KE");
            add("BACK TO PREVIEW");
            auto info = [&](string label, string value) {
                list.rows.push_back({ label, value, false, false });
            };
            if (sample.valid) {
                section("Entity   /   " + to_string(sample.count) + " particles   /   " + reading(sample.mass) + " kg");
                info("COM from master (m)", xyz(sample.center));
                info("COM velocity (m/s)", xyz(sample.velocity));
                info("P (kg m/s)", xyz(sample.momentum));
                info("L at COM (kg m^2/s)", xyz(sample.angularMomentum));
                section("Energy in joules   /   PE zero at master height");
                info("Translation / spin", reading(sample.translation) + " / " + reading(sample.rotation));
                info("KE / peak KE", reading(sample.kinetic()) + " / " + reading(peakKinetic));
                info("PE / mechanical", reading(sample.potential) + " / " + reading(sample.mechanical()));
                const auto& link = sample.links[selected];
                info("Selected KE", link.included ? reading(link.translation + link.rotation) : "EXCLUDED");
                hud.objectLine = "MASS " + reading(sample.mass) + " kg    KE " + reading(sample.kinetic()) +
                    " J    PEAK " + reading(peakKinetic) + " J";
            }
            else {
                section("Invalid rig or sample");
                hud.objectLine = "MEASUREMENTS UNAVAILABLE";
            }
            p.footerLine2 = "Cyan: physical COM    XYZ in world axes    Scale and gravity affect readings only";
            hud.helpLine = panel ? p.footerLine1 : "TAB: Show panel    RMB: Menu    Q: Preview";
        }
        else if (page == Page::SubLink) {
            p.panelContextLine = string(name()) + " - SUB-LINK PREVIEW";

            const auto& v = *visual(selected);
            const auto& def = v.definitions[subIndex];
            const auto pose = v.links[def.slotIndex].pose;

            list.heading = nodes[selected].name;
            add("SELECT SUB-LINK", vitru::subLinkSlotName(def.slotIndex));

            for (int k = 0; k < 3; k++) {
                auto r = pose.rotationDegrees;
                add(k == 0 ? "PITCH" : k == 1 ? "YAW" : "ROLL", available(k + 1) ? to_string(int(component(r, k))) + " DEG" : "NONE");
            }

            add("SLIDE", available(4) ? distanceLabel(pose.slide) : "NONE");
            add("RESET SUB-LINK");
            add("ASSEMBLY PREVIEW");
        }
        else {
            const bool joint = page == Page::Joint;
            p.panelContextLine = string(name()) + (joint ? " - JOINT NODE" : " - MESH NODE");
            const string connection = string(nodes[selected].name) + " -> " + childDirection(candidate);

            hud.objectLine = connection;
            list.heading = string(joint ? "{JOINT: " : "{MESH: ") + connection + "}";
            section(joint ? "Offset joint node:" : "Offset Mesh Particle:");
            const auto& v = joint ? draft.joint : draft.child;

            add("X OFFSET", distanceLabel(v.x));
            add("Y OFFSET", distanceLabel(v.y));
            add("Z OFFSET", distanceLabel(v.z));
            section("Next/Prev Sub-layer:");

            if (joint) {
                add("CHILD MESH", nodes[candidate].name);
            }
            else {
                add("SET JOINT CONFIGURATION");
                add("JOINT CHILD NODE", nodes[selected].name);
            }
        }
    }

    p.sections.push_back(std::move(list));
    return p;
}

WorkspaceMenuPresentation LinkedParticlesWorkspace::buildMenu() const {
    WorkspaceMenuPresentation menu;
    if (operation || !active() || panel || !picked || aim.running) return menu;

    auto& items = menu.items;
    if (page != Page::Skeleton) {
        items.push_back({ "Show current panel",Show,true });
        if (editing()) {
            if (page == Page::Configure) items.push_back({ "Commit joint",Commit,true });
            items.push_back({ "Discard connection edit",Cancel,true });
        }
        else {
            if (page == Page::Preview) {
                items.push_back({ "Reset all joints and sub-links",ResetRig,true });
                items.push_back({ "Entity COM and energy",OpenDiagnostics,true });
                items.push_back({ "Component damage and events",OpenDamage,true });
                items.push_back({ "Save linked project",SaveRig,true });
            }
            if (page == Page::Damage) {
                items.push_back({ "Test impact",TestHit,canHit() });
                items.push_back({ "Restore damage and AAPSA",RestoreDamage,true });
            }
            if (page == Page::Diagnostics)
                items.push_back({ "Clear peak kinetic energy",ClearPeak,true });
            items.push_back({ "Previous panel",BackPanel,true });
        }
        return menu;
    }

    items.push_back({ string(name()) + " - Select particle",0,false });

    for (int i = 0; i < nodeCount(); i++)
        if (nodes[i].enabled) items.push_back({ string(i == selected ? "* " : "  ") + nodes[i].name, PickNode + i, true });

    items.push_back({ "Load / replace static particle",Load,true });
    items.push_back({ "Clear mesh",Clear,visual(selected) != nullptr });
    items.push_back({ "Edit parent connection",Edit,selected != Master });
    items.push_back({ "Mass and collision",OpenPhysics,true });
    items.push_back({ "Preview / save assembly",OpenPreview,true });
    items.push_back({ "Open skeleton panel",Show,true });

    return menu;
}

bool LinkedParticlesWorkspace::handleMenuCommand(int command, WorkspaceServices & s) {
    if (operation || !active() || panel || !picked) return false;

    if (command == Show) { 
        panel = true; 
        return true; 
    }

    if (page != Page::Skeleton) {
        if (command == BackPanel) {
            back(s); return true;
        }
        if (page == Page::Preview && command == OpenDamage) {
            openDamage();
            return true;
        }
        if (page == Page::Damage && command == TestHit && canHit()) {
            testImpact();
            return true;
        }
        if (page == Page::Damage && command == RestoreDamage) {
            restoreDamage();
            return true;
        }
        if (page == Page::Preview && command == OpenDiagnostics) {
            openDiagnostics();
            return true;
        }
        if (page == Page::Diagnostics && command == ClearPeak) {
            peakKinetic = 0;
            return true;
        }
        if (page == Page::Preview && command == ResetRig) {
            resetPose(); 
            return true; 
        }
        if (page == Page::Preview && command == SaveRig) {
            saveAssembly(); 
            panel = true; 
            row = 5; return true;
        }
        if (page == Page::Configure && command == Commit) { 
            panel = true; 
            row = 8; 
            advance(s); 
            return true; 
        }

        if (command != Cancel || !editing()) return false;
        page = Page::Skeleton; row = ChildNodeRow; return true;
    }

    if (command >= PickNode && command < PickNode + nodeCount() && nodes[command - PickNode].enabled) select(command - PickNode);
    else if (command == OpenPhysics) { panel = true; page = Page::Physics; row = 0; }
    else if (command == OpenPreview) preview();
    else if (command == Load) loadRequested = true;
    else if (command == Clear) {
        clearMesh(selected);
        row = 0;
    }
    else if (command == Edit && selected != Master) startEdit(selected);
    else return false;

    return true;
}
