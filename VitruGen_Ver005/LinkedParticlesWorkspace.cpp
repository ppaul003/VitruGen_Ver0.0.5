#include "renderer_Euclid.h"
#include "LinkedParticlesWorkspace.h"
#include "Camera.h"
#include "Grid3DSelection.h"
#include <GL/freeglut.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
using Action = WorkspaceInputAction;
using Layer = TheArbiter::ApplicationLayer;
using glm::vec3;
constexpr const char* modes[] = { "MS_TEST", "MS_NODE", "VEHICLE_NODE", "SHIP_NODE" };
enum MenuCommand { PickNode = 100, Load = 200, Clear, Edit, Show, Cancel };
std::string distanceLabel(float value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.3f", value);
    return text;
}
std::string radiusLabel(float value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.4f", value);
    return text;
}
void line(vec3 a, vec3 b) {
    glBegin(GL_LINES);
    glVertex3f(a.x,a.y,a.z);
    glVertex3f(b.x,b.y,b.z);
    glEnd();
}
void marker(vec3 p, vec3 color, float size) {
    glPointSize(size);
    glColor3f(color.x,color.y,color.z);
    glBegin(GL_POINTS);
    glVertex3f(p.x,p.y,p.z);
    glEnd();
}
}

struct LinkedParticlesWorkspace::Visual {
    std::string name;
    float sourceRadius = 0;
    bool fill = false;
    EuclidRenderer::ParticleMesh base;
    struct Attachment {
        EuclidRenderer::ParticleMesh mesh;
        vitru::SubLinkPreviewTransform rest;
        float scale = 1;
    };
    std::array<Attachment, vitru::kSubLinkSlotCount> links;
    void draw(EuclidRenderer& renderer, float radius, bool selected, bool wireframe) const {
        // Keep the authored fit and uniformly scale the full VSPA assembly,
        // including attachment pivot/center offsets, about the particle center.
        const float ratio = radius / sourceRadius;
        glPushMatrix();
        glScalef(ratio, ratio, ratio);
        // Dense Marching Cubes triangle outlines cover surface shading when
        // selected. Keep the normal filled material pass; highlight wireframe
        // only in wireframe mode. The node selection ring is drawn separately.
        renderer.drawLinkedMesh(base, sourceRadius, fill, 1.0f, selected && wireframe, wireframe);
        for (const auto& link : links) {
            const auto& t = link.rest.centerOffset;
            const auto& r = link.rest.restRotationDegrees;
            glPushMatrix();
            glTranslatef(t.x,t.y,t.z);
            glRotatef(r.z,0,0,1);
            glRotatef(r.y,0,1,0);
            glRotatef(r.x,1,0,0);
            renderer.drawLinkedMesh(link.mesh,sourceRadius,false,link.scale,false,wireframe);
            glPopMatrix();
        }
        glPopMatrix();
    }
};

// Parent-before-child order. A socket exists before its particle or mesh does.
LinkedParticlesWorkspace::LinkedParticlesWorkspace() : nodes{{
    {"COM/MASTER", -1, {}, true},
    {"UPPER CHEST", Master, {}},
    {"NECK", Chest, {}},
    {"HEAD", Neck, {}},
    {"LEFT ARM", Chest, {}},
    {"RIGHT ARM", Chest, {}},
    {"LEFT HAND", LeftArm, {}},
    {"RIGHT HAND", RightArm, {}},
    {"LEFT STOW", Chest, {}},
    {"RIGHT STOW", Chest, {}},
    {"BASE NODE", Master, {}}
}} {}
LinkedParticlesWorkspace::~LinkedParticlesWorkspace() = default;
bool LinkedParticlesWorkspace::initialize(WorkspaceServices& s) {
    arbiter = s.arbiter;
    return arbiter != nullptr;
}
bool LinkedParticlesWorkspace::active() const { return arbiter && arbiter->isActiveWorkspace(); }
void LinkedParticlesWorkspace::camera(WorkspaceServices& s) const {
    if (!s.camera || !arbiter) return;
    const auto mode = arbiter->isDomainSelection() ? CameraProcessor::CAM_STANDARD_3D_ORBIT :
        armed ? CameraProcessor::CAM_SINGLE_PARTICLE_WORKPLANE_LOCKED :
                CameraProcessor::CAM_SINGLE_PARTICLE_ORBIT_CLOSE;
    if (s.camera->getBehaviorMode() != mode) s.camera->setBehaviorMode(mode);
}
void LinkedParticlesWorkspace::enter(WorkspaceServices& s) {
    arbiter = s.arbiter;
    row = 0;
    camera(s);
}
void LinkedParticlesWorkspace::exit(WorkspaceServices&) {
    armed = picked = panel = loadRequested = false;
    page = Page::Skeleton;
    targets = {};
}
void LinkedParticlesWorkspace::shutdown() {
    for (auto& node : nodes) node.visual.reset();
}
void LinkedParticlesWorkspace::update(const WorkspaceFrameContext&, WorkspaceServices&) {}

bool LinkedParticlesWorkspace::takeNodeLoad() {
    const bool requested = loadRequested;
    loadRequested = false;
    return requested;
}
bool LinkedParticlesWorkspace::assignNodeAsset(const vitru::StaticParticleAsset& asset, WorkspaceServices& s) {
    if (!active() || !picked || page != Page::Skeleton || !s.renderer ||
        !asset.validate() || !std::isfinite(asset.collision.radius) || asset.collision.radius <= 0) return false;
    auto model = std::make_unique<Visual>();
    model->name = asset.name;
    model->sourceRadius = asset.collision.radius;
    model->fill = asset.anchor.fitMode == vitru::ParticleFitMode::Fill;
    if (!s.renderer->uploadStaticMesh(asset,model->base)) return false;
    for (const auto& link : asset.subLinks) {
        if (!link.attachment) continue;
        auto& part = model->links.at(link.slotIndex);
        if (!s.renderer->uploadStaticMesh(*link.attachment,part.mesh)) return false;
        part.rest = vitru::evaluateSubLinkPreview(link,{});
        part.scale = link.meshScale;
    }
    auto& node = nodes[selected];
    // First successful load adopts the asset radius unless the user already
    // set it. Subsequent mesh replacements and CLEAR MESH retain node settings.
    if (!node.radiusConfigured) {
        node.radius = std::clamp(asset.collision.radius, kParticleRadiusMin, kParticleRadiusMax);
        node.radiusConfigured = true;
    }
    node.visual = std::move(model);
    return true;
}

void LinkedParticlesWorkspace::cycleChild(int direction) {
    for (int n = 1; n <= NodeCount; ++n) {
        const int i = (candidate + n * direction + NodeCount) % NodeCount;
        if (nodes[i].parent == selected) { candidate = i; return; }
    }
    candidate = -1;
}
std::string LinkedParticlesWorkspace::childDirection(int id) const {
    if (id < 0) return "NONE";
    if (id == Base) return "TO BASE";
    std::string name = nodes[id].name;
    std::replace(name.begin(), name.end(), ' ', '_');
    return "TO " + name;
}
void LinkedParticlesWorkspace::select(int id) {
    selected = id;
    candidate = 0;
    cycleChild(1);
    if (id == Master) candidate = Base;
    armed = false;
    picked = true;
    row = 0;
    page = Page::Skeleton;
}
void LinkedParticlesWorkspace::startEdit(int id) {
    if (id <= Master || id >= NodeCount) return;
    selected = nodes[id].parent;
    candidate = id;
    draft = nodes[id].offset;
    page = Page::Joint;
    panel = true;
    row = 0;
}
bool LinkedParticlesWorkspace::available(int i) const {
    if (arbiter->isDomainSelection()) return i != 2 || skeleton == 0;
    if (arbiter->isWorkspaceConfiguration()) return i != 2;
    if (page == Page::Skeleton) {
        if (i == ClearMeshRow) return nodes[selected].visual != nullptr;
        if (i == ChildNodeRow) return candidate >= 0;
    }
    return true;
}
void LinkedParticlesWorkspace::moveRow(int d) {
    const int count = arbiter->isDomainSelection() ? 3 : arbiter->isWorkspaceConfiguration() ? 4 :
        page == Page::Skeleton ? SkeletonRowCount : page == Page::Joint ? 4 : 5;
    do { row = (row + d + count) % count; } while (!available(row));
}
void LinkedParticlesWorkspace::back(WorkspaceServices& s) {
    if (arbiter->isDomainSelection()) {
        arbiter->requestReturnToGlobalShell(TheArbiter::WorkspaceDomain::GRID_3D);
    } else if (arbiter->isWorkspaceConfiguration()) {
        arbiter->setApplicationLayer(Layer::DOMAIN_SELECTION);
        row = 2;
    } else if (page != Page::Skeleton) {
        panel = true;
        if (page == Page::Mesh) { page = Page::Joint; row = 3; }
        else { page = Page::Skeleton; row = ChildNodeRow; }
    } else if (panel) panel = false;
    else if (picked || armed) picked = armed = false;
    else { arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION); row = 3; }
    camera(s);
}
void LinkedParticlesWorkspace::adjust(int d, WorkspaceServices& s) {
    if (arbiter->isDomainSelection()) {
        if (row == 0) vitru::cycleGrid3DWorkspace(*arbiter,d);
        if (row == 1) skeleton = (skeleton + d + 4) % 4;
    } else if (arbiter->isWorkspaceConfiguration()) {
        if (row == 0) slice = std::clamp(slice+d,-63,63);
        if (row == 1) height = std::clamp(height+d,-63,63);
    } else if (page == Page::Skeleton) {
        auto& node = nodes[selected];
        switch (row) {
        case SelectParticleRow: {
            int i = selected;
            do { i = (i+d+NodeCount)%NodeCount; } while (!nodes[i].enabled);
            select(i);
            break;
        }
        case RadiusRow:
            node.radius = std::clamp(node.radius + d * kParticleRadiusStep,
                kParticleRadiusMin, kParticleRadiusMax);
            node.radiusConfigured = true;
            break;
        case DisplayModeRow: {
            const int count = static_cast<int>(DisplayMode::Count);
            node.displayMode = static_cast<DisplayMode>((static_cast<int>(node.displayMode)+d+count)%count);
            break;
        }
        case CageRow: node.renderCage = !node.renderCage; break;
        case ChildNodeRow: cycleChild(d); break;
        }
    } else if (row < 3) {
        auto& v = page == Page::Joint ? draft.joint : draft.child;
        v[row] = std::clamp(v[row]+d*kOffsetStep,-1.0f,1.0f);
    }
}
void LinkedParticlesWorkspace::advance(WorkspaceServices& s) {
    if (!available(row)) return;
    if (arbiter->isDomainSelection()) {
        if (row == 2 && skeleton == 0) {
            arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION);
            row = 0;
        }
    } else if (arbiter->isWorkspaceConfiguration()) {
        if (row == 3) {
            arbiter->setApplicationLayer(Layer::ACTIVE_WORKSPACE);
            row = 0;
            armed = picked = panel = false;
            targets = {};
        }
    } else if (page == Page::Skeleton) {
        switch (row) {
        case LoadMeshRow: loadRequested = true; break;
        case ClearMeshRow: nodes[selected].visual.reset(); row = LoadMeshRow; break;
        case ChildNodeRow: startEdit(candidate); break;
        case ReturnRow: panel = picked = false; row = 3;
            arbiter->setApplicationLayer(Layer::WORKSPACE_CONFIGURATION); break;
        }
    } else if (page == Page::Joint && row == 3) {
        page = Page::Mesh;
        row = 0;
    } else if (page == Page::Mesh && row == 3) {
        // Commit both offsets together, then select the newly enabled child.
        nodes[candidate].offset = draft;
        nodes[candidate].enabled = true;
        select(candidate);
    } else if (page == Page::Mesh && row == 4) back(s);
    camera(s);
}

bool LinkedParticlesWorkspace::allowsInputRepeat(const WorkspaceInputEvent& e) const {
    return (e.action == Action::Increase || e.action == Action::Decrease) &&
        ((arbiter->isWorkspaceConfiguration() && row < 2) ||
        (active() && panel && (page == Page::Skeleton ? row == RadiusRow : row < 3)));
}
bool LinkedParticlesWorkspace::handleInput(const WorkspaceInputEvent& e, WorkspaceServices& s) {
    if (!arbiter) return false;
    const auto a = e.action;
    if (a == Action::Back) { back(s); return true; }
    if (active() && a == Action::Toggle && picked) { panel = !panel; return true; }
    if (active() && !panel) {
        if (a == Action::Activate) {
            if (page != Page::Skeleton) panel = true;
            else { armed = !armed; picked = false; targets = {}; camera(s); }
            return true;
        }
        if (armed && a == Action::PointerDown && e.button == GLUT_LEFT_BUTTON) {
            int best = -1;
            double dist = 1.e20;
            for (int i = 0; i < NodeCount; ++i) {
                const auto& t = targets[i];
                if (t.radius <= 0) continue;
                const double r = std::hypot(e.x-t.x,e.y-t.y);
                if (r <= t.radius && (r < dist || (r == dist && best >= 0 && t.depth < targets[best].depth))) {
                    dist = r; best = i;
                }
            }
            if (best >= 0) { select(best); camera(s); }
            return true;
        }
        return false;
    }
    if (a == Action::Previous || a == Action::Next) moveRow(a == Action::Previous ? -1 : 1);
    else if (a == Action::Decrease || a == Action::Increase) adjust(a == Action::Decrease ? -1 : 1,s);
    else if (a == Action::Activate) advance(s);
    else return false;
    return true;
}

void LinkedParticlesWorkspace::render(const WorkspaceFrameContext& frame, WorkspaceServices& s) {
    if (!s.renderer || !arbiter || !frame.displayEnabled) return;
    auto& renderer = *s.renderer;
    if (arbiter->isDomainSelection()) { renderer.displayWorkspaceGrid3D(); return; }
    const int w = frame.viewportWidth, h = frame.viewportHeight;
    if (w <= 0 || h <= 0) return;
    const float box = static_cast<float>(renderer.getSimBoxSize());
    // Same slice spacing as EuclidRenderer::workplaneZ, regardless of grid preset.
    const vec3 origin(0,height*box/128.f,slice*box/128.f);
    const bool setup = arbiter->isWorkspaceConfiguration();
    const bool editing = page != Page::Skeleton;
    std::array<vec3,NodeCount> centers{}, pivots{};
    std::array<bool,NodeCount> visible{};
    visible[Master] = true;
    centers[Master] = origin;
    for (int i = 1; i < NodeCount; ++i) {
        const bool preview = editing && candidate == i;
        const auto& node = nodes[i];
        const auto& pose = preview ? draft : node.offset;
        visible[i] = !setup && (node.enabled || (preview && page == Page::Mesh));
        pivots[i] = centers[node.parent] + pose.joint;
        centers[i] = pivots[i] + pose.child;
    }

    glPushAttrib(GL_ALL_ATTRIB_BITS);
    glViewport(0,0,w,h);
    glMatrixMode(GL_PROJECTION);
    glPushMatrix();
    glLoadIdentity();
    const float aspect = float(w)/h;
    // Leave room for the panel and the runtime banner without changing pick coordinates.
    if (!setup && panel) glTranslatef(.30f,0,0);
    const float fov = renderer.getFOV();
    gluPerspective(fov,aspect,.002,200);
    glMatrixMode(GL_MODELVIEW);
    glPushMatrix();
    glLoadIdentity();
    const float zoom = frame.particleWorkspaceZs/256.f;
    // Keep the previous 45-degree framing while matching the shader's FOV.
    const float framing = std::tan(22.5f * .01745329252f) / std::tan(fov * .00872664626f);
    const float distance = (setup ? box * 1.65f : .56f) * zoom * framing;
    glTranslatef(0,0,-distance);
    if (!armed) {
        glRotatef(frame.phiRad*57.29578f,1,0,0);
        glRotatef(frame.thetaRad*57.29578f,0,1,0);
    }
    if (!setup) glTranslatef(0,-origin.y,-origin.z);
    glEnable(GL_DEPTH_TEST);
    renderer.displayWorkspaceGrid3D();
    if (setup || armed) renderer.drawLinkedWorkplane(slice);
    glUseProgram(0);
    glDisable(GL_LIGHTING);
    glDisable(GL_TEXTURE_2D);
    glDisable(GL_POINT_SPRITE_ARB);
    glDisable(GL_VERTEX_PROGRAM_POINT_SIZE_NV);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    for (int i = 0; i < NodeCount; ++i) {
        if (!visible[i]) continue;
        const auto& node = nodes[i];
        const auto p = centers[i];
        const bool focus = !setup && picked &&
            (editing ? page == Page::Mesh && i == candidate : i == selected);
        const bool wireframe = !setup && node.displayMode == DisplayMode::Wireframe;
        const bool hasMesh = !setup && node.visual != nullptr;
        const float4 color = i == Base ? make_float4(0,1,.25f,1) :
            i >= LeftHand ? make_float4(0,.25f,1,1) : make_float4(1,0,0,1);
        ParticleProxy3D proxy;
        proxy.position = make_float4(p.x,p.y,p.z,1);
        proxy.radius = node.radius;
        if (hasMesh) {
            glPushMatrix();
            glTranslatef(p.x,p.y,p.z);
            node.visual->draw(renderer, node.radius, focus, wireframe);
            glPopMatrix();
        }
        renderer.drawLinkedParticle(proxy, color, focus, wireframe, !hasMesh,
            !setup && node.displayMode == DisplayMode::RenderAndCollision,
            !setup && node.renderCage);
    }
    glUseProgram(0);
    glDisable(GL_VERTEX_PROGRAM_POINT_SIZE_NV);
    glDisable(GL_POINT_SPRITE_ARB);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_POINT_SMOOTH);
    glLineWidth(2);
    for (int i = 1; i < NodeCount; ++i) {
        const bool preview = editing && i == candidate;
        if (!visible[i] && !preview) continue;
        if (preview) glColor3f(1,.8f,.2f);
        else glColor3f(.67f,.74f,.84f);
        line(centers[nodes[i].parent],pivots[i]);
        if (visible[i]) {
            if (preview) glColor3f(.3f,1,.65f);
            line(pivots[i],centers[i]);
        }
        marker(pivots[i],{1,.85f,.12f},7);
    }
    if (visible[Base]) {
        glColor3f(.22f,.65f,.44f);
        line(centers[Base]-vec3(.065f,0,0),centers[Base]+vec3(.065f,0,0));
        line(centers[Base]-vec3(0,0,.065f),centers[Base]+vec3(0,0,.065f));
    }
    // Project the selected particle sphere into screen space for picking.
    GLdouble model[16], projection[16];
    GLint viewport[4];
    glGetDoublev(GL_MODELVIEW_MATRIX,model);
    glGetDoublev(GL_PROJECTION_MATRIX,projection);
    glGetIntegerv(GL_VIEWPORT,viewport);
    targets = {};
    for (int i = 0; i < NodeCount; ++i) {
        if (!visible[i]) continue;
        const auto p = centers[i];
        const bool focus = !setup && picked &&
            (editing ? page == Page::Mesh && i == candidate : i == selected);
        if (focus && nodes[i].visual && nodes[i].displayMode != DisplayMode::Wireframe) {
            // Camera-facing selection ring outside the proxy. It leaves the
            // shaded VSPA surface and the independent cage toggle intact.
            const vec3 right = glm::normalize(vec3(model[0],model[4],model[8]));
            const vec3 up = glm::normalize(vec3(model[1],model[5],model[9]));
            const float r = nodes[i].radius * 1.45f;
            glColor3f(1,.64f,.1f);
            glLineWidth(1.5f);
            glBegin(GL_LINE_LOOP);
            for (int k = 0; k < 64; ++k) {
                const float a = k * (6.28318530718f / 64);
                const vec3 q = p + r * (std::cos(a)*right + std::sin(a)*up);
                glVertex3f(q.x,q.y,q.z);
            }
            glEnd();
        }
        Target t;
        if (armed && gluProject(p.x,p.y,p.z,model,projection,viewport,&t.x,&t.y,&t.depth)
            && t.depth >= 0 && t.depth <= 1) {
            t.y = h-t.y;
            const double ex = model[0]*p.x + model[4]*p.y + model[8]*p.z + model[12];
            const double ey = model[1]*p.x + model[5]*p.y + model[9]*p.z + model[13];
            const double ez = model[2]*p.x + model[6]*p.y + model[10]*p.z + model[14];
            const double distanceToEye = std::sqrt(ex*ex + ey*ey + ez*ez);
            t.radius = std::max(12.0, .5*h*nodes[i].radius /
                (std::max(distanceToEye, .002)*std::tan(fov*.00872664626f)));
            targets[i] = t;
        }
    }
    // Highlight the joint on top of the particle even at the default zero offset.
    if (editing && page == Page::Joint) {
        marker(pivots[candidate],{1,.64f,.1f},19);
        marker(pivots[candidate],{.04f,.07f,.13f},14);
        marker(pivots[candidate],{1,.85f,.12f},9);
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
    list.push_back({"[2]: SKELETON NODE",modes[skeleton],true,row == 1});
    list.push_back({"[3]: PRESS E TO CONFIGURE SIM","",skeleton == 0,row == 2 && skeleton == 0});
    p.statusLine = skeleton == 0 ? "MS_TEST - FIXED PLATFORM" : "RESERVED - SELECT MS_TEST";
    p.statusTone = skeleton == 0 ? WorkspaceStatusTone::Ready : WorkspaceStatusTone::Warning;
    p.footerLine1 = "W/S: Select list    A/D: Change value";
    p.footerLine2 = "E: Configure    Q: Back one layer";
    return p;
}

WorkspacePresentation LinkedParticlesWorkspace::buildPresentation() const {
    if (!arbiter || arbiter->isDomainSelection()) return buildLayer1Presentation();
    WorkspacePresentation p;
    p.panelVisible = true;
    p.footerLine1 = "W/S: Select    A/D: Change value    E: Activate";
    p.footerLine2 = "Q: Back one layer";
    WorkspacePanelSection list;
    int nextRow = 0;
    auto section = [&](std::string heading) {
        p.sections.push_back(std::move(list));
        list = {};
        list.heading = std::move(heading);
    };
    auto add = [&](std::string label, std::string value = {}) {
        const int i = nextRow++;
        list.rows.push_back({"[" + std::to_string(i+1) + "]: " + label,value,available(i),row == i && available(i)});
    };
    if (arbiter->isWorkspaceConfiguration()) {
        p.workspaceName = "LAYER 2 -> GRID_3D MODE CONFIGURATION";
        p.layerLabel = "MODE: LINKED_PARTICLES";
        add("Z-POSITION",std::to_string(slice));
        add("Y-POSITION",std::to_string(height));
        add("LOAD LINKED_PARTICLE ASSET","DISABLED");
        add("PRESS E TO CONFIGURE SIM");
        p.statusLine = "MS_TEST - XY PLANE / MASTER NODE";
    } else {
        p.panelLayout = WorkspacePanelLayout::SubLayer;
        p.subLayerPanelLayout = WorkspaceSubLayerPanelLayout::SubLinkPreview;
        p.panelVisible = panel;
        p.workspaceName = "LINKED_PARTICLES MODE";
        p.subLayerLabel = "SUB-LAYER_" + std::to_string(static_cast<int>(page)) + " PANEL";
        p.footerLine2 = "TAB: Hide panel    Q: Back";
        auto& hud = p.runtimeStatus;
        hud.visible = true;
        hud.titleLine = "LAYER 3 -> LINKED_PARTICLES / MS_TEST";
        hud.contextLine = p.subLayerLabel;
        hud.objectLine = std::string("MASTER: COM    NODE: ") + nodes[selected].name;
        hud.helpLine = panel ? p.footerLine1 + "    TAB: Hide    Q: Back" :
            armed ? "LMB: Select node    E: Cancel    Q: Back" :
            picked ? "TAB: Open panel    RMB: Node menu    E: Select again    Q: Back" :
                     "E: Arm node selection    Q: Configuration";
        if (page == Page::Skeleton) {
            p.panelContextLine = "MS_TEST - SKELETON";
            list.heading = "Particle and connection";
            const auto& node = nodes[selected];
            add("SELECT PARTICLE",node.name);
            add("LOAD STATIC PARTICLE",node.visual ? node.visual->name.substr(0,22) : "NONE");
            add("CLEAR MESH");
            section("Particle Setup:");
            add("ADJUST PARTICLE RADIUS",radiusLabel(node.radius));
            add("DISPLAY MODE",node.displayMode == DisplayMode::Wireframe ? "WIREFRAME" :
                node.displayMode == DisplayMode::RenderAndCollision ? "RENDER + COLLISION" : "RENDER");
            add("RENDER CAGE",node.renderCage ? "ON" : "OFF");
            section("Next Sub-Layer:");
            add("CHILD NODE",childDirection(candidate));
            section("Prev Layer:");
            add("RETURN TO CONFIGURATION");
        } else {
            const bool joint = page == Page::Joint;
            p.panelContextLine = joint ? "MS_TEST - JOINT NODE" : "MS_TEST - MESH NODE";
            const std::string connection = std::string(nodes[selected].name) + " -> " + childDirection(candidate);
            hud.objectLine = connection;
            list.heading = std::string(joint ? "{JOINT: " : "{MESH: ") + connection + "}";
            section(joint ? "Offset joint node:" : "Offset Mesh Particle:");
            const auto& v = joint ? draft.joint : draft.child;
            add("X OFFSET",distanceLabel(v.x));
            add("Y OFFSET",distanceLabel(v.y));
            add("Z OFFSET",distanceLabel(v.z));
            section("Next/Prev Sub-layer:");
            if (joint) {
                add("CHILD MESH",nodes[candidate].name);
            } else {
                add("SET JOINT CONFIGURATION");
                add("JOINT CHILD NODE",nodes[selected].name);
            }
        }
    }
    p.sections.push_back(std::move(list));
    return p;
}

WorkspaceMenuPresentation LinkedParticlesWorkspace::buildMenu() const {
    WorkspaceMenuPresentation menu;
    if (!active() || panel || !picked) return menu;
    auto& items = menu.items;
    if (page != Page::Skeleton) {
        items.push_back({"Show connection panel",Show,true});
        items.push_back({"Discard connection edit",Cancel,true});
        return menu;
    }
    items.push_back({"MS_TEST - Select particle",0,false});
    for (int i = 0; i < NodeCount; ++i)
        if (nodes[i].enabled) items.push_back({std::string(i == selected ? "* " : "  ") + nodes[i].name,PickNode+i,true});
    items.push_back({"Load / replace static particle",Load,true});
    items.push_back({"Clear mesh",Clear,nodes[selected].visual != nullptr});
    items.push_back({"Edit parent connection",Edit,selected != Master});
    items.push_back({"Open skeleton panel",Show,true});
    return menu;
}
bool LinkedParticlesWorkspace::handleMenuCommand(int command, WorkspaceServices& s) {
    if (!active() || panel || !picked) return false;
    if (command == Show) { panel = true; return true; }
    if (page != Page::Skeleton) {
        if (command != Cancel) return false;
        page = Page::Skeleton; row = ChildNodeRow; return true;
    }
    if (command >= PickNode && command < PickNode+NodeCount && nodes[command-PickNode].enabled)
        select(command-PickNode);
    else if (command == Load) loadRequested = true;
    else if (command == Clear) { nodes[selected].visual.reset(); row = 0; }
    else if (command == Edit && selected != Master) startEdit(selected);
    else return false;
    return true;
}
