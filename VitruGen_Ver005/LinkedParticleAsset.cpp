#include "LinkedParticleAsset.h"
#include "StaticParticleAssetIO.h"
#include "JsonValue.h"
#include "particleRotation.cuh"
#include <cmath>
#include <set>
#include <fstream>
#include <algorithm>
#include <chrono>
#ifdef _WIN32
#include <Windows.h>
#endif
#include <stdexcept>

using namespace std;

namespace vitru {
    namespace fs = std::filesystem;
    const char* skeletonName(LinkedSkeleton skeleton) {
        switch (skeleton) {
        case LinkedSkeleton::MsTest: return "MS_TEST";
        case LinkedSkeleton::FrameZ50: return "FRAME_Z50";
        }
        throw invalid_argument("Unknown linked skeleton");
    }

    LinkedNode::LinkedNode(const char* label, int parentIndex, ParticleType3D type,
        ParticleMotion3D motionType) : name(label) {
        parent = parentIndex;
        role = type;
        enabled = parent < 0;
        motion = motionType;
    }

    LinkedParticleAsset::LinkedParticleAsset(LinkedSkeleton skeleton) : skeleton_(skeleton) {
        using Role = ParticleType3D;
        using Motion = ParticleMotion3D;
        if (skeleton == LinkedSkeleton::MsTest) {
            nodes = {
                {"COM/MASTER",-1,Role::Body,Motion::Static}, {"UPPER CHEST",Master},
                {"NECK",Chest}, {"HEAD",Neck}, {"LEFT ARM",Chest}, {"RIGHT ARM",Chest},
                {"LEFT HAND",LeftArm,Role::Hardpoint}, {"RIGHT HAND",RightArm,Role::Hardpoint},
                {"LEFT STOW",Chest,Role::Hardpoint}, {"RIGHT STOW",Chest,Role::Hardpoint},
                {"BASE NODE",Master,Role::GroundContact,Motion::Static}
            };
            return;
        }
        if (skeleton != LinkedSkeleton::FrameZ50) throw invalid_argument("Unknown linked skeleton");

        nodes = {
            {"COM/MASTER",-1,Role::Body,Motion::Static}, {"UPPER CHEST",Z50Master},
            {"NECK",Z50Chest}, {"HEAD",Z50Neck}, {"PELVIS",Z50Master},
            {"LEFT SHOULDER",Z50Chest}, {"LEFT UPPER ARM",Z50LeftShoulder},
            {"LEFT ELBOW SERVO",Z50LeftUpperArm}, {"LEFT FOREARM",Z50LeftElbow},
            {"LEFT HAND",Z50LeftForearm,Role::Hardpoint},
            {"RIGHT SHOULDER",Z50Chest}, {"RIGHT UPPER ARM",Z50RightShoulder},
            {"RIGHT ELBOW SERVO",Z50RightUpperArm}, {"RIGHT FOREARM",Z50RightElbow},
            {"RIGHT HAND",Z50RightForearm,Role::Hardpoint},
            {"LEFT THIGH",Z50Pelvis}, {"LEFT KNEE SERVO",Z50LeftThigh},
            {"LEFT SHIN",Z50LeftKnee}, {"LEFT FOOT",Z50LeftShin,Role::GroundContact},
            {"RIGHT THIGH",Z50Pelvis}, {"RIGHT KNEE SERVO",Z50RightThigh},
            {"RIGHT SHIN",Z50RightKnee}, {"RIGHT FOOT",Z50RightShin,Role::GroundContact}
        };

        // Suggested neutral geometry, editable in the same Joint/Mesh/Configure pages.
        // Y up, Z forward, left arm at -X. Only MASTER is committed initially.
        auto hinge = [&](int id, float3 pivot, float3 child, uint axis, float low, float high) {
            auto& j = nodes[id].offset;
            j.kind = JointKind3D::Revolute;
            j.axis = axis;
            j.joint = pivot;
            j.child = child;
            j.lower = low * vgjoint::rad;
            j.upper = high * vgjoint::rad;
        };
        hinge(Z50Chest, {0,.018f,0}, {0,.022f,0}, 1, -45,45);
        hinge(Z50Neck, {0,.016f,0}, {0,.008f,0}, 0, -25,25);
        hinge(Z50Head, {0,.008f,0}, {0,.013f,0}, 1, -90,90);
        hinge(Z50Pelvis, {0,-.014f,0}, {0,-.016f,0}, 0, -30,30);
        for (int side = 0; side < 2; ++side) {
            const float x = side ? 1.f : -1.f;
            const int arm = side ? Z50RightShoulder : Z50LeftShoulder;
            hinge(arm, {x*.026f,.006f,0}, {x*.017f,0,0}, 2,
                side ? 0.f : -90.f, side ? 90.f : 0.f);
            hinge(arm+1, {0,-.012f,0}, {0,-.018f,0}, 1, -180,180);
            hinge(arm+2, {0,-.018f,0}, {0,-.007f,0}, 0, -90,0);
            hinge(arm+3, {0,-.007f,0}, {0,-.021f,0}, 0, -90,0);
            hinge(arm+4, {0,-.020f,0}, {0,-.010f,0}, 1, -45,45);

            const int leg = side ? Z50RightThigh : Z50LeftThigh;
            hinge(leg, {x*.021f,-.012f,0}, {0,-.025f,0}, 0, -90,60);
            hinge(leg+1, {0,-.025f,0}, {0,-.008f,0}, 0, 0,90);
            hinge(leg+2, {0,-.008f,0}, {0,-.025f,0}, 0, 0,90);
            hinge(leg+3, {0,-.025f,0}, {0,-.008f,.009f}, 0, -45,45);
        }
        // Feet are moving contact-capable links. Their toe meshes can use
        // existing VSPA sub-links without adding any physical nodes.
    }

    RevoluteAxes LinkedNode::revoluteAxes() const {
        if (offset.kind != JointKind3D::Revolute) return {};
        auto result = extraAxes;
        result[offset.axis] = { true, offset.lower, offset.upper, drive.maxSpeed };
        return result;
    }

    bool LinkedNode::setRevoluteAxes(const RevoluteAxes& config) {
        for (uint k = 0; k < config.size(); ++k) {
            if (!config[k].enabled) continue;
            offset.kind = JointKind3D::Revolute;
            offset.axis = k;
            offset.lower = config[k].lower;
            offset.upper = config[k].upper;
            drive.maxSpeed = config[k].maxSpeed;
            extraAxes = config;
            extraAxes[k] = {};
            return true;
        }
        return false;
    }

    ParticlePose3D LinkedNode::revolutePose(const ParticlePose3D& parentPose,
        const LinkedJointState& state, float3* relativeOmega) const {
        // Compose co-located hinges as parent * Rz * Ry * Rx * rest.
        // Each rate contributes about its own transported axis in world space.
        // Preserve the original one-axis path for templates and legacy projects.
        if (!extraAxes[0].enabled && !extraAxes[1].enabled && !extraAxes[2].enabled) {
            if (relativeOmega)
                *relativeOmega = state.velocity * vgrotation::rotate(parentPose.orientation, vgjoint::direction(offset.axis));
            return evaluate(parentPose, state.position);
        }
        const auto config = revoluteAxes();
        auto frame = parentPose;
        KinematicParticle3D hinge;
        hinge.offset.kind = JointKind3D::Revolute;
        hinge.offset.joint = offset.joint;
        float3 omega{};
        for (int k = 2; k >= 0; --k) {
            if (!config[k].enabled) continue;
            const auto& q = state.atAxis(k, offset.axis);
            if (relativeOmega)
                omega += q.velocity * vgrotation::rotate(frame.orientation, vgjoint::direction(k));
            hinge.offset.axis = k;
            hinge.offset.lower = config[k].lower;
            hinge.offset.upper = config[k].upper;
            frame = hinge.evaluate(frame, q.position);
            hinge.offset.joint = {};
        }
        if (relativeOmega) *relativeOmega = omega;
        // Apply the rest orientation and pivot-to-child offset exactly once.
        hinge.offset.kind = JointKind3D::Fixed;
        hinge.offset.restDegrees = offset.restDegrees;
        hinge.offset.child = offset.child;
        return hinge.evaluate(frame, 0.f);
    }

    LinkedParticleAsset::Poses LinkedParticleAsset::evaluate(float3 origin,
        const States& states, int editing, const ParticleJoint3D* draft, JointRates* relativeOmega) const {
        if (relativeOmega) *relativeOmega = {};

        Poses poses{};
        poses[Master].center = poses[Master].pivot = origin;
        for (int i = 1; i < nodeCount(); i++) {
            const auto& node = nodes[i];
            if (i == editing && draft) {
                KinematicParticle3D copy = node;
                copy.offset = *draft;
                poses[i] = copy.evaluate(poses[node.parent], 0.f);
            }
            else if (node.enabled) {
                poses[i] = node.offset.kind == JointKind3D::Revolute
                    ? node.revolutePose(poses[node.parent], states[i], relativeOmega ? &(*relativeOmega)[i] : nullptr)
                    : node.evaluate(poses[node.parent], states[i].position);
            }
        }
        return poses;
    }

    void LinkedParticleAsset::advance(States& states, float dt) const {
        for (int i = 1; i < nodeCount(); i++) {
            const auto& n = nodes[i];
            if (!n.enabled || n.motion != ParticleMotion3D::Kinematic) {
                states[i] = {};
                continue;
            }
            vgactuator::advance(n.offset, n.drive, states[i], dt);
            for (uint k = 0; k < n.extraAxes.size(); ++k) {
                const auto& a = n.extraAxes[k];
                auto& q = states[i].extra[k];
                if (n.offset.kind != JointKind3D::Revolute || !a.enabled || k == n.offset.axis) {
                    q = {};
                    continue;
                }
                auto hinge = n.offset;
                hinge.axis = k;
                hinge.lower = a.lower;
                hinge.upper = a.upper;
                vgactuator::advance(hinge, ParticleActuator3D{ a.maxSpeed }, q, dt);
            }
        }
    }

    LinkedEmitterPose linkedEmitter(const ParticlePose3D& body, float ratio,
        const SubLinkPreviewTransform& link, const SubLinkEmitterDefinition& e) {

        auto as3 = [](Vec3 v) {return make_float3(v.x, v.y, v.z); };
        const auto d = rotateSubLinkVectorXYZ({ 0,0,1 }, { float(e.pitchDeg),float(e.yawDeg),0 });
        const auto local = as3(link.centerOffset) + as3(rotateSubLinkPreviewVector(link, e.offset));

        return { 
            body.center + vgrotation::rotate(body.orientation,ratio * local),
            vgrotation::rotate(body.orientation,as3(rotateSubLinkPreviewVector(link,d))) 
        };
    }

    bool validBehaviorName(const string& name) {
        return !name.empty() && name.size() <= 24 &&
            name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == string::npos;
    }

    BehaviorPose LinkedParticleAsset::resolvedPose(int index) const {
        const auto& state = behaviors.at(index);
        BehaviorPose out;
        if (state.inheritIdle) out = behaviors.front().pose;
        for (auto& item : state.pose) out[item.first] = item.second;
        return out;
    }

    LinkedParticleAsset::States LinkedParticleAsset::jointPose(const BehaviorPose& pose) const {
        States result{};
        for (const auto& item : pose) {
            const auto& key = item.first;
            const int i = key[0], k = key[2];
            if (key[1] != -1 || i == Master || !nodes[i].enabled) continue;
            const auto& joint = nodes[i].offset;
            if (joint.kind == JointKind3D::Revolute && k < 3) {
                const auto axis = nodes[i].revoluteAxes()[k];
                if (!axis.enabled) continue;
                auto& q = result[i].atAxis(k, joint.axis);
                q.position = q.target = std::clamp(item.second, axis.lower, axis.upper);
            }
            if (joint.kind == JointKind3D::Prismatic && k == 3)
                result[i].position = result[i].target = vgjoint::limit(joint, item.second);
        }
        return result;
    }

    double LinkedParticleAsset::compressLegs(States& out, const LegPair& settings,
        int legMask, double requested, double metersPerGridUnit) const {
        const States idle = jointPose(behaviors.front().pose);
        out = idle;
        if (skeletonType() != LinkedSkeleton::FrameZ50 || !(requested > 0) ||
            !(metersPerGridUnit > 0) || !std::isfinite(requested) || !std::isfinite(metersPerGridUnit)) return 0;
        const int hips[] = { Z50LeftThigh, Z50RightThigh };
        int mask = 0;
        double limit = requested;
        for (int side = 0; side < 2; ++side) {
            const auto& cfg = settings[side];
            if (!(legMask & (1 << side)) || cfg.mode == SuspensionMode::Off) continue;
            mask |= 1 << side;
            limit = (std::min)(limit, .01 * cfg.travelCm);
            for (int j = hips[side]; j <= hips[side]+3; ++j)
                if (!nodes[j].enabled || !nodes[j].revoluteAxes()[0].enabled) return 0;
        }
        if (!mask) return 0;

        auto solve = [&](double meters, States& pose) {
            const double rise = meters / metersPerGridUnit;
            return solveLegTargets(pose, idle, settings, mask, { rise,rise }, {}, metersPerGridUnit);
        };
        States trial;
        if (solve(limit, trial)) { out = trial; return limit; }
        // Keep both feet level at the largest common legal stroke.
        double low = 0;
        for (int i = 0; i < 18; ++i) {
            const double mid = .5 * (low + limit);
            if (solve(mid, trial)) { low = mid; out = trial; }
            else limit = mid;
        }
        return low;
    }

    void PelvisTurn::advance(double desired, double minTwist, double maxTwist,
        double servoSpeed, double followSpeed, bool follow, double dt) {
        if (!std::isfinite(desired) || !std::isfinite(dt) || !(dt > 0) ||
            !(servoSpeed > 0) || !(followSpeed > 0) ||
            minTwist > 0 || maxTwist < 0) return;
        if (!follow) following = false;
        constexpr double eps = .001; // degrees
        const double step = servoSpeed * dt;
        const double oldTwist = twist();
        // Lower-body heading is fixed until the torso actually reaches a stop.
        // When latched, realign towards the *current* torso, preserving the
        // sight bearing as far as the available waist stroke allows.
        if (following) {
            const double lowerStep = (std::min)(servoSpeed, followSpeed) * dt;
            lowerBody += std::clamp(torso-lowerBody, -lowerStep, lowerStep);
        }
        // Enforce both joint position and joint speed. A quick input reversal
        // during follow must not accelerate the relative hinge past its rating.
        const double nextMin = (std::max)(minTwist, oldTwist-step);
        const double nextMax = (std::min)(maxTwist, oldTwist+step);
        torso += std::clamp(desired-torso, -step, step);
        torso = std::clamp(torso, lowerBody+nextMin, lowerBody+nextMax);
        const double t = twist();
        if (!following && follow &&
            ((t >= maxTwist-eps && desired-lowerBody >= maxTwist-eps && desired > lowerBody) ||
             (t <= minTwist+eps && desired-lowerBody <= minTwist+eps && desired < lowerBody)))
            following = true;
        if (following && std::abs(desired-torso)<eps && std::abs(t)<eps)
            following = false; // require a new stop before another realignment
    }

    GaitFrame gaitFrame(const GaitSettings& g, double phase) {
        GaitFrame f;
        const double t = std::clamp(phase, 0., 1.) * 2.;
        const int half = t < 1. ? 0 : 1;
        const int lead = g.rightFirst ? 1 : 0, moving = lead ^ half;
        const double length = (g.backward ? -.01 : .01) * g.stepCm;
        const double margin = g.doubleSupport * .005;
        const double u = std::clamp((t - half - margin) / (1.-2.*margin),0.,1.);
        const auto smooth = [](double v) { return v*v*v*(10.+v*(-15.+6.*v)); };
        const double swing = smooth(u);
        if (g.loop) {
            // Constant-speed root, alternating stationary supports. The
            // closing pose matches phase zero translated by two steps.
            f.progress = length*t;
            f.footZ[moving] = length*(half - .5 + 2.*swing);
            f.footZ[1-moving] = length*(half + .5);
        }
        else {
            // Start and finish with feet together. Move the root between
            // the feet as the lead leg steps and the trailing leg closes.
            f.progress = length * smooth(t*.5);
            f.footZ[moving] = length*swing;
            f.footZ[1-moving] = length*half;
        }
        if (u > 0. && u < 1.) {
            f.swing = moving;
            const double arc = 4.*u*(1.-u);
            f.lift[moving] = .01*g.clearanceCm*arc*arc*arc;
        }
        return f;
    }

    bool LinkedParticleAsset::solveGait(States& out, const States& rest, const GaitSettings& g,
        const GaitFrame& frame, double scale) const {
        if (skeletonType()!=LinkedSkeleton::FrameZ50 || !(scale>0) || !std::isfinite(scale)) return false;
        std::array<double,2> rise{}, forward{};
        for (int side=0; side<2; ++side) {
            const int hip = side ? Z50RightThigh : Z50LeftThigh;
            for (int j=hip; j<=hip+3; ++j)
                if (!nodes[j].enabled || !nodes[j].revoluteAxes()[0].enabled) return false;
            rise[side] = (.01*g.crouchCm + frame.lift[side])/scale;
            forward[side] = (frame.footZ[side]-frame.progress)/scale;
        }
        States trial;
        if (!solveLegTargets(trial,rest,suspension,3,rise,forward,scale)) return false;
        out = trial;
        return true;
    }

    bool LinkedParticleAsset::solveLegTargets(States& pose, const States& idle, const LegPair& settings,
        int mask, const std::array<double,2>& rise, const std::array<double,2>& forward,
        double metersPerGridUnit) const {
        const int hips[] = { Z50LeftThigh, Z50RightThigh };
        // Work in the sagittal YZ plane using the actual IDLE pivots. The knee
        // servo has finite length, so treating its two hinges as one loses reach.
        struct YZ {
            double y, z;
            double norm2() const { return y*y + z*z; }
            YZ turn(double a) const {
                return { y*cos(a) - z*sin(a), y*sin(a) + z*cos(a) };
            }
        };
        const auto rest = evaluate(make_float3(0.f), idle);
        pose = idle;
        for (int side = 0; side < 2; ++side) {
            if (!(mask & (1 << side))) continue;
            const int hip = hips[side], foot = hip + 3;
            auto segment = [&](int i) {
                const auto v = rest[i+1].pivot - rest[i].pivot;
                return YZ{v.y, v.z};
            };
            const YZ a = segment(hip), b = segment(hip+1), c = segment(hip+2);
            const auto span = rest[foot].pivot - rest[hip].pivot;
            const YZ goal{span.y + rise[side], span.z + forward[side]};
            if (goal.norm2() > std::pow(std::sqrt(a.norm2()) + std::sqrt(b.norm2()) + std::sqrt(c.norm2()),2) + 1.e-11 ||
                goal.y >= 0 || a.norm2() < 1.e-14 || c.norm2() < 1.e-14) return false;
            const auto& cfg = settings[side];
            const double sign = cfg.reverse ? -1. : 1.;
            const double share = cfg.kneeAPercent * .01;
            auto reach = [&](double bend) {
                const YZ mid = b.turn(bend * share), end = c.turn(bend);
                return YZ{a.y + mid.y + end.y, a.z + mid.z + end.z};
            };
            // First reachable bend on the requested branch, then align the
            // hip with the target and cancel the accumulated pitch at the foot.
            double lo = 0, hi = 0;
            for (int i = 1; i <= 72; ++i) {
                hi = sign * i * 3.141592653589793 / 72;
                if (reach(hi).norm2() <= goal.norm2()) break;
                lo = hi;
            }
            if (lo == hi) return false;
            for (int i = 0; i < 26; ++i) {
                const double mid = .5 * (lo + hi);
                if (reach(mid).norm2() > goal.norm2()) lo = mid;
                else hi = mid;
            }
            const auto r = reach(hi);
            const double pitch = atan2(r.y*goal.z - r.z*goal.y, r.y*goal.y + r.z*goal.z);
            const double delta[] = {pitch, hi * share, hi * (1.-share), -pitch-hi};
            for (int j = hip; j <= foot; ++j) {
                auto& q = pose[j].atAxis(0, nodes[j].offset.axis);
                const auto axis = nodes[j].revoluteAxes()[0];
                const float value = float(q.position + delta[j-hip]);
                if (value < axis.lower || value > axis.upper) return false;
                q.position = q.target = value;
            }
        }
        // Refuse an incompatible (e.g. out-of-plane) rig rather than let
        // joints slide the planted foot. Validate using the renderer's FK.
        const auto checkPose = evaluate(make_float3(0.f), pose);
        for (int side = 0; side < 2; ++side) if (mask & (1 << side)) {
            const int foot = hips[side]+3;
            auto drift = checkPose[foot].center - rest[foot].center;
            drift.y -= float(rise[side]);
            drift.z -= float(forward[side]);
            if (length(drift) * metersPerGridUnit > .0001 ||
                fabs(dot(checkPose[foot].orientation, rest[foot].orientation)) < .999999f) return false;
        }
        return true;
    }

    LinkedProgress linkedProgress(const LinkedParticleAsset& asset) {
        LinkedProgress result;
        result.multibody = !asset.nodes.empty() && std::all_of(asset.nodes.begin(), asset.nodes.end(),
            [](const LinkedNode& node) { return node.enabled && node.mesh(node.defaultCase); });
        // No serialized behavior, equipment or control definitions yet.
        return result;
    }

    namespace {
        using J = JsonValue;
        using Rig = LinkedParticleAsset;

        void check(bool ok, const char* why) {
            if (!ok) throw runtime_error(why);
        }

        void relativeFile(const fs::path& path) {
            check(!path.empty() && !path.has_root_path() && path.generic_string().find(':') == std::string::npos,
                "Invalid dependency path");
            for (auto& c : path) check(c != ".." && c != "." && !c.empty(), "Unsafe relative path");
        }

        vector<char> bytes(const fs::path& path, uintmax_t cap) {
            const auto size = fs::file_size(path);
            check(size <= cap, "File exceeds VLPA limit");
            vector<char> result(static_cast<size_t>(size));
            ifstream input(path, ios::binary);
            check(bool(input) && (!size || bool(input.read(result.data(), size))), "Could not read file");
            return result;
        }

        void snapshotFiles(VspaSnapshot& dest, const fs::path& root, const fs::path& manifest, bool child) {
            relativeFile(manifest);
            check(fs::canonical(root / manifest).lexically_relative(root) == manifest, "Unsafe VSPA path");
            StaticParticleAsset meta;
            VspaLoadReport report;
            check(loadVspaManifest(root / manifest, meta, report), "Invalid particle manifest");
            check(!child || meta.subLinks.empty(), "Nested sub-links");
            check(!meta.source.geometryFile.empty(), "Missing OBJ");
            const auto folder = (root / manifest).parent_path();

            auto include = [&](const fs::path& file) {
                const auto rel = fs::canonical(file).lexically_relative(root);
                relativeFile(rel);
                const auto key = rel.generic_string();
                if (!dest.files.count(key)) dest.files.emplace(key, bytes(root / rel, 1024ull * 1024 * 1024));
            };

            for (const auto& file : report.filesFound) include(file);
            auto required = [&](const string& file) {
                relativeFile(file);
                check(fs::canonical(folder / file).lexically_relative(folder) == fs::path(file),
                    "Missing or external VSPA dependency");
                include(folder / file);
            };

            required(meta.source.geometryFile);
            if (!meta.source.materialFile.empty()) required(meta.source.materialFile);
            for (auto& texture : meta.textures) required(texture.relativePath);
            if (meta.volumetricSource.available) required(meta.volumetricSource.file);
            for (const auto& sub : meta.subLinks)
                if (!sub.attachmentManifest.empty())
                    snapshotFiles(dest, root, manifest.parent_path() / sub.attachmentManifest, true);
        }

        shared_ptr<const VspaSnapshot> snapshot(const fs::path& path) {
            auto copy = make_shared<VspaSnapshot>();
            copy->manifest = path.filename().string();
            snapshotFiles(*copy, fs::canonical(path.parent_path()), path.filename(), false);
            return copy;
        }

        string partPath(int i) { return "particles/" + to_string(i); }
        string caseDir(int i, int k) {
            return k ? "cases/" + to_string(i) + "/" + to_string(k) : partPath(i);
        }
        J num(double n) { return J(n); }
        J xyz(float3 v) {
            auto a = J::array();
            for (auto n : { v.x,v.y,v.z }) a.push(num(n));
            return a;
        }
        J encodeTracking(const IdleSettings& cfg) {
            J out = J::object();
            out["width"] = num(cfg.width);
            out["height"] = num(cfg.height);
            out["edge"] = num(cfg.edge);
            out["delayMs"] = num(cfg.delayMs);
            out["turnRate"] = num(cfg.turnRate);
            out["sway"] = num(cfg.sway);
            out["period"] = num(cfg.period);
            out["arm"] = num(cfg.arm);
            out["follow"] = J(cfg.follow);
            if (cfg.pelvisYaw) out["pelvisYaw"] = J(true);
            return out;
        }
        J encode(const Rig& a) {
            J root = J::object(), list = J::array();
            root["schema"] = J("anaheim.vitrugen.linked-particle");
            root["version"] = num(1);
            root["skeleton"] = J(a.name());
            const auto state = linkedProgress(a);
            J progress = J::object();
            progress["multibody"] = J(state.multibody);
            progress["behavior"] = J(state.behavior);
            progress["equipment"] = J(state.equipment);
            progress["controls"] = J(state.controls);
            progress["finished"] = J(state.finished());
            root["progress"] = move(progress);
            root["slice"] = num(a.slice);
            root["height"] = num(a.height);
            for (int i = 0; i < a.nodeCount(); ++i) {
                const auto& n = a.nodes[i];
                if (!n.enabled) continue;
                J v = J::object(), j = J::object();
                v["id"] = num(i);
                v["name"] = J(n.name);
                v["parent"] = num(n.parent);
                v["role"] = num(uint(n.role));
                v["motion"] = num(uint(n.motion));
                v["massKg"] = num(n.mass);
                if (!a.isPlatform(i)) v["passiveKJ"] = num(n.passiveKJ);
                v["radius"] = num(n.radius);
                v["radiusConfigured"] = J(n.radiusConfigured);
                v["shape"] = num(uint(n.kind));
                v["scale"] = xyz(n.scale);
                v["display"] = num(int(n.displayMode));
                v["cage"] = J(n.renderCage);
                v["vspa"] = J(n.bundle ? partPath(i) + "/" + n.bundle->manifest : "");
                const auto& o = n.offset;
                j["kind"] = num(uint(o.kind));
                j["axis"] = num(o.axis);
                j["parentToPivot"] = xyz(o.joint);
                j["pivotToChild"] = xyz(o.child);
                j["restXYZDegrees"] = xyz(o.restDegrees);
                j["lower"] = num(o.lower);
                j["upper"] = num(o.upper);
                j["maxSpeed"] = num(n.drive.maxSpeed);
                if (o.kind == JointKind3D::Revolute) {
                    auto extra = J::array();
                    for (uint k = 0; k < n.extraAxes.size(); ++k) {
                        const auto& axis = n.extraAxes[k];
                        if (!axis.enabled || k == o.axis) continue;
                        auto item = J::object();
                        item["axis"] = num(k);
                        item["lower"] = num(axis.lower);
                        item["upper"] = num(axis.upper);
                        item["maxSpeed"] = num(axis.maxSpeed);
                        extra.push(move(item));
                    }
                    if (!extra.arrayItems().empty()) {
                        if (root.find("version")->number() < 2) root["version"] = num(2);
                        j["extraAxes"] = move(extra);
                    }
                }
                v["joint"] = move(j);
                if (n.hardpoint()) {
                    J cases = J::array();
                    bool used = false;
                    for (int k = 0; k < handCases; ++k) {
                        const auto& c = n.alignment[k];
                        const auto& b = n.mesh(k);
                        if (!b) continue;
                        used = used || k || c.position.x || c.position.y || c.position.z ||
                            c.degrees.x || c.degrees.y || c.degrees.z;
                        J item = J::object();
                        item["slot"] = num(k);
                        item["offset"] = xyz(c.position);
                        item["rotation"] = xyz(c.degrees);
                        if (k) item["vspa"] = J(caseDir(i,k) + "/" + b->manifest);
                        cases.push(move(item));
                    }
                    if (used) {
                        root["version"] = num(3);
                        v["defaultCase"] = num(n.defaultCase);
                        v["cases"] = move(cases);
                    }
                }
                list.push(move(v));
            }
            if (a.suspensionAuthored || a.nextBehaviorId > 1 || !a.behaviors.front().pose.empty()) {
                root["version"] = num(4);
                root["nextBehaviorId"] = num(a.nextBehaviorId);
                J table = J::array();
                for (const auto& state : a.behaviors) {
                    J entry = J::object(), values = J::array();
                    entry["id"] = num(state.id);
                    entry["name"] = J(state.name);
                    entry["inheritIdle"] = J(state.inheritIdle);
                    entry["tracking"] = encodeTracking(state.tracking);
                    if (state.gait.authored) {
                        check(state.id != 0 && a.skeletonType()==LinkedSkeleton::FrameZ50, "Invalid gait state");
                        const auto& g = state.gait;
                        J walk = J::object();
                        walk["loop"] = J(g.loop);
                        walk["backward"] = J(g.backward);
                        walk["rightFirst"] = J(g.rightFirst);
                        walk["stepCm"] = num(g.stepCm);
                        walk["clearanceCm"] = num(g.clearanceCm);
                        walk["crouchCm"] = num(g.crouchCm);
                        walk["stepsPerMinute"] = num(g.stepsPerMinute);
                        walk["doubleSupport"] = num(g.doubleSupport);
                        entry["gait"] = move(walk);
                    }
                    for (const auto& item : state.pose) {
                        J channel = J::array();
                        for (int k : item.first) channel.push(num(k));
                        channel.push(num(item.second));
                        values.push(move(channel));
                    }
                    entry["pose"] = move(values);
                    table.push(move(entry));
                }
                root["behaviors"] = move(table);
            }
            else if (a.behaviors.front().tracking.authored) {
                root["idle"] = encodeTracking(a.behaviors.front().tracking);
                root["version"] = num(3);
            }
            if (a.suspensionAuthored) {
                check(a.skeletonType() == LinkedSkeleton::FrameZ50, "Suspension requires FRAME_Z50");
                root["version"] = num(5);
                J legs = J::array();
                for (const auto& l : a.suspension) {
                    J v = J::object();
                    v["mode"] = num(int(l.mode));
                    v["stiffnessKNm"] = num(l.stiffnessKNm);
                    v["dampingPercent"] = num(l.dampingPercent);
                    v["travelCm"] = num(l.travelCm);
                    v["kneeAPercent"] = num(l.kneeAPercent);
                    v["reverse"] = J(l.reverse);
                    v["plant"] = J(l.plant);
                    v["level"] = J(l.level);
                    v["ankle"] = J(l.ankle);
                    legs.push(move(v));
                }
                root["legSuspension"] = move(legs);
            }
            for (const auto& state : a.behaviors)
                if (state.gait.authored) root["version"] = num(6);
            root["nodes"] = std::move(list);
            return root;
        }
        const J& get(const J& v, const char* key) {
            const auto* field = v.find(key);
            check(field != nullptr, "Missing VLPA property");
            return *field;
        }
        string str(const J& v, const char* key) {
            const J& s = get(v, key);
            check(s.isString() && s.string().find('\0') == string::npos, "Invalid text");
            return s.string();
        }
        bool flag(const J& v, const char* key) {
            const J& s = get(v, key);
            check(s.isBoolean(), "Invalid toggle");
            return s.boolean();
        }
        double number(const J& s, double lo, double hi) {
            check(s.isNumber() && s.number() >= lo && s.number() <= hi, "Invalid number or limit");
            return s.number();
        }
        int integer(const J& v, const char* key, int lo, int hi) {
            const auto x = number(get(v, key), lo, hi);
            check(std::floor(x) == x, "Expected integer");
            return int(x);
        }
        float3 triple(const J& v, const char* key, float lo, float hi) {
            const auto& s = get(v, key);
            check(s.isArray() && s.arrayItems().size() == 3, "Expected XYZ");
            const auto& a = s.arrayItems();
            return make_float3(float(number(a[0], lo, hi)), float(number(a[1], lo, hi)), float(number(a[2], lo, hi)));
        }
        void checkPath(const fs::path& path) {
#ifdef _WIN32
            const auto attr = GetFileAttributesW(path.c_str());
            check(attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_REPARSE_POINT),
                "Missing or redirected project path");
#else
            check(fs::exists(path) && !fs::is_symlink(path), "Missing or redirected project path");
#endif
        }

        J header(const fs::path& dir) {
            checkPath(dir);
            checkPath(dir / "manifest.json");
            auto data = bytes(dir / "manifest.json", 8 * 1024 * 1024);
            const auto parsed = parseJson(std::string(data.begin(), data.end()));
            const auto& root = parsed.value;
            check(parsed.success && str(root, "schema") == "anaheim.vitrugen.linked-particle" &&
                integer(root, "version", 1, 6) >= 1, "Unsupported VLPA");
            const auto kind = str(root, "skeleton");
            check(kind == "MS_TEST" || kind == "FRAME_Z50", "Unsupported skeleton");
            return root;
        }
        Rig decode(const fs::path& dir) {
            const auto root = header(dir);
            const auto kind = str(root, "skeleton");
            Rig a(kind == "FRAME_Z50" ? LinkedSkeleton::FrameZ50 : LinkedSkeleton::MsTest);
            const int version = integer(root, "version", 1, 6);
            auto readTracking = [](const J* idle, IdleSettings& cfg) {
                cfg.width = integer(*idle, "width", 5, 60);
                cfg.height = integer(*idle, "height", 5, 45);
                cfg.edge = integer(*idle, "edge", 50, 100);
                cfg.delayMs = integer(*idle, "delayMs", 0, 2000);
                cfg.turnRate = integer(*idle, "turnRate", 5, 180);
                cfg.sway = integer(*idle, "sway", 0, 5);
                cfg.period = integer(*idle, "period", 2, 12);
                cfg.arm = integer(*idle, "arm", 0, 3);
                cfg.follow = flag(*idle, "follow");
                if (idle->find("pelvisYaw")) cfg.pelvisYaw = flag(*idle,"pelvisYaw");
                cfg.authored = true;
            };
            if (version == 6) check(kind == "FRAME_Z50", "Invalid locomotion template");
            if (version == 5 || (version == 6 && root.find("legSuspension"))) {
                const auto& legs = get(root, "legSuspension");
                check(kind == "FRAME_Z50" && legs.isArray() && legs.arrayItems().size() == 2,
                    "Invalid FRAME_Z50 suspension");
                for (int i = 0; i < 2; ++i) {
                    auto& l = a.suspension[i];
                    const auto& v = legs.arrayItems()[i];
                    l.mode = SuspensionMode(integer(v, "mode", 0, 3));
                    l.stiffnessKNm = integer(v, "stiffnessKNm", 500, 5000);
                    l.dampingPercent = integer(v, "dampingPercent", 10, 150);
                    l.travelCm = integer(v, "travelCm", 10, 150);
                    l.kneeAPercent = integer(v, "kneeAPercent", 0, 100);
                    l.reverse = flag(v, "reverse");
                    l.plant = flag(v, "plant");
                    l.level = flag(v, "level");
                    l.ankle = flag(v, "ankle");
                }
                a.suspensionAuthored = true;
            }
            if (version >= 4) {
                const auto& states = get(root, "behaviors");
                check(states.isArray() && !states.arrayItems().empty() &&
                    states.arrayItems().size() <= maxBehaviors && !root.find("idle"), "Invalid behavior table");
                a.nextBehaviorId = integer(root, "nextBehaviorId", 1, 1000000000);
                a.behaviors.clear();
                set<int> ids;
                set<string> names;
                for (const auto& entry : states.arrayItems()) {
                    BehaviorState state;
                    state.id = integer(entry, "id", 0, a.nextBehaviorId - 1);
                    state.name = str(entry, "name");
                    state.inheritIdle = flag(entry, "inheritIdle");
                    check(validBehaviorName(state.name) && ids.insert(state.id).second &&
                        names.insert(state.name).second, "Invalid or duplicate state");
                    check(!a.behaviors.empty() || (state.id == 0 && state.name == "IDLE" &&
                        !state.inheritIdle), "Missing IDLE root");
                    readTracking(&get(entry, "tracking"), state.tracking);
                    if (const auto* walk = entry.find("gait")) {
                        check(version==6 && state.id!=0, "Invalid locomotion state");
                        auto& g = state.gait;
                        g.authored = true;
                        g.loop = flag(*walk,"loop");
                        g.backward = flag(*walk,"backward");
                        g.rightFirst = flag(*walk,"rightFirst");
                        g.stepCm = integer(*walk,"stepCm",10,400);
                        g.clearanceCm = integer(*walk,"clearanceCm",5,120);
                        g.crouchCm = integer(*walk,"crouchCm",5,80);
                        g.stepsPerMinute = integer(*walk,"stepsPerMinute",10,120);
                        g.doubleSupport = integer(*walk,"doubleSupport",0,50);
                    }
                    const auto& pose = get(entry, "pose");
                    check(pose.isArray(), "Invalid pose");
                    for (const auto& item : pose.arrayItems()) {
                        check(item.isArray() && item.arrayItems().size() == 4, "Invalid pose channel");
                        const auto& fields = item.arrayItems();
                        PoseChannel key{};
                        for (int k = 0; k < 3; ++k) {
                            const auto v = number(fields[k], k == 1 ? -1 : 0,
                                k == 0 ? a.nodeCount()-1 : k == 1 ? int(kSubLinkSlotCount)-1 : 3);
                            check(std::floor(v) == v, "Invalid pose index");
                            key[k] = int(v);
                        }
                        check(state.pose.emplace(key, float(number(fields[3], -1.e5, 1.e5))).second,
                            "Duplicate pose channel");
                    }
                    a.behaviors.push_back(move(state));
                }
            }
            else if (const auto* idle = root.find("idle")) {
                check(version == 3, "Invalid IDLE version");
                readTracking(idle, a.behaviors.front().tracking);
            }
            a.slice = integer(root, "slice", -63, 63);
            a.height = integer(root, "height", -63, 63);
            const auto& list = get(root, "nodes");
            check(list.isArray() && list.arrayItems().size() <= a.nodes.size(), "Invalid node table");
            bool seen[Rig::MaxNodes]{};
            for (const auto& v : list.arrayItems()) {
                const int i = integer(v, "id", 0, a.nodeCount() - 1);
                auto& n = a.nodes[i];
                check(!seen[i] && str(v, "name") == n.name && integer(v, "parent", -1, a.nodeCount() - 1) == n.parent
                    && integer(v, "motion", 0, 2) == int(n.motion) && integer(v, "role", 0, 4) == int(n.role),
                    "Duplicate or invalid template node");
                n.enabled = seen[i] = true;
                n.mass = float(number(get(v, "massKg"), .001, 1.e8));
                if (v.find("passiveKJ")) n.passiveKJ = integer(v, "passiveKJ", 0, 400);
                n.radius = float(number(get(v, "radius"), .00390625, .015625));
                n.radiusConfigured = flag(v, "radiusConfigured");
                n.kind = CollisionKind3D(integer(v, "shape", 0, 2));
                n.scale = triple(v, "scale", .25f, 1.f);
                n.displayMode = LinkedDisplay(integer(v, "display", 0, 2));
                n.renderCage = flag(v, "cage");
                const auto& j = get(v, "joint");
                auto& o = n.offset;
                o.kind = JointKind3D(integer(j, "kind", 0, 2));
                o.axis = uint(integer(j, "axis", 0, 2));
                o.joint = triple(j, "parentToPivot", -1, 1);
                o.child = triple(j, "pivotToChild", -1, 1);
                o.restDegrees = triple(j, "restXYZDegrees", -180, 180);
                const double extent = o.kind == JointKind3D::Fixed ? 0 : o.kind == JointKind3D::Revolute ? 3.141593 : 1;
                o.lower = float(number(get(j, "lower"), -extent, 0));
                o.upper = float(number(get(j, "upper"), 0, extent));
                n.drive.maxSpeed = float(number(get(j, "maxSpeed"), .000001, 1000));
                if (const auto* extra = j.find("extraAxes")) {
                    check(version >= 2 && o.kind == JointKind3D::Revolute &&
                        extra->isArray() && !extra->arrayItems().empty() && extra->arrayItems().size() <= 2,
                        "Invalid additional revolute axes");
                    for (const auto& item : extra->arrayItems()) {
                        const uint k = uint(integer(item, "axis", 0, 2));
                        auto& axis = n.extraAxes[k];
                        check(k != o.axis && !axis.enabled, "Duplicate revolute axis");
                        axis.enabled = true;
                        axis.lower = float(number(get(item, "lower"), -extent, 0));
                        axis.upper = float(number(get(item, "upper"), 0, extent));
                        axis.maxSpeed = float(number(get(item, "maxSpeed"), .000001, 1000));
                    }
                }
                check(n.motion != ParticleMotion3D::Static || o.kind == JointKind3D::Fixed, "Platform must be fixed");
                const fs::path path = str(v, "vspa");
                if (!path.empty()) {
                    relativeFile(path);
                    check(path.parent_path() == fs::path(partPath(i)) &&
                        fs::canonical(dir / path).lexically_relative(fs::canonical(dir)) == path,
                        "Invalid embedded particle location");
                    n.bundle = snapshot(dir / path);
                }
                if (const auto* cases = v.find("cases")) {
                    check(version >= 3 && n.hardpoint() && cases->isArray() &&
                        cases->arrayItems().size() <= handCases, "Invalid hardpoint cases");
                    bool found[handCases]{};
                    for (const auto& item : cases->arrayItems()) {
                        int k = integer(item, "slot", 0, handCases - 1);
                        check(!found[k], "Duplicate hand case");
                        found[k] = true;
                        if (k) {
                            const fs::path file = str(item, "vspa");
                            relativeFile(file);
                            check(file.parent_path() == fs::path(caseDir(i,k)) &&
                                fs::canonical(dir / file).lexically_relative(fs::canonical(dir)) == file,
                                "Invalid embedded case path");
                            n.mesh(k) = snapshot(dir / file);
                        }
                        n.alignment[k].position = triple(item, "offset", -1, 1);
                        n.alignment[k].degrees = triple(item, "rotation", -180, 180);
                    }
                    n.defaultCase = integer(v, "defaultCase", 0, handCases - 1);
                    check(found[0] == bool(n.bundle) && found[n.defaultCase], "Missing hand case");
                }
                else check(!v.find("defaultCase"), "Missing cases");
            }
            check(seen[Rig::Master], "Missing MASTER");
            for (int i = 1; i < a.nodeCount(); i++)
                check(!seen[i] || seen[a.nodes[i].parent], "Missing parent node");
            return a;
        }
    } // namespace

    shared_ptr<const VspaSnapshot> captureVspa(const StaticParticleAsset& a) {
        try {
            relativeFile(a.source.manifestFile);
            return snapshot(fs::path(a.source.assetRoot) / a.source.manifestFile);
        }
        catch (const exception& e) {
            fprintf(stderr, "VSPA snapshot failed: %s\n", e.what());
            return {};
        }
    }

    fs::path vlpaFolder(const fs::path& project, int slot, LinkedSkeleton skeleton) {
        check(!project.empty() && slot >= 1 && slot <= 99, "Invalid VLPA slot");
        return project / "OUTPUT" / "LINKED_PARTICLES" /
            ((string(skeletonName(skeleton)) + "_") + (slot < 10 ? "0" : "") + to_string(slot) + ".vlpa");
    }
    bool loadVlpa(const fs::path& project, int slot, Rig& output, string& error, LinkedSkeleton skeleton) {
        error.clear();
        try {
            auto candidate = decode(vlpaFolder(project, slot, skeleton));
            check(candidate.skeletonType() == skeleton, "VLPA template does not match slot");
            output = move(candidate);
            return true;
        }
        catch (const exception& e) { error = e.what(); return false; }
    }
    bool validLinkedName(const string& name) {
        if (name.empty() || name.size() > kLinkedNameLimit ||
            name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") != string::npos)
            return false;
        auto upper = name;
        for (auto& c : upper) if (c >= 'a' && c <= 'z') c -= 'a' - 'A';
        return upper != "CON" && upper != "PRN" && upper != "AUX" && upper != "NUL" &&
            !(upper.size() == 4 && (upper.compare(0, 3, "COM") == 0 || upper.compare(0, 3, "LPT") == 0) &&
                upper[3] >= '0' && upper[3] <= '9');
    }

    vector<LinkedProjectEntry> linkedProjects(const fs::path& project, string& error) {
        vector<LinkedProjectEntry> entries;
        error.clear();
        try {
            check(!project.empty(), "Missing project root");
            const auto root = project / "OUTPUT" / "LINKED_PARTICLES";
            if (!fs::exists(root)) return entries;
            checkPath(root);
            for (const auto& item : fs::directory_iterator(root)) {
                try {
                    const auto& dir = item.path();
                    const auto id = dir.filename().string();
                    const bool legacy = dir.extension() == ".vlpa";
                    if (!legacy && !validLinkedName(id)) continue;
                    const auto kind = str(header(dir), "skeleton");
                    const auto type = kind == "FRAME_Z50" ? LinkedSkeleton::FrameZ50 : LinkedSkeleton::MsTest;
                    if (legacy) {
                        const auto prefix = kind + "_";
                        if (id.size() != prefix.size() + 7 || id.compare(0, prefix.size(), prefix) != 0) continue;
                        const auto digits = id.substr(prefix.size(), 2);
                        if (digits == "00" || digits.find_first_not_of("0123456789") != string::npos) continue;
                    }
                    entries.push_back({id, type, legacy});
                }
                catch (const exception&) { continue; } // One bad manifest must not hide other projects.
            }
            sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
                return a.legacy != b.legacy ? !a.legacy : a.folder < b.folder;
            });
        }
        catch (const exception& e) { error = e.what(); }
        return entries;
    }

    bool readLinkedFolder(const fs::path& folder, Rig& output, string& error) {
        error.clear();
        try { output = decode(folder); return true; }
        catch (const exception& e) { error = e.what(); return false; }
    }

    static bool writeFolder(const Rig& a, const fs::path& dest, bool overwrite, string& error) {
        fs::path stage;
        bool created = false;
        error.clear();

        try {
            fs::create_directories(dest.parent_path());
            checkPath(dest.parent_path());
            if (overwrite) {
                check(str(header(dest), "skeleton") == a.name(), "Different skeleton - use Save As");
            }
            else check(!fs::exists(dest), "Name already exists - choose another");
            stage = dest;
            stage += ".saving";
            created = fs::create_directory(stage);
            check(created, "Staging folder exists - use another name");
            auto write = [&](const fs::path& rel, const char* p, size_t size) {
                relativeFile(rel);
                fs::create_directories((stage / rel).parent_path());
                ofstream f(stage / rel, ios::binary);
                if (size) f.write(p, size);
                f.close();
                check(bool(f), "VLPA write failed");
            };
            for (int i = 0; i < a.nodeCount(); i++) {
                const auto& n = a.nodes[i];
                if (!n.enabled) continue;
                for (int k = 0; k < handCases; ++k)
                    if (const auto& b = n.mesh(k))
                        for (const auto& file : b->files)
                            write(fs::path(caseDir(i,k)) / file.first, file.second.data(), file.second.size());
            }
            const auto doc = writeJson(encode(a), 2);
            write("manifest.json", doc.data(), doc.size());
            const auto verified = decode(stage);
            check(writeJson(encode(verified), 2) == doc, "VLPA round-trip mismatch");
            for (int i = 0; i < a.nodeCount(); ++i) {
                const auto& node = a.nodes[i];
                if (!node.enabled) continue;
                for (int k = 0; k < handCases; ++k)
                    if (const auto& b = node.mesh(k))
                        check(verified.nodes[i].mesh(k) && verified.nodes[i].mesh(k)->files == b->files,
                            "Embedded VSPA verification failed");
            }
            if (overwrite) {
                // Preserve the previous tree (including any user-added files) outside the catalog.
                const auto history = dest.parent_path() / ".history";
                fs::create_directories(history);
                checkPath(history);
                const auto backup = history / (dest.filename().string() + "-" +
                    to_string(chrono::system_clock::now().time_since_epoch().count()));
                check(!fs::exists(backup), "Backup name already in use");
                fs::rename(dest, backup);
                try { fs::rename(stage, dest); }
                catch (...) {
                    error_code ec;
                    fs::rename(backup, dest, ec);
                    check(!ec, "Restore previous project from .history");
                    throw;
                }
            }
            else fs::rename(stage, dest);
            return true;
        }
        catch (const exception& e) {
            error = e.what();
            if (created) { std::error_code ec; fs::remove_all(stage, ec); }
            return false;
        }
    }
    bool saveLinkedProject(const Rig& a, const fs::path& project, const string& name, bool replace, string& error) {
        if (project.empty() || !validLinkedName(name)) { error = "Invalid or reserved project name"; return false; }
        return writeFolder(a, project / "OUTPUT" / "LINKED_PARTICLES" / name, replace, error);
    }
    bool saveVlpa(const Rig& a, const fs::path& project, int slot, string& error) {
        try { return writeFolder(a, vlpaFolder(project, slot, a.skeletonType()), false, error); }
        catch (const exception& e) { error = e.what(); return false; }
    }
} // namespace vitru