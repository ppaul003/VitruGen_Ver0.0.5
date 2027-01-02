#ifndef LINKED_PARTICLE_ASSET_H_
#define LINKED_PARTICLE_ASSET_H_

#include "particleSystem.h"
#include "StaticParticleAsset.h"
#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vitru {
    // An immutable snapshot of just the VSPA dependencies, including nested OBJ/MTL.
    // A later save never depends on the original project path remaining available.
    struct VspaSnapshot {
        std::string manifest;
        std::map<std::string, std::vector<char>> files;
    };
    std::shared_ptr<const VspaSnapshot> captureVspa(const StaticParticleAsset& asset);

    enum class LinkedSkeleton { MsTest, FrameZ50 };
    const char* skeletonName(LinkedSkeleton skeleton);
    enum class LinkedDisplay { Render, RenderAndCollision, Wireframe, Count };
    struct RevoluteAxis {
        bool enabled = false;
        float lower = -90.f * vgjoint::rad, upper = 90.f * vgjoint::rad;
        float maxSpeed = 90.f * vgjoint::rad;
    };
    using RevoluteAxes = std::array<RevoluteAxis, 3>;

    // The original scalar state drives the primary hinge or slider.
    struct LinkedJointState : ParticleJointState3D {
        std::array<ParticleJointState3D, 3> extra{};
        ParticleJointState3D& atAxis(uint k, uint primary) {
            return k == primary ? static_cast<ParticleJointState3D&>(*this) : extra[k];
        }
        const ParticleJointState3D& atAxis(uint k, uint primary) const {
            return k == primary ? static_cast<const ParticleJointState3D&>(*this) : extra[k];
        }
    };

    // CASE_0 uses the original VSPA location. All four share one physical node.
    constexpr int handCases = 4;
    struct CaseAlignment { float3 position{}, degrees{}; };
    struct IdleSettings {
        bool authored = false;
        int width = 25, height = 18, edge = 95, delayMs = 250;
        int turnRate = 35, sway = 1, period = 4;
        bool follow = true;
        int arm = 0; // off, right, left, both
        bool pelvisYaw = false; // optional, legacy projects keep chest tracking
    };
    // Unwrapped yaw in degrees, relative to the selected state's starting pose.
    struct PelvisTurn {
        double torso = 0, lowerBody = 0;
        bool following = false;
        double twist() const { return torso - lowerBody; }
        // Twist limits are derived from counter-rotation of the actual pelvis
        // joint. Following latches only on reaching either mechanical stop.
        void advance(double desired, double minTwist, double maxTwist,
            double servoSpeed, double followSpeed, bool follow, double dt);
    };

    // Node, sub-link slot (-1 for the body joint), axis (XYZ or slide).
    // Body angles use radians, sub-link angles degrees, slides use grid units.
    using PoseChannel = std::array<int, 3>;
    using BehaviorPose = std::map<PoseChannel, float>;
    // Kinematic preview settings. Distances are physical, independent of grid scale.
    struct GaitSettings {
        bool authored = false, loop = false, backward = false, rightFirst = false;
        int stepCm = 150, clearanceCm = 35, crouchCm = 20, stepsPerMinute = 60, doubleSupport = 20;
    };
    struct GaitFrame {
        double progress = 0; // signed root translation, meters
        std::array<double,2> footZ{}, lift{}; // world travel relative to the initial stance
        int swing = -1;
    };
    GaitFrame gaitFrame(const GaitSettings& gait, double phase);

    struct BehaviorState {
        int id = 0;
        std::string name = "IDLE";
        bool inheritIdle = false;
        IdleSettings tracking;
        BehaviorPose pose;
        GaitSettings gait;
    };
    constexpr int maxBehaviors = 128;
    bool validBehaviorName(const std::string& name);

    struct LinkedNode : KinematicParticle3D {
        LinkedNode(const char* label, int parentIndex, ParticleType3D type = ParticleType3D::Body,
            ParticleMotion3D motion = ParticleMotion3D::Kinematic);
        const char* name;
        bool radiusConfigured = false;
        int passiveKJ = 50; // passive protection threshold per particle
        LinkedDisplay displayMode = LinkedDisplay::Render;
        bool renderCage = true;
        std::shared_ptr<const VspaSnapshot> bundle;
        std::array<std::shared_ptr<const VspaSnapshot>, handCases - 1> alternatives{};
        std::array<CaseAlignment, handCases> alignment{};
        int defaultCase = 0;
        bool hardpoint() const { return role == ParticleType3D::Hardpoint; }
        auto& mesh(int slot) { return slot ? alternatives.at(slot - 1) : bundle; }
        const auto& mesh(int slot) const { return slot ? alternatives.at(slot - 1) : bundle; }
        void chooseFallback() {
            if (mesh(defaultCase)) return;
            defaultCase = 0;
            for (int k = 0; k < handCases; ++k)
                if (mesh(k)) { defaultCase = k; break; }
        }
        // offset and drive own the primary axis, including all version-1 data.
        RevoluteAxes extraAxes{};
        RevoluteAxes revoluteAxes() const;
        bool setRevoluteAxes(const RevoluteAxes& config);
        ParticlePose3D revolutePose(const ParticlePose3D& parentPose,
            const LinkedJointState& state, float3* relativeOmega = nullptr) const;
    };

    // Per-leg authored values. Length is physical travel, independent of the shell scale.
    enum class SuspensionMode { Off, Passive, Active, Hybrid };
    struct LegSuspension {
        SuspensionMode mode = SuspensionMode::Off;
        int stiffnessKNm = 1500, dampingPercent = 85, travelCm = 50, kneeAPercent = 50;
        bool plant = true, level = true, ankle = true, reverse = false;
    };
    using LegPair = std::array<LegSuspension, 2>;

    struct LinkedParticleAsset {
        enum Id {
            Master, Chest, Neck, Head, LeftArm, RightArm, LeftHand, RightHand,
            LeftStow, RightStow, Base, NodeCount
        };

        // Preserve the original MS_TEST IDs for version-1 VLPA files.
        // FRAME_Z50 has its own parent-first IDs, with the same master at zero.
        enum Z50Id {
            Z50Master, Z50Chest, Z50Neck, Z50Head, Z50Pelvis,
            Z50LeftShoulder, Z50LeftUpperArm, Z50LeftElbow, Z50LeftForearm, Z50LeftHand,
            Z50RightShoulder, Z50RightUpperArm, Z50RightElbow, Z50RightForearm, Z50RightHand,
            Z50LeftThigh, Z50LeftKnee, Z50LeftShin, Z50LeftFoot,
            Z50RightThigh, Z50RightKnee, Z50RightShin, Z50RightFoot, FrameZ50NodeCount
        };
        static constexpr int MaxNodes = FrameZ50NodeCount;
        using JointRates = std::array<float3, MaxNodes>;
        using Poses = std::array<ParticlePose3D, MaxNodes>;
        using States = std::array<LinkedJointState, MaxNodes>;

        explicit LinkedParticleAsset(LinkedSkeleton skeleton = LinkedSkeleton::MsTest);
        LinkedSkeleton skeletonType() const { return skeleton_; }
        const char* name() const { return skeletonName(skeleton_); }
        int nodeCount() const { return static_cast<int>(nodes.size()); }
        bool isPlatform(int id) const { return skeleton_ == LinkedSkeleton::MsTest && id == Base; }

        std::vector<BehaviorState> behaviors{BehaviorState{}};
        int nextBehaviorId = 1;
        LegPair suspension{};
        bool suspensionAuthored = false;
        bool suspensionEnabled() const {
            return skeletonType() == LinkedSkeleton::FrameZ50 &&
                (suspension[0].mode != SuspensionMode::Off || suspension[1].mode != SuspensionMode::Off);
        }
        // Starts at IDLE. Returns achieved vertical stroke in meters, limiting both sides together.
        double compressLegs(States& out, const LegPair& settings, int legMask,
            double requested, double metersPerGridUnit) const;
        // Gait IK uses the selected behavior pose, independent of suspension mode.
        bool solveGait(States& out, const States& rest, const GaitSettings& gait,
            const GaitFrame& frame, double metersPerGridUnit) const;
        BehaviorPose resolvedPose(int index) const;
        States jointPose(const BehaviorPose& pose) const;
        int slice = 0, height = 0;
        std::vector<LinkedNode> nodes;

        Poses evaluate(float3 origin, const States& states, int editing = -1,
            const ParticleJoint3D* draft = nullptr, JointRates* relativeOmega = nullptr) const;
        void advance(States& states, float dt) const;
    private:
        bool solveLegTargets(States& out, const States& rest, const LegPair& config, int mask,
            const std::array<double,2>& rise, const std::array<double,2>& forward,
            double metersPerGridUnit) const;
        LinkedSkeleton skeleton_;
    };

    struct LinkedEmitterPose {
        float3 position, direction;
    };

    LinkedEmitterPose linkedEmitter(const ParticlePose3D& body, float radiusRatio,
        const SubLinkPreviewTransform& link, const SubLinkEmitterDefinition& emitter);

    // Completion is derived from authored data. Never trust flags from an imported folder.
    struct LinkedProgress {
        bool multibody = false, behavior = false, equipment = false, controls = false;
        bool finished() const { return multibody && behavior && equipment && controls; }
    };
    LinkedProgress linkedProgress(const LinkedParticleAsset&);
    struct LinkedProjectEntry {
        std::string folder;
        LinkedSkeleton skeleton;
        bool legacy;
    };
    constexpr size_t kLinkedNameLimit = 28;
    bool validLinkedName(const std::string&);
    std::vector<LinkedProjectEntry> linkedProjects(const std::filesystem::path& project, std::string& error);
    // Independent of the editor project root, for portable bundles and future game import.
    bool readLinkedFolder(const std::filesystem::path& folder, LinkedParticleAsset& output, std::string& error);
    bool saveLinkedProject(const LinkedParticleAsset&, const std::filesystem::path& project,
        const std::string& name, bool replace, std::string& error);

    // Each save creates a fresh slot. Load stages the entire assembly before publishing.
    std::filesystem::path vlpaFolder(const std::filesystem::path& project, int slot,
        LinkedSkeleton skeleton = LinkedSkeleton::MsTest);
    bool saveVlpa(const LinkedParticleAsset& asset, const std::filesystem::path& project,
        int slot, std::string& error);

    bool loadVlpa(const std::filesystem::path& project, int slot, LinkedParticleAsset& output,
        std::string& error, LinkedSkeleton skeleton = LinkedSkeleton::MsTest);
}
#endif
