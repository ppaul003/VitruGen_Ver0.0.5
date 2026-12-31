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
    struct LinkedNode : KinematicParticle3D {
        LinkedNode(const char* label, int parentIndex, ParticleType3D type = ParticleType3D::Body,
            ParticleMotion3D motion = ParticleMotion3D::Kinematic);
        const char* name;
        bool radiusConfigured = false;
        int passiveKJ = 50; // passive protection threshold per particle
        LinkedDisplay displayMode = LinkedDisplay::Render;
        bool renderCage = true;
        std::shared_ptr<const VspaSnapshot> bundle;
    };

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
        using Poses = std::array<ParticlePose3D, MaxNodes>;
        using States = std::array<ParticleJointState3D, MaxNodes>;

        explicit LinkedParticleAsset(LinkedSkeleton skeleton = LinkedSkeleton::MsTest);
        LinkedSkeleton skeletonType() const { return skeleton_; }
        const char* name() const { return skeletonName(skeleton_); }
        int nodeCount() const { return static_cast<int>(nodes.size()); }
        bool isPlatform(int id) const { return skeleton_ == LinkedSkeleton::MsTest && id == Base; }

        int slice = 0, height = 0;
        std::vector<LinkedNode> nodes;

        Poses evaluate(float3 origin, const States& states, int editing = -1,
            const ParticleJoint3D* draft = nullptr) const;
        void advance(States& states, float dt) const;
    private:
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
