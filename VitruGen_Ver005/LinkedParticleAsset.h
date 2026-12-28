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

    enum class LinkedDisplay { Render, RenderAndCollision, Wireframe, Count };
    struct LinkedNode : KinematicParticle3D {
        LinkedNode(const char* label, int parentIndex, ParticleType3D type = ParticleType3D::Body);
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

        using Poses = std::array<ParticlePose3D, NodeCount>;
        using States = std::array<ParticleJointState3D, NodeCount>;
        int slice = 0, height = 0;

        std::array<LinkedNode, NodeCount> nodes{ {
            {"COM/MASTER",-1}, {"UPPER CHEST",Master}, {"NECK",Chest}, {"HEAD",Neck},
            {"LEFT ARM",Chest}, {"RIGHT ARM",Chest},
            {"LEFT HAND",LeftArm,ParticleType3D::Hardpoint},
            {"RIGHT HAND",RightArm,ParticleType3D::Hardpoint},
            {"LEFT STOW",Chest,ParticleType3D::Hardpoint},
            {"RIGHT STOW",Chest,ParticleType3D::Hardpoint},
            {"BASE NODE",Master,ParticleType3D::GroundContact}
        } };

        Poses evaluate(float3 origin, const States& states, int editing = -1,
            const ParticleJoint3D* draft = nullptr) const;
        void advance(States& states, float dt) const;
    };

    struct LinkedEmitterPose {
        float3 position, direction;
    };

    LinkedEmitterPose linkedEmitter(const ParticlePose3D& body, float radiusRatio,
        const SubLinkPreviewTransform& link, const SubLinkEmitterDefinition& emitter);

    // Each save creates a fresh slot. Load stages the entire assembly before publishing.
    std::filesystem::path vlpaFolder(const std::filesystem::path& project, int slot);
    bool saveVlpa(const LinkedParticleAsset& asset, const std::filesystem::path& project,
        int slot, std::string& error);

    bool loadVlpa(const std::filesystem::path& project, int slot, LinkedParticleAsset& output,
        std::string& error);
}
#endif
