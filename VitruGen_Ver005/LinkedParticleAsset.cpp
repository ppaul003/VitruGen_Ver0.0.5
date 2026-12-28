#include "LinkedParticleAsset.h"
#include "StaticParticleAssetIO.h"
#include "JsonValue.h"
#include "particleRotation.cuh"
#include <cmath>
#include <fstream>
#include <stdexcept>

using namespace std;

namespace vitru {
    namespace fs = std::filesystem;
    LinkedNode::LinkedNode(const char* label, int parentIndex, ParticleType3D type) : name(label) {
        parent = parentIndex;
        role = type;
        enabled = parent < 0;
        if (enabled || type == ParticleType3D::GroundContact) motion = ParticleMotion3D::Static;
    }

    LinkedParticleAsset::Poses LinkedParticleAsset::evaluate(float3 origin,
        const States& states, int editing, const ParticleJoint3D* draft) const {

        Poses poses{};
        poses[Master].center = poses[Master].pivot = origin;
        for (int i = 1; i < NodeCount; i++) {
            const auto& node = nodes[i];
            if (i == editing && draft) {
                KinematicParticle3D copy = node;
                copy.offset = *draft;
                poses[i] = copy.evaluate(poses[node.parent], 0.f);
            }
            else if (node.enabled) {
                poses[i] = node.evaluate(poses[node.parent], states[i].position);
            }
        }
        return poses;
    }

    void LinkedParticleAsset::advance(States& states, float dt) const {
        for (int i = 1; i < NodeCount; i++) {
            const auto& n = nodes[i];
            if (n.enabled && n.motion == ParticleMotion3D::Kinematic)
                vgactuator::advance(n.offset, n.drive, states[i], dt);
            else states[i] = {};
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
        J num(double n) { return J(n); }
        J xyz(float3 v) {
            auto a = J::array();
            for (auto n : { v.x,v.y,v.z }) a.push(num(n));
            return a;
        }
        J encode(const Rig& a) {
            J root = J::object(), list = J::array();
            root["schema"] = J("anaheim.vitrugen.linked-particle");
            root["version"] = num(1);
            root["skeleton"] = J("MS_TEST");
            root["slice"] = num(a.slice);
            root["height"] = num(a.height);
            for (int i = 0; i < Rig::NodeCount; ++i) {
                const auto& n = a.nodes[i];
                if (!n.enabled) continue;
                J v = J::object(), j = J::object();
                v["id"] = num(i);
                v["name"] = J(n.name);
                v["parent"] = num(n.parent);
                v["role"] = num(uint(n.role));
                v["motion"] = num(uint(n.motion));
                v["massKg"] = num(n.mass);
                if (i != Rig::Base) v["passiveKJ"] = num(n.passiveKJ);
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
                v["joint"] = move(j);
                list.push(move(v));
            }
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
        Rig decode(const fs::path& dir) {
            auto data = bytes(dir / "manifest.json", 1024 * 1024);
            const auto parsed = parseJson(std::string(data.begin(), data.end()));
            const auto& root = parsed.value;
            check(parsed.success && str(root, "schema") == "anaheim.vitrugen.linked-particle" &&
                str(root, "skeleton") == "MS_TEST" && integer(root, "version", 1, 1) == 1, "Unsupported VLPA");
            Rig a;
            a.slice = integer(root, "slice", -63, 63);
            a.height = integer(root, "height", -63, 63);
            const auto& list = get(root, "nodes");
            check(list.isArray() && list.arrayItems().size() <= Rig::NodeCount, "Invalid node table");
            bool seen[Rig::NodeCount]{};
            for (const auto& v : list.arrayItems()) {
                const int i = integer(v, "id", 0, Rig::NodeCount - 1);
                auto& n = a.nodes[i];
                check(!seen[i] && str(v, "name") == n.name && integer(v, "parent", -1, Rig::NodeCount - 1) == n.parent
                    && integer(v, "motion", 0, 2) == int(n.motion) && integer(v, "role", 0, 4) == int(n.role),
                    "Duplicate or invalid MS_TEST node");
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
                check(n.motion != ParticleMotion3D::Static || o.kind == JointKind3D::Fixed, "Platform must be fixed");
                const fs::path path = str(v, "vspa");
                if (!path.empty()) {
                    relativeFile(path);
                    check(path.parent_path() == fs::path(partPath(i)) &&
                        fs::canonical(dir / path).lexically_relative(fs::canonical(dir)) == path,
                        "Invalid embedded particle location");
                    n.bundle = snapshot(dir / path);
                }
            }
            check(seen[Rig::Master], "Missing MASTER");
            for (int i = 1; i < Rig::NodeCount; i++)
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

    fs::path vlpaFolder(const fs::path& project, int slot) {
        check(!project.empty() && slot >= 1 && slot <= 99, "Invalid VLPA slot");
        return project / "OUTPUT" / "LINKED_PARTICLES" /
            (string("MS_TEST_") + (slot < 10 ? "0" : "") + to_string(slot) + ".vlpa");
    }
    bool loadVlpa(const fs::path& project, int slot, Rig& output, string& error) {
        error.clear();
        try {
            auto candidate = decode(vlpaFolder(project, slot));
            output = move(candidate);
            return true;
        }
        catch (const exception& e) { error = e.what(); return false; }
    }
    bool saveVlpa(const Rig& a, const fs::path& project, int slot, string& error) {
        fs::path stage;
        bool created = false;
        error.clear();

        try {
            const auto dest = vlpaFolder(project, slot);
            check(!fs::exists(dest), "Occupied slot - choose an empty slot");
            fs::create_directories(dest.parent_path());
            stage = dest;
            stage += ".saving";
            created = fs::create_directory(stage);
            check(created, "Staging folder exists - choose another slot");
            auto write = [&](const fs::path& rel, const char* p, size_t size) {
                relativeFile(rel);
                fs::create_directories((stage / rel).parent_path());
                ofstream f(stage / rel, ios::binary);
                if (size) f.write(p, size);
                f.close();
                check(bool(f), "VLPA write failed");
            };
            for (int i = 0; i < Rig::NodeCount; i++) {
                const auto& n = a.nodes[i];
                if (n.enabled && n.bundle)
                    for (const auto& file : n.bundle->files)
                        write(fs::path(partPath(i)) / file.first, file.second.data(), file.second.size());
            }
            const auto doc = writeJson(encode(a), 2);
            write("manifest.json", doc.data(), doc.size());
            const auto verified = decode(stage);
            check(writeJson(encode(verified), 2) == doc, "VLPA round-trip mismatch");
            fs::rename(stage, dest);
            return true;
        }
        catch (const exception& e) {
            error = e.what();
            if (created) { std::error_code ec; fs::remove_all(stage, ec); }
            return false;
        }
    }
} // namespace vitru