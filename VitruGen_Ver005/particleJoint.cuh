#ifndef _PARTICLE_JOINT_CUH_
#define _PARTICLE_JOINT_CUH_

#include "params_kernel.cuh"

// Physical role (body, contact, hardpoint) is independent of motion.
// The MS_TEST root and platform are anchored. Other links use prescribed motion.
enum class ParticleMotion3D : uint {Dynamic, Kinematic, Static};
enum class JointKind3D : uint { Fixed, Revolute, Prismatic };

struct ParticleJoint3D {
	JointKind3D kind = JointKind3D::Fixed;
	uint axis = 0;					// X, Y, Z in the parent frame
	float3 joint{};					// parent center -> zero pivot, parent local
	float3 child{};					// moving pivot -> child center, child local
	float3 restDegrees{};			// XYZ applied in that order
	float lower = 0, upper = 0;		// radians or simulation length
};

struct ParticlePose3D {
	float3 center{};
	float4 orientation{ 0, 0, 0, 1 }; // local -> world, XYZW
	float3 pivot{};
};

namespace vgjoint {
	constexpr float rad = 0.01745329251994329577f;

	__host__ __device__ inline float limit(const ParticleJoint3D& j, float q) {
		return j.kind == JointKind3D::Fixed ? 0.f : fminf(j.upper, fmaxf(j.lower, q));
	}

	__host__ __device__ inline float3 direction(uint axis) {
		return make_float3(axis == 0 ? 1.f : 0.f, axis == 1 ? 1.f : 0.f, axis == 2 ? 1.f : 0.f);
	}
}

#endif