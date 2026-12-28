#ifndef _PARTICLE_ACTUATOR_CUH_
#define _PARTICLE_ACTUATOR_CUH_

#include "particleJoint.cuh"

// Prescribed position drive. No torque, electrical power or dynamic reactions yet.
struct ParticleActuator3D {
	float maxSpeed = 90.f * vgjoint::rad; // rad/s or simulation length/s
};

struct ParticleJointState3D {
	float position = 0;
	float velocity = 0;
	float target = 0;
};

namespace vgactuator {
	__host__ __device__ inline void advance(
		const ParticleJoint3D& j,
		const ParticleActuator3D& drive,
		ParticleJointState3D& s, float dt) {
		
		s.velocity = 0.f;
		if (!(dt > 0.f) || !(dt <= 3.4028234e38f)) return;
		s.target = vgjoint::limit(j, s.target);

		const float reach = drive.maxSpeed * dt;
		const float error = s.target - s.position;
		const float next = fabsf(error) <= reach
			? s.target
			: vgjoint::limit(j, s.position + copysignf(reach, error));

		s.velocity = (next - s.position) / dt;
		s.position = next;
	}
}
#endif