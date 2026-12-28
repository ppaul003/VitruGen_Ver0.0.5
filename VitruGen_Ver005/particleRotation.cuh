#ifndef _PARTICLE_ROTATION_CUH_
#define _PARTICLE_ROTATION_CUH_

#include "params_kernel.cuh"
#include <helper_math.h>
#include <cfloat>

// Phase 5. Rigid bodies with centered, uniform density collision proxies.
// Principal axes are local. Orientation maps local to world in XYZW order
namespace vgrotation {
	__host__ __device__ inline float3 axes(const ParticleShape3D& s, float r) {
		return fmaxf(r * s.scale, make_float3(fminf(r, .0039f)));
	}

	__host__ __device__ inline float3 inertia(const ParticleShape3D& s, float r, float mass) {
		if (s.kind == CollisionKind3D::Sphere)
			return make_float3(.4f * mass * r * r);

		const float3 a = axes(s, r);
		const float3 sq = a * a;
		if (s.kind == CollisionKind3D::Ellipsoid)
			return (.2f * mass) * make_float3(sq.y + sq.z, sq.x + sq.z, sq.x + sq.y);

		// Local Y capsule, split mass by volume etween a cylinder of length
		// 2h and two solid hemisphere, each cap COM is 3a/8 past its base
		const float h = r - a.x;
		const float cylinder = mass * (3.f * h / (3.f * h + 2.f * a.x));
		const float caps = mass - cylinder;
		const float axial = (.5f * cylinder + .4f * caps) * sq.x;
		const float side = cylinder * (.25f * sq.x + h * h / 3.f) +
			caps * (.4f * sq.x + h * h + .75f * h * a.x);
		return make_float3(side, axial, side);
	}

	__host__ __device__ inline float3 rotate(float4 q, float3 v) {
		const float3 u = make_float3(q);
		const float3 t = 2.f * cross(u, v);
		return v + q.w * t + cross(u, t);
	}

	__host__ __device__ inline float4 conjugate(float4 q) {
		return make_float4(-q.x, -q.y, -q.z, q.w);
	}

	// Apply R diag (D) R^T. D can hold moments or reciprocal moments
	__host__ __device__ inline float3 apply(float4 q, float3 D, float3 v) {
		if (D.x == D.y && D.x == D.z) return D.x * v;
		return rotate(q, D * rotate(conjugate(q), v));
	}
	
	__host__ __device__ inline bool valid(float3 moments) {
		// These comparisions also rejects NaNs and avoid subnormal divisors
		const float floorValue = FLT_MIN;
		const float ceiling = FLT_MAX;
		return 
			moments.x >= floorValue && 
			moments.y >= floorValue && 
			moments.z >= floorValue && 
			moments.x <= ceiling && 
			moments.y <= ceiling && 
			moments.z <= ceiling;
	}

#ifdef __CUDACC__
	__device__ inline float4 product(float4 a, float4 b) {
		const float3 x = make_float3(a);
		const float3 y = make_float3(b);
		return make_float4(a.w * y + b.w * x + cross(x, y), a.w * b.w - dot(x, y));
	}

	__device__ inline float4 turn(float3 unitAxis, float angle) {
		float s, c;
		sincosf(.5f * angle, &s, &c);
		return make_float4(s * unitAxis, c);
	}

	// Free spin keeps world L fixed, split rotational energy into the
	// isotropic X term plus two local corrections for Y and Z, symmetric
	// half/full/half steps are second order for a triaxial ellipsoid
	__device__ inline float4 drift(float4 q, float3 L, float3 invI, float dt) {
		const float magnitude = length(L);
		if (!(magnitude > 0.f)) return q;
		const float3 Y = make_float3(0.f, 1.f, 0.f);
		const float3 Z = make_float3(0.f, 0.f, 1.f);
		const float dy = dt * (invI.y - invI.x);
		const float dz = dt * (invI.z - invI.x);
		if (dy != 0.f) {
			const float ly = dot(rotate(q, Y), L);
			q = product(q, turn(Y, (dz == 0.f ? dy : .5f * dy) * ly));
		}
		if (dz != 0.f) {
			q = product(q, turn(Z, dz * dot(rotate(q, Z), L)));
			if (dy != 0.f) q = product(q, turn(Y, .5f * dy * dot(rotate(q, Y), L)));
		}
		const float4 next = product(turn(L / magnitude, dt * (magnitude * invI.x)), q);
		const float norm2 = dot(next, next);
		return norm2 > 0.f && isfinite(norm2) 
			? next * rsqrtf(norm2) 
			: q;
	}
#endif
} // namespace vgrotation

#endif