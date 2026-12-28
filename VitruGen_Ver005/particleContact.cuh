#ifndef _PARTICLE_CONTACT_CUH_
#define _PARTICLE_CONTACT_CUH_

#include "particleRotation.cuh"
#include <helper_math.h>

// Vitrugen 0.0.5, Phase 4. Geometry only. Contact response stays in kernel_impl
namespace vgcontact {

	using Kind = CollisionKind3D;

	__device__ inline int2 range(float reach, float width, uint count) {
		const int last = int(count) - 1;
		const int cells = int(fminf(float(last), ceilf(fmaxf(0.f, reach) / width)));
		return make_int2(-cells, min(cells, last - cells));
	}

	using vgrotation::rotate;

	// A capsule is a ball swept over [-half, +half]. For ellipsoids the
	// columns store Q = R diag(a^2, b^2, c^2) R^T. Support radius sqrt(n^T Q n)
	struct Matrix {
		float3 x, y, z;
		__device__ float3 mul(float3 v) const { return v.x * x + v.y * y + v.z * z; }
	};

	struct Geometry {
		Matrix Q;
		float3 halfAxis;
		float radius;
	};

	__device__ inline Geometry geometry(const ParticleShape3D& s, float r, float unit) {
		const float3 X = make_float3(1.f, 0.f, 0.f);
		const float3 Y = make_float3(0.f, 1.f, 0.f);
		const float3 Z = make_float3(0.f, 0.f, 1.f);
		const float3 axes = vgrotation::axes(s, r) / unit;
		Geometry g;
		g.halfAxis = make_float3(0.f);
		g.radius = axes.x;
		if (s.kind == Kind::Ellipsoid) {
			const float3 u = rotate(s.orientation, X);
			const float3 v = rotate(s.orientation, Y);
			const float3 w = rotate(s.orientation, Z);
			const float3 sq = axes * axes;
			g.Q.x = (sq.x * u.x) * u + (sq.y * v.x) * v + (sq.z * w.x) * w;
			g.Q.y = (sq.x * u.y) * u + (sq.y * v.y) * v + (sq.z * w.y) * w;
			g.Q.z = (sq.x * u.z) * u + (sq.y * v.z) * v + (sq.z * w.z) * w;
		}
		else {
			const float rr = g.radius * g.radius;
			g.Q = Matrix{ rr * X, rr * Y, rr * Z };
			if (s.kind == Kind::Capsule)
				g.halfAxis = (r / unit - g.radius) * rotate(s.orientation, Y);
		}
		return g;
	}

	__device__ inline float3 wallExtent(const ParticleShape3D& s, float r) {
		if (s.kind == Kind::Sphere) return make_float3(r);
		const Geometry g = geometry(s, r, 1.f);
		return make_float3(
			sqrtf(g.Q.x.x) + fabsf(g.halfAxis.x),
			sqrtf(g.Q.y.y) + fabsf(g.halfAxis.y),
			sqrtf(g.Q.z.z) + fabsf(g.halfAxis.z)
		);
	}
	
	// Point on the surface facing the axis-aligned wall.
	// Use the center of a capsule's straight side when its whole side touches the wall.
	__device__ inline float3 wallArm(const ParticleShape3D& s, float r, float3 n) {
		if (s.kind == Kind::Sphere) return r * n;
		const Geometry g = geometry(s, r, 1.f);
		if (s.kind == Kind::Capsule) {
			const float projection = dot(g.halfAxis, n);
			const float side = fabsf(projection) <= 1.e-6f * r ? 0.f : copysignf(1.f, projection);
			return g.radius * n + side * g.halfAxis;
		}
		const float3 qn = g.Q.mul(n);
		return qn / sqrtf(dot(n, qn));
	}

	// Use a common perpendicular at crossings. Parallel or coincident axes
	// have a continuum of normals, resolved consistently in original slot order.
	__device__ inline float3 fallback(float3 a, float3 b) {
		float3 n = cross(a, b);
		if (dot(n, n) > 1.e-14f) return normalize(n);
		const float3 u = dot(a, a) > dot(b, b) ? a : b;
		if (dot(u, u) < 1.e-14f) return make_float3(1.f, 0.f, 0.f);

		n = cross(u, fabsf(u.x) < fabsf(u.y) 
			? make_float3(1.f, 0.f, 0.f) 
			: make_float3(0.f, 1.f, 0.f));

		return normalize(n);
	}

	__device__ inline float clip(float x) { return fmaxf(-1.f, fminf(1.f, x)); }

	// Minimize |d + t*b - s*a|^2 over both segment parameters in [-1,1].
	// With a zero half-axis this also handles a sphere or a collapsed capsule.
	__device__ inline float3 segmentGap(float3 d, float3 a, float3 b, float3& spineSum) {
		const float aa = dot(a, a), bb = dot(b, b), ab = dot(a, b);
		const float ad = dot(a, d), bd = dot(b, d);
		float s = 0.f, t = 0.f;
		if (aa <= 1.e-14f) {
			if (bb > 1.e-14f) t = clip(-bd / bb);
		}
		else if (bb <= 1.e-14) {
			s = clip(ad / aa);
		}
		else {
			const float3 axis = cross(a, b);
			const float denom = dot(axis, axis);
			if (denom > 1.e-12f * aa * bb) {
				s = clip(dot(cross(d, b), axis) / denom);
			}
			else {
				// Parallel spines have a whole contact interval. Its midpoint
				// avoids choosing either end as an artificial lever arm.
				const float lo = fmaxf(-1.f, (ad - fabsf(ab)) / aa);
				const float hi = fminf(1.0f, (ad + fabsf(ab)) / aa);
				s = clip(.5f * (lo + hi));
			}
			t = clip((s * ab - bd) / bb);
			s = clip((ad + t * ab) / aa);
		}
		spineSum = s * a + t * b;
		return d + t * b - s * a;
	}

	// Ellipsoid overlap via the Perram-Wertheim contact function
	__device__ inline bool curved(
		const Matrix& A, 
		const Matrix& B,
		float3 h, 
		float3 d, 
		float3& n, 
		float& depth,
		float3& sweep) {

		float lo = 0.f;
		float hi = 1.f;
		float3 w = make_float3(0.f);

#pragma unroll 1
		for (int i = 0; i < 18; i++) {

			const float t = .5f * (lo + hi);
			const float u = 1.f - t;

			const Matrix C{ 
				u * A.x + t * B.x, 
				u * A.y + t * B.y, 
				u * A.z + t * B.z
			};

			const float3 x = cross(C.y, C.z);
			const float det = dot(C.x, x);
			if (!(det > 0.f)) return false;

			const Matrix inv{
				x / det,
				cross(C.z, C.x) / det,
				cross(C.x, C.y) / det
			};

			const float3 ih = inv.mul(h);
			const float hh = dot(h, ih);
			sweep = hh > 0.f ? clip(dot(d, ih) / hh) * h : make_float3(0.f);
			const float3 v = d - sweep;
			w = inv.mul(v);
			const float q = dot(v, w);
			if (t * u * q >= 1.f) return false; // a separating witness
			const float deriv = (u - t) * q - t * u * dot(w, B.mul(w) - A.mul(w));
			if (deriv > 0.f) lo = t;
			else hi = t;
		}

		n = dot(w, w) > 1.e-12f
			? normalize(w)
			: fallback(h, make_float3(0.f));

		depth = sqrtf(dot(n, A.mul(n))) + 
			sqrtf(dot(n, B.mul(n))) +
			fabsf(dot(n, h)) - dot(n, d);

		return depth > 0.f;
	}

	__device__ __noinline__ bool solve(
		const ParticleShape3D& a, float ra,
		const ParticleShape3D& b, float rb,
		float3 d, float3& n, float& depth, float3& bias) {

		const float unit = fmaxf(ra, rb);
		const Geometry A = geometry(a, ra, unit);
		const Geometry B = geometry(b, rb, unit);
		d = d / unit;
		if (a.kind == Kind::Ellipsoid || b.kind == Kind::Ellipsoid) {
			float3 sweep;
			if (!curved(A.Q, B.Q, A.halfAxis + B.halfAxis, d, n, depth, sweep))
				return false;
			// At most one capsule. Its selected spine offset is +sweep on A
			// or -sweep on B, including contact with the flat side.
			const float3 qa = A.Q.mul(n);
			const float3 qb = B.Q.mul(n);
			const float3 sum = qa / sqrtf(dot(n, qa)) - qb / sqrtf(dot(n, qb));
			bias = (.5f * unit) * (sum + (a.kind == Kind::Capsule ? sweep : (-1.f) * sweep));
		}
		else {
			float3 spineSum;
			const float3 gap = segmentGap(d, A.halfAxis, B.halfAxis, spineSum);
			const float len = length(gap);
			depth = A.radius + B.radius - len;
			n = len > 1.e-6f ? gap / len : fallback(A.halfAxis, B.halfAxis);
			bias = (0.5f * unit) * (spineSum + (A.radius - B.radius) * n);
		}
		if (!(depth > 1.e-6f)) return false;
		depth *= unit;
		return true;
	}
} // namespace vgcontact
#endif