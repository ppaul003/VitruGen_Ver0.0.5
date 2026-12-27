#ifndef _PARTICLE_CONTACT_CUH_
#define _PARTICLE_CONTACT_CUH_

#include "params_kernel.cuh"
#include <helper_math.h>

// Vitrugen 0.0.5, Phase 4. Geometry only. Contact response stays in kernel_impl
namespace vgcontact {

	using Kind = CollisionKind3D;

	__device__ inline int2 range(float reach, float width, uint count) {
		const int last = int(count) - 1;
		const int cells = int(fminf(float(last), ceilf(fmaxf(0.f, reach) / width)));
		return make_int2(-cells, min(cells, last - cells));
	}

	__device__ inline float3 rotate(float4 q, float3 v) {
		const float3 u = make_float3(q);
		const float3 t = 2.f * cross(u, v);
		return v + q.w * t + cross(u, t);
	}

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
		const float floorRadius = fminf(r, .0039f);
		const float3 axes = fmaxf(r * s.scale, make_float3(floorRadius)) / unit;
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
	__device__ inline float3 segmentGap(float3 d, float3 a, float3 b) {
		const float aa = dot(a, a), bb = dot(b, b), ab = dot(a, b);
		const float ad = dot(a, d), bd = dot(b, d);
		if (aa <= 1.e-14f) return bb <= 1.e-14f ? d : d - clip(bd / bb) * b;
		if (bb <= 1.e-14f) return d - clip(ad / aa) * a;
		const float3 axis = cross(a, b);
		const float denom = dot(axis, axis);
		float s = denom > 1.e-12f * aa * bb ? clip(dot(cross(d, b), axis) / denom) : 0.f;
		const float t = clip((s * ab - bd) / bb);
		s = clip((ad + t * ab) / aa);
		return d + t * b - s * a;
	}

	// Ellipsoid overlap via the Perram-Wertheim contact function
	__device__ inline bool curved(
		const Matrix& A, 
		const Matrix& B,
		float3 h, 
		float3 d, 
		float3& n, 
		float& depth) {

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
			const float3 v = hh > 0.f ? d - clip(dot(d, ih) / hh) * h : d;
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
			float3 d, float3& n, float& depth) {

		const float unit = fmaxf(ra, rb);
		const Geometry A = geometry(a, ra, unit);
		const Geometry B = geometry(b, rb, unit);
		d = d / unit;
		if (a.kind == Kind::Ellipsoid || b.kind == Kind::Ellipsoid) {
			if (!curved(A.Q, B.Q, A.halfAxis + B.halfAxis, d, n, depth))
				return false;
		}
		else {
			const float3 gap = segmentGap(d, A.halfAxis, B.halfAxis);
			const float len = length(gap);
			depth = A.radius + B.radius - len;
			n = len > 1.e-6f ? gap / len : fallback(A.halfAxis, B.halfAxis);
		}
		// Suppress single-precision noize at tangency, relative to the envelop
		if (!(depth > 1.e-6f)) return false;
		depth *= unit;
		return true;
	}
}
#endif

