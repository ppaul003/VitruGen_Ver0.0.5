#ifndef RENDERER_UTILS_H
#define RENDERER_UTILS_H

#define STRINGIFY(A) #A

// -----------------------------------------------------------------------------
// PARTICLE SPHERE SHADERS
// -----------------------------------------------------------------------------
// Header-only version.
//
// IMPORTANT:
// These are marked static so this header can be included by more than one
// translation unit without causing duplicate-symbol linker errors.
// -----------------------------------------------------------------------------

static const char* vertexShader = STRINGIFY(
	attribute float radius;
	uniform float pointScale;
	uniform float densityScale;
	uniform float densityOffset;
	uniform vec3 uLightDir;
	varying vec3 vLightEye;

	void main() {
		vec3 posEye = vec3(gl_ModelViewMatrix * vec4(gl_Vertex.xyz, 1.0));
		float dist = length(posEye);
		gl_PointSize = radius * (pointScale / dist);
		vLightEye = normalize(gl_NormalMatrix * uLightDir);

		gl_TexCoord[0] = gl_MultiTexCoord0;
		gl_Position = gl_ModelViewProjectionMatrix * vec4(gl_Vertex.xyz, 1.0);

		gl_FrontColor = gl_Color;
	}
);

static const char* spherePixelShader = STRINGIFY(
	varying vec3 vLightEye;
	void main() {
		vec3 lightDir = normalize(vLightEye);

		vec3 N;
		N.xy = gl_TexCoord[0].xy * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
		float mag = dot(N.xy, N.xy);

		if (mag > 1.0) discard;
		N.z = sqrt(1.0 - mag);

		float diffuse = max(0.0, dot(lightDir, N));

		float lighting = 0.18 + 0.82 * diffuse;
		gl_FragColor = vec4(gl_Color.rgb * lighting, gl_Color.a);
	}
);

// -----------------------------------------------------------------------------
// LIGHT / EMISSIVE PARTICLE SHADERS
// -----------------------------------------------------------------------------

static const char* lightVertShader = STRINGIFY(
	attribute float radius;
	uniform float pointScale;

	void main() {
		vec3 posEye = vec3(gl_ModelViewMatrix * vec4(gl_Vertex.xyz, 1.0));
		float dist = length(posEye);

		gl_PointSize = radius * (pointScale / dist);

		gl_TexCoord[0] = gl_MultiTexCoord0;
		gl_Position = gl_ModelViewProjectionMatrix * vec4(gl_Vertex.xyz, 1.0);

		gl_FrontColor = gl_Color;
	}
);

static const char* lightFragShader = STRINGIFY(
	void main() {
		vec2 uv = gl_TexCoord[0].xy * 2.0 - 1.0;
		float r2 = dot(uv, uv);

		if (r2 > 1.0)
			discard;

		float core = sqrt(1.0 - r2);

		float glow = 1.0 - r2;
		glow = glow * glow;

		float intensity = core + glow * 1.5;

		vec4 color = gl_Color;

		vec3 emissive = color.rgb * intensity;
		float alpha = color.a * clamp(glow + core * 0.5, 0.0, 1.0);

		gl_FragColor = vec4(emissive, alpha);
	}
);
// -----------------------------------------------------------------------------
// PARTICLE MESH / OBJ SHADERS
// -----------------------------------------------------------------------------
// Directional Lambert shading for triangle meshes.
//
// Attribute layout intended for the later mesh-VBO checkpoint:
//
//     location 0 -> position
//     location 1 -> normal
//     queried      -> texcoord
//
// Both shaders receive a direction toward the light in workspace XYZ.
// Current previews use view rotations, translations and a uniform fit scale.
// Transform both vectors to eye space so orbiting does not move the source.
// -----------------------------------------------------------------------------

static const char* modelVertexShader = STRINGIFY(
	attribute vec3 position;
	attribute vec3 normal;
	attribute vec2 texcoord;
	uniform vec3 uLightDir;

	varying vec3 vNormalEye;
	varying vec3 vLightEye;
	varying vec3 vPositionEye;
	varying vec2 vTexcoord;

	void main() {
		vNormalEye = normalize(gl_NormalMatrix * normal);
		vLightEye = normalize(gl_NormalMatrix * uLightDir);
		vPositionEye = vec3(gl_ModelViewMatrix * vec4(position, 1.0));
		vTexcoord = texcoord;

		gl_Position = gl_ModelViewProjectionMatrix *
			vec4(position, 1.0);
	}
);

// Legacy inward-wound meshes are visible from the back. Orient their
// back-facing normals toward the viewer without changing imported mesh data.
// Keep the sign of N dot L so a light behind a surface still leaves it dim.
static const char* modelFragmentShader = STRINGIFY(
	varying vec3 vNormalEye;
	varying vec3 vLightEye;
	varying vec3 vPositionEye;
	varying vec2 vTexcoord;
	
	uniform vec4 uColor;
	uniform float uAmbient;
	uniform sampler2D uBaseColorTexture;
	uniform int uUseBaseColorTexture;
	uniform int uAlphaMask;
	uniform float uAlphaCutoff;
	uniform sampler2D uEmissiveTexture;
	uniform int uUseEmissiveTexture;
	uniform vec3 uEmissiveFactor;
	uniform float uEmissiveIntensity;
	uniform vec2 uEmissiveTexel;

	vec3 emissionAt(vec2 uv) {
		vec4 c = texture2D(uEmissiveTexture, uv);
		return c.rgb * c.a;
	}

	vec3 visorGlow(vec2 uv) {
		// A small surface halo. Keep the samples inside the current box-atlas face.
		vec2 tile = vec2(3.0, 2.0);
		vec2 lo = floor(uv * tile) / tile;
		vec2 hi = lo + 1.0 / tile - 0.5 * uEmissiveTexel;
		lo += 0.5 * uEmissiveTexel;
		vec2 stepUV = max(uEmissiveTexel, vec2(0.002, 0.003));
		vec3 spill = vec3(0.0);
		for (int i = 0; i < 8; ++i) {
			float angle = float(i) * 0.78539816;
			vec2 d = vec2(cos(angle), sin(angle)) * stepUV;
			spill += 0.045 * emissionAt(clamp(uv + d, lo, hi));
			spill += 0.022 * emissionAt(clamp(uv + 2.5 * d, lo, hi));
		}
		return spill;
	}

	void main() {
		vec3 N = normalize(vNormalEye);
		vec3 L = normalize(vLightEye);
		if (!gl_FrontFacing && dot(N, vPositionEye) > 0.0) N = -N;

		float diffuse = max(dot(N, L), 0.0);
		float lighting = clamp(uAmbient + (1.0 - uAmbient) * diffuse, 0.0, 1.0);
		vec4 sampledBaseColor = uUseBaseColorTexture != 0
			? texture2D(uBaseColorTexture, vTexcoord)
			: vec4(1.0);
		vec4 surfaceColor = sampledBaseColor * uColor;
		if (uAlphaMask != 0 && surfaceColor.a < uAlphaCutoff) discard;

		vec3 emissive = vec3(0.0);
		if (uEmissiveIntensity > 0.0) {
			vec3 source = vec3(1.0);
			if (uUseEmissiveTexture != 0) {
				source = emissionAt(vTexcoord);
				if (uEmissiveIntensity > 1.0)
					source += (1.0 - 1.0 / uEmissiveIntensity) * visorGlow(vTexcoord);
			}
			emissive = source * uEmissiveFactor * uEmissiveIntensity;
		}
		gl_FragColor = vec4(surfaceColor.rgb * lighting + emissive, surfaceColor.a);

	}

);
// -----------------------------------------------------------------------------
// RENDERER UTILITY HELPERS
// -----------------------------------------------------------------------------

namespace RenderUtils {

	inline int clampi(int v, int lo, int hi) {
		return (v < lo) ? lo : (v > hi ? hi : v);
	}

	inline bool is_major(int i, int majorEvery) {
		return (majorEvery > 0) ? ((i % majorEvery) == 0) : true;
	}

	inline void draw_aabb_wire(const glm::vec3& mn, const glm::vec3& mx) {
		glBegin(GL_LINES);

		// bottom
		glVertex3f(mn.x, mn.y, mn.z); glVertex3f(mx.x, mn.y, mn.z);
		glVertex3f(mx.x, mn.y, mn.z); glVertex3f(mx.x, mn.y, mx.z);
		glVertex3f(mx.x, mn.y, mx.z); glVertex3f(mn.x, mn.y, mx.z);
		glVertex3f(mn.x, mn.y, mx.z); glVertex3f(mn.x, mn.y, mn.z);

		// top
		glVertex3f(mn.x, mx.y, mn.z); glVertex3f(mx.x, mx.y, mn.z);
		glVertex3f(mx.x, mx.y, mn.z); glVertex3f(mx.x, mx.y, mx.z);
		glVertex3f(mx.x, mx.y, mx.z); glVertex3f(mn.x, mx.y, mx.z);
		glVertex3f(mn.x, mx.y, mx.z); glVertex3f(mn.x, mx.y, mn.z);

		// verticals
		glVertex3f(mn.x, mn.y, mn.z); glVertex3f(mn.x, mx.y, mn.z);
		glVertex3f(mx.x, mn.y, mn.z); glVertex3f(mx.x, mx.y, mn.z);
		glVertex3f(mx.x, mn.y, mx.z); glVertex3f(mx.x, mx.y, mx.z);
		glVertex3f(mn.x, mn.y, mx.z); glVertex3f(mn.x, mx.y, mx.z);

		glEnd();
	}

	inline void draw_rect_wire_xy(float x0, float y0, float x1, float y1, float z) {
		glBegin(GL_LINES);
		glVertex3f(x0, y0, z); glVertex3f(x1, y0, z);
		glVertex3f(x1, y0, z); glVertex3f(x1, y1, z);
		glVertex3f(x1, y1, z); glVertex3f(x0, y1, z);
		glVertex3f(x0, y1, z); glVertex3f(x0, y0, z);
		glEnd();
	}

	inline void draw_rect_wire_xz(float x0, float z0, float x1, float z1, float y) {
		glBegin(GL_LINES);
		glVertex3f(x0, y, z0); glVertex3f(x1, y, z0);
		glVertex3f(x1, y, z0); glVertex3f(x1, y, z1);
		glVertex3f(x1, y, z1); glVertex3f(x0, y, z1);
		glVertex3f(x0, y, z1); glVertex3f(x0, y, z0);
		glEnd();
	}

	inline void draw_rect_wire_yz(float y0, float z0, float y1, float z1, float x) {
		glBegin(GL_LINES);
		glVertex3f(x, y0, z0); glVertex3f(x, y1, z0);
		glVertex3f(x, y1, z0); glVertex3f(x, y1, z1);
		glVertex3f(x, y1, z1); glVertex3f(x, y0, z1);
		glVertex3f(x, y0, z1); glVertex3f(x, y0, z0);
		glEnd();
	}
}
#endif
