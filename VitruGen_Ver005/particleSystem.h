#ifndef __PARTICLESYSTEM_H__
#define __PARTICLESYSTEM_H__

#define DEBUG_GRID 0
#define DO_TIMING 0

#include <helper_functions.h>
#include <vector_functions.h>

#include "params_kernel.cuh"
#include "particleActuator.cuh"

// Phase 1: physical role is independent of the RGB display class
enum class ParticleType3D : uint {
	Independent = 0,
	Body,
	GroundContact,
	Hardpoint,
	Projectile
};

struct ParticleProperties3D {
	static constexpr uint UnassignedEntity = 0xFFFFFFFFu;

	float mass = 1.0f;
	float inverseMass = 1.0f;
	uint entityID = UnassignedEntity;
	ParticleType3D type = ParticleType3D::Independent;
	bool active = false;
};

// Live rotational state, vectors use world coordiantes except for the 
// principal moments, which are along the shape's local X, Y and Z axes
struct ParticleRotation3D {
	float3 particleInertia{};
	float3 angularMomentum{};
	float3 angularVelocity{};
	float3 pendingTorque{};
	float kineticEnergy = 0.f; // rotational part only
};

// Host-side rig component. Storage belongs to the assembly, independent of
// the legacy CUDA active prefix and of any renderer or asset repository.
struct KinematicParticle3D {
	int parent = -1;
	bool enabled = false;
	ParticleMotion3D motion = ParticleMotion3D::Kinematic;
	ParticleType3D role = ParticleType3D::Body;
	float mass = 1.f;
	float radius = .009765625f;
	CollisionKind3D kind = CollisionKind3D::Sphere;
	float3 scale{ 1,1,1 };
	ParticleJoint3D offset;
	ParticleActuator3D drive;

	ParticlePose3D evaluate(const ParticlePose3D& parentPose, float position) const;
	ParticleShape3D collision(const ParticlePose3D& pose) const;
};

struct ParticleProxy3D {
	float4 position;
	float4 velocity;
	float4 acceleration;
	
	float radius = 0.0f;
	uint objectId = 0;
	ParticleProperties3D physics;
	ParticleShape3D shape;
	ParticleRotation3D rotation;

	ParticleProxy3D() : 
		position(make_float4(0.0f, 0.0f, 0.0f, 1.0f)),
		velocity(make_float4(0.0f, 0.0f, 0.0f, 0.0f)),
		acceleration(make_float4(0.0f, 0.0f, 0.0f, 0.0f)),
		radius(0.0f),
		objectId(0) {
	}
};

class ParticleSystem {
public:
	
	ParticleSystem(
		uint numParticles,
		uint3 gridSize,
		bool bUseOpenGL
	);
	
	~ParticleSystem();
	
	enum ParticleConfig {
		CNFG_DEFAULT_RESTART,
		CNFG_RANDOM_RESTART,
		_NUM_CONFIGS
	};
	
	enum ParticleArray {
		POSITION,
		VELOCITY,
		ACCELERATION
	};
	
	enum ParticleClass {
		PARTICLE_NONE = 0,
		RED,
		BLUE,
		GREEN
	};
	
	int getNumParticles() const { return m_numParticles; }
	uint getCapacity() const { return m_numParticles; }
	uint getActiveParticleCount() const { return m_activeParticleCount; }
	bool setActiveParticleCount(uint count);
	// Original storage indices, including reserved slots. Only the active
	// prefix participates in the legacy simulation. Count changes preserve
	// authored properties. reset() and addSphere() restore slot defaults.
	bool getParticleShape(uint index, ParticleShape3D& out) const;
	bool setParticleShape(uint index, const ParticleShape3D& shape);
	bool getParticleRotation(uint index, ParticleRotation3D& out) const;
	bool setParticleAngularVelocity(uint index, float3 worldRadPerSecond);
	// Accumulate for one valid update. Repeat for a sustained torque
	bool addParticleTorque(uint index, float3 worldTorque);
	bool getParticleProperties(uint index, ParticleProperties3D& out) const;
	bool setParticleProperties(uint index, float mass, uint entityID, ParticleType3D type);
	unsigned int getCurrentReadBuffer() const { return m_posVbo; }
	unsigned int getRadiiBuffer() const { return m_radVbo; }
	unsigned int getColorBuffer() const { return m_colorVBO; }
	
	float getParticleRadius() { return m_params.particleRadius; }
	uint3 getGridSize() { return m_params.gridSize; }
	float3 getCellSize() { return m_params.cellSize; }
	float3 getWorldOrigin() { return m_params.worldOrigin; }
	
	float* getArray(ParticleArray array);
	float4 getSingleParticle(ParticleArray array, uint index);
	float4 getUniformParticleColor() const { return m_uniformParticleColor; }
	
	// --- UNDER CONSTRUCTION ---
	//void setSimBoundary(float x) { m_params.boundary = x; }
	void setSimulationDomain(float boxSize);
	// --- UNDER CONSTRUCTION ---

	void dumpGrid();
	void dumpRadii(float* rad);
	void dumpRadii(float* rad, uint count);
	void dumpParticles(uint start, uint count);
	
	void update(float deltaTime);
	void reset(ParticleConfig config);
	void setDefaultColorRamp();
	bool setRGBParticleCounts(
		uint redCount,
		uint greenCount,
		uint blueCount
	);
	bool setUniformActiveRadii(float radius);
	bool setRandomActiveRadii(
		float minimumRadius,
		float maximumRadius,
		uint seed = 1973
	);
	void setUniformParticleColor(float r, float g, float b, float a = 1.0f);
	void setParticle(ParticleArray array, int index, float* data);
	void setArray(ParticleArray array, const float* data, int start, int count);
	
	void setIterations(int i) { m_solverIterations = i; }
	void setDamping(float x) { m_params.globalDamping = x; }
	void setGravity(float x) { m_params.gravity = make_float3(0.0f, x, 0.0f); }
	void setParticleRadius(float x) { m_params.particleRadius = x; }
	void setCollideSpring(float x) { m_params.spring = x; }
	void setCollideDamping(float x) { m_params.damping = x; }
	void setCollideShear(float x) { m_params.shear = x; }
	void setCollideAttraction(float x) { m_params.attraction = x; }
	
	void* getCudaPosVBO() const { return (void*)m_cudaPosVBO; }
	void* getCudaColorVBO() const { return (void*)m_cudaColorVBO; }
	
	ParticleProxy3D getSingleParticleProxy(uint index = 0);
	ParticleProxy3D getActiveParticle() { return getSingleParticleProxy(0); }
	
	uint addSphere(
		uint start,
		const float* position,
		const float* velocity,
		int latticeRadius,
		float spacing
	);
	
protected:
	ParticleSystem() {}
	
	uint createVBO(uint size);
	
	void _initialize(uint numParticles);
	void _finalize();
	void resetParticleProperties(uint start, uint count);
	void uploadParticleProperties(uint start, uint count);
	bool readRotation(uint index, const ParticleShape3D& shape,
		float radius, ParticleRotation3D& out) const;
	void initGrid(uint* size, float spacing, float jitter, uint numParticles);
	
protected:
	bool m_bInitialized;
	bool m_nbody = false;
	bool m_collisions = true;
	
	/// <CPU DATA> //////////////////////////////////////////////
	uint m_numParticles;
	uint m_activeParticleCount;
	uint m_numGridCells;
	
	uint* m_hParticleHash;
	uint* m_hCellStart;
	uint* m_hCellEnd;
	uint3 m_gridSize;
	
	float* m_hPos;
	float* m_hVel;
	float* m_hAcc;
	// Host owns the metadata untill kernels start writing these fields
	float* m_hMass = nullptr;
	ParticleShape3D* m_hShapes = nullptr;
	float m_maxUploadedRadius = 0.f;
	float* m_hInvMass = nullptr;
	uint* m_hEntityID = nullptr;
	uint* m_hParticleType = nullptr;
	uint* m_hParticleActive = nullptr;
	/// </CPU DATA> //////////////////////////////////////////////
	
	int m_solverIterations;
	
	/// <GPU DATA> //////////////////////////////////////////////
	uint m_radVbo;
	uint m_posVbo;
	uint m_colorVBO;
	uint m_gridSortBits;
	
	uint* m_dGridParticleHash;
	uint* m_dGridParticleIndex;
	uint* m_dCellStart;
	uint* m_dCellEnd;
	
	float* m_dPos;
	float* m_dVel;
	float* m_dAcc;
	// One scalar per slot. Keep position.w (legacy N-body mass) and
	// velocity.w (radius) unchanged for existing kernels.
	float* m_dMass = nullptr;
	ParticleShape3D* m_dShapes = nullptr;
	float3* m_dAngularMomentum = nullptr;
	float3* m_dTorque = nullptr;
	float3* m_dOmegaSnapshot = nullptr;
	float* m_dInvMass = nullptr;
	uint* m_dEntityID = nullptr;
	uint* m_dParticleType = nullptr;
	uint* m_dParticleActive = nullptr;
	float* m_dSortedPos;
	float* m_dSortedVel;
	float* m_cudaPosVBO;
	float* m_cudaColorVBO;
	
	struct cudaGraphicsResource* m_cuda_posvbo_resource;
	struct cudaGraphicsResource* m_cuda_radvbo_resource;
	struct cudaGraphicsResource* m_cuda_colorvbo_resource;
	/// </GPU DATA> //////////////////////////////////////////////
	
	SimParams m_params;
	ParticleClass* m_particleClass;
	
	float4 m_uniformParticleColor{ 1.0f, 0.05f, 0.0f, 1.0f };
};

#endif
