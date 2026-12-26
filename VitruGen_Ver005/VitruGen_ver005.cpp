/* Copyright (c) 2026, ANAHEIM SYSTEMS DYNAMICS CORPORATION.
 *
 * All rights reserved.
 *
 * Anaheim Systems Dynamics Software Product Development Project
 *
 * ---------------------------------------------------------------------------
 * PRODUCT INFORMATION
 * ---------------------------------------------------------------------------
 *
 * Product Title : VitruGen SIMCAD
 * Engine        : Euclid Engine
 * Version       : 0.0.5
 * Build Codename: Articulated Systems and Simulation Architecture
 *
 * VitruGen runs on Euclid Engine.
 *
 * ---------------------------------------------------------------------------
 * VERSION 0.0.5 DEVELOPMENT IDENTITY
 * ---------------------------------------------------------------------------
 *
 * Version 0.0.5 marks the transition of VitruGen SIMCAD from an individual
 * static particle authoring environment into a modular mechanical assembly
 * and interactive simulation platform.
 *
 * Building upon the workspace domain architecture established in
 * Version 0.0.4_R, this development cycle introduces two primary workspaces:
 *
 *     GRID_3D   -> LINKED_PARTICLES
 *     SIMCAD_4D -> SAND_BOX
 *
 * LINKED_PARTICLES shall provide an articulated object assembly environment
 * in which independently authored static particles may be interconnected
 * through configurable joint nodes to form composite mechanical systems.
 *
 * SAND_BOX shall provide an interactive simulation environment in which
 * authored static particles and linked particle assemblies may be instantiated,
 * controlled, and evaluated within a shared simulation domain over time.
 *
 * The development objective is to establish a continuous workflow connecting
 * geometry authoring, material authoring, mechanical assembly, articulation,
 * and runtime simulation within a unified platform.
 *
 * ---------------------------------------------------------------------------
 * VERSION 0.0.5 CORE DEVELOPMENT COMMITMENTS
 * ---------------------------------------------------------------------------
 *
 * 1. SINGLE_PARTICLE ASSET FOUNDATION
 *
 *    - Preserve the existing static particle authoring workflow.
 *    - Maintain backward compatibility with VSPA Version 1 assets.
 *    - Support VSPA Version 2 articulated sub-link assemblies.
 *    - Preserve authored geometry, materials, textures, joint definitions,
 *      emitter configurations, and native volumetric resources.
 *    - Maintain the distinction between physical particles and internal
 *      sub-link components.
 *
 * 2. GRID_3D: LINKED_PARTICLES WORKSPACE
 *
 *    - Enable loading and placement of authored static particles.
 *    - Establish configurable inter-particle joint connections.
 *    - Support hierarchical and articulated mechanical assemblies.
 *    - Provide joint configuration, motion limits, and articulation preview.
 *    - Preserve independent sub-link functionality within each particle.
 *    - Establish assembly-level persistence and reusable composite assets.
 *    - Introduce an isolated simulation preview for mechanical assemblies.
 *
 * 3. SIMCAD_4D: SAND_BOX WORKSPACE
 *
 *    - Establish a shared simulation domain for authored assets.
 *    - Support instantiation of static particles and composite assemblies.
 *    - Separate asset definitions from runtime instance state.
 *    - Establish foundational rigid-body and joint simulation capabilities.
 *    - Introduce runtime interaction and simulation control mechanisms.
 *    - Establish an extensible interface for future behavioral systems.
 *
 * 4. EUCLID ENGINE ARCHITECTURE
 *
 *    - Preserve the modular Workspace Behavioral Object architecture.
 *    - Maintain separation between workspace behavior, rendering,
 *      simulation, input processing, and asset management.
 *    - Promote reusable simulation and rendering subsystems across domains.
 *    - Minimize unnecessary duplication of geometry and simulation resources.
 *    - Establish consistent interfaces between authoring and runtime systems.
 *    - Maintain CUDA and OpenGL interoperability where applicable.
 *
 * 5. DEVELOPMENT VALIDATION
 *
 *    - Maintain compile-and-run regression checkpoints.
 *    - Validate asset serialization and restoration.
 *    - Verify joint transformation and collision behavior.
 *    - Monitor rendering and simulation performance through FPS and TPS.
 *    - Prioritize functional reliability before feature expansion.
 *
 * ---------------------------------------------------------------------------
 * DEVELOPMENT SAFETY RULE
 * ---------------------------------------------------------------------------
 *
 * Version 0.0.4_R is the functional baseline.
 *
 * Architectural changes introduced in Version 0.0.5 must be performed
 * incrementally, with compile-and-run regression checkpoints after each
 * meaningful migration step.
 *
 * Working subsystems should be migrated before they are redesigned.
 *
 * New workspaces must not compromise the functional integrity of existing
 * workspaces, authored assets, or established user interaction workflows.
 *
 * ---------------------------------------------------------------------------
 * THIRD-PARTY SOFTWARE NOTICE
 * ---------------------------------------------------------------------------
 *
 * Portions of the CUDA simulation, volume-processing, interoperability, and
 * Marching Cubes foundations may contain or derive from NVIDIA CUDA Samples
 * or other third-party software.
 *
 * Applicable copyright notices, license headers, attribution requirements,
 * and third-party documentation must be preserved where required.
 *
 * Anaheim Systems Dynamics retains ownership of its original VitruGen and
 * Euclid Engine architecture, interfaces, workflows, tools, modifications,
 * and independently authored source code, subject to applicable third-party
 * rights and licenses.
 */

#include "EuclidEngine.h" 

int main(int argc, char** argv) {
	EuclidEngine engine;
	if (!engine.init(argc, argv)) return 1;

	engine.run();

	return 0;
}