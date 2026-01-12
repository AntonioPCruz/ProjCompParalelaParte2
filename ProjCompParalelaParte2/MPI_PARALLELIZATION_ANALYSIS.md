# MPI Parallelization Analysis for ZPIC 1D PIC Code

## Overview

This document provides a structured analysis of the ZPIC 1D Particle-In-Cell (PIC) simulation code from the perspective of MPI-based distributed-memory parallelization. The analysis identifies data structures, communication patterns, and potential challenges without proposing specific MPI implementations.

---

## 1. Data Ownership Analysis

### 1.1 `t_simulation` Structure

**Physical Representation:**
- Container structure that holds all simulation components (EM fields, current, particle species)
- Represents the entire simulation state

**Grid-based or Particle-based:**
- Neither directly - it's a container structure

**Updated Every Iteration:**
- Yes, indirectly through its components (`emf`, `current`, `species`)

**Naturally Local to Spatial Subdomain:**
- No - this is a global container. Each MPI rank would need its own `t_simulation` instance, but the contained data structures would be distributed.

---

### 1.2 `t_emf` (Electromagnetic Fields)

**Physical Representation:**
- Electric field (E) and magnetic field (B) arrays on a 1D spatial grid
- Fields are staggered on a Yee mesh (different components at different positions)

**Grid-based or Particle-based:**
- **Grid-based** - arrays indexed by spatial position (`nx` grid points)

**Updated Every Iteration:**
- Yes - fields are advanced using FDTD (Finite Difference Time Domain) method in `emf_advance()`

**Naturally Local to Spatial Subdomain:**
- **Yes** - fields are naturally decomposed by spatial position
- Each MPI rank would own a contiguous subdomain of the grid
- Guard cells (`gc[0]` and `gc[1]`) already exist for boundary handling
- Arrays: `E_buf`, `B_buf` (includes guard cells), `E`, `B` (pointers to interior)

**Key Arrays:**
- `E_buf`, `B_buf`: Full arrays including guard cells
- `E`, `B`: Pointers to interior cells (excluding lower guard cells)
- `E_part`, `B_part`: Fields as seen by particles (may include external fields)

---

### 1.3 `t_current` (Electric Current Density)

**Physical Representation:**
- Electric current density J on the same 1D spatial grid as EM fields
- Deposited by particles during their motion

**Grid-based or Particle-based:**
- **Grid-based** - array indexed by spatial position

**Updated Every Iteration:**
- Yes - zeroed at start of iteration, then accumulated by particle deposition, then updated with boundary conditions and smoothing

**Naturally Local to Spatial Subdomain:**
- **Yes** - naturally decomposed by spatial position
- Guard cells exist (`gc[0]` and `gc[1]`)
- Arrays: `J_buf` (includes guard cells), `J` (pointer to interior)

**Key Arrays:**
- `J_buf`: Full array including guard cells
- `J`: Pointer to interior cells

---

### 1.4 `t_species` (Particle Species)

**Physical Representation:**
- Collection of particles of a given species (e.g., electrons, ions)
- Each particle has position (`ix`, `x`) and momentum (`ux`, `uy`, `uz`)

**Grid-based or Particle-based:**
- **Particle-based** - array of particle structures

**Updated Every Iteration:**
- Yes - particles are pushed (position and velocity updated) in `spec_advance()`

**Naturally Local to Spatial Subdomain:**
- **Partially** - particles belong to spatial regions based on their position
- Particles can move between subdomains during simulation
- Each MPI rank would own particles currently in its spatial subdomain
- Array: `part[]` - dynamic array of `t_part` structures

**Key Data:**
- `part[]`: Array of particle structures
- `np`: Number of particles (varies as particles move)
- `np_max`: Maximum buffer size
- `nx`, `box`, `dx`: Grid information (same across all ranks for same species)

---

### 1.5 `t_part` (Individual Particle)

**Physical Representation:**
- Single particle with position and momentum

**Grid-based or Particle-based:**
- **Particle-based**

**Updated Every Iteration:**
- Yes - if the particle is in the current subdomain

**Naturally Local to Spatial Subdomain:**
- **Yes** - particle belongs to the subdomain containing its position (`ix`)

**Key Fields:**
- `ix`: Cell index (determines which subdomain owns the particle)
- `x`: Position within cell (0.0 to 1.0)
- `ux`, `uy`, `uz`: Generalized velocity components

---

## 2. MPI Domain Decomposition Hints

### 2.1 Variables Suggesting Spatial Domain Decomposition

**Grid Size Variables:**
- `emf->nx`: Number of grid points (excluding guard cells)
- `current->nx`: Number of grid points
- `spec->nx`: Number of grid points (for each species)
- These suggest dividing the `nx` grid points among MPI ranks

**Spatial Extent:**
- `emf->box`: Physical size of simulation box
- `emf->dx`: Grid cell size (`box / nx`)
- `current->box`, `current->dx`: Same spatial information
- `spec->box`, `spec->dx`: Same spatial information

**Guard Cells:**
- `emf->gc[0]`, `emf->gc[1]`: Lower and upper guard cell counts (currently 1 and 2)
- `current->gc[0]`, `current->gc[1]`: Lower and upper guard cell counts (1 and 2)
- Guard cells are **exactly** what would become halo/ghost regions in MPI

**Boundary Condition Types:**
- `emf->bc_type`: `EMF_BC_PERIODIC`, `EMF_BC_OPEN`, `EMF_BC_NONE`
- `current->bc_type`: `CURRENT_BC_PERIODIC`, `CURRENT_BC_NONE`
- `spec->bc_type`: `PART_BC_PERIODIC`, `PART_BC_OPEN`, `PART_BC_NONE`
- Periodic boundaries suggest circular communication patterns
- Open boundaries suggest one-sided communication

---

### 2.2 Ghost Cell Usage

**EM Fields (`emf_update_gc()` in `emf.c`):**
- Guard cells are updated for periodic boundaries
- Lower guard cells (`i < 0`) are copied from upper interior cells (`nx + i`)
- Upper guard cells (`i >= nx`) are copied from lower interior cells (`i`)
- **In MPI**: These would become halo exchanges with neighboring ranks

**Current Density (`current_update_gc()` in `current.c`):**
- For periodic boundaries, lower guard cells accumulate values from upper boundary cells
- Then values are copied from lower to upper guard cells
- **In MPI**: This would require communication to handle periodic wrap-around

**Field Solver Access:**
- `yee_b()` accesses `E[i+1]` and `E[i]` for `i` from `-1` to `nx`
- `yee_e()` accesses `B[i]` and `B[i-1]` for `i` from `0` to `nx+1`
- These stencils require guard cells to be valid
- **In MPI**: Guard cells must be updated via halo exchange before field solve

---

### 2.3 Arrays Requiring Halo Exchange

**EM Fields:**
- `E_buf[]` / `E[]`: Need guard cells updated before `yee_b()` and `yee_e()`
- `B_buf[]` / `B[]`: Need guard cells updated before `yee_b()` and `yee_e()`
- `E_part[]`, `B_part[]`: If used, need same guard cells as `E[]` and `B[]`

**Current Density:**
- `J_buf[]` / `J[]`: Need guard cells for:
  - Current smoothing (`current_smooth()`) which uses 3-point stencil
  - Periodic boundary condition handling

**Particle Field Access:**
- Particles in boundary cells need to access fields in guard cells
- `interpolate_fld()` accesses `E[ih]`, `E[ih+1]`, `B[i]`, `B[i+1]` where `ih` can be `i-1`
- Particles near subdomain boundaries need valid guard cells

---

## 3. Communication-Sensitive Regions

### 3.1 Neighbor Communication Required

**Before Field Advance (`emf_advance()`):**
- Guard cells must be updated via halo exchange
- Required before `yee_b()` and `yee_e()` field updates
- Location: `emf_update_gc()` called in `emf_advance()`

**After Current Deposition:**
- Particles near subdomain boundaries deposit current into guard cells
- These guard cell contributions must be communicated to neighboring ranks
- Location: After `spec_advance()` loop, before `current_update()`

**Current Smoothing:**
- `current_smooth()` applies 3-point kernel that accesses neighboring cells
- Requires guard cells to be valid
- Location: Inside `current_update()`, called `current_smooth()`

**Moving Window:**
- `emf_move_window()` shifts all field data left by one cell
- In MPI, this would require communication at the right boundary
- Location: `emf_move_window()` called in `emf_advance()`

---

### 3.2 Global Reductions Required

**Energy Calculations:**
- `emf_get_energy()` sums field energy over all grid points
- `spec->energy` is accumulated per species (sum over all particles)
- `sim_report_energy()` sums energy from all species
- **In MPI**: Requires `MPI_Allreduce` or `MPI_Reduce` to get global totals
- Location: `sim_report_energy()`, `sim_report_energy_ret()`

**Diagnostics:**
- Some diagnostic outputs may need global information
- Total particle counts per species
- Location: Various `*_report()` functions

---

### 3.3 Particle Migration Across Subdomains

**During Particle Push:**
- Particles move during `spec_advance()`
- Particles can cross subdomain boundaries (change `ix` to different rank's domain)
- **In MPI**: Particles leaving a rank's subdomain must be sent to the appropriate neighbor rank
- Location: After position update in `spec_advance()`, before boundary condition handling

**Boundary Condition Handling:**
- Periodic boundaries: particles leaving one end enter the other
- Open boundaries: particles leaving the domain are removed
- **In MPI**: Periodic boundaries require communication between first and last ranks
- Location: Boundary condition code in `spec_advance()` (lines 1044-1064)

**Moving Window:**
- `spec_move_window()` shifts all particle `ix` values left
- Particles may need to be migrated between ranks
- Location: `spec_move_window()` called in `spec_advance()`

---

## 4. Control-Flow Structure

### 4.1 Simulation Time Loop

**Location:** `main.c`, lines 59-70

```c
for (n=0,t=0.0; t<=sim.tmax; n++, t=n*sim.dt) {
    if ( report ( n , sim.ndump ) ) sim_report( &sim );
    sim_iter( &sim );
    // ... energy reporting ...
}
```

**Parallelization Characteristics:**
- **Naturally parallel** - each iteration is independent (except for state carried forward)
- All ranks must synchronize at the end of each iteration
- **Requires synchronization**: `MPI_Barrier` or implicit synchronization via communication

---

### 4.2 `sim_iter()` Function

**Location:** `simulation.c`, lines 45-56

**Structure:**
1. `current_zero()` - Zero current density
2. Loop over species: `spec_advance()` - Advance particles and deposit current
3. `current_update()` - Update current boundary conditions and smoothing
4. `emf_advance()` - Advance EM fields

**Parallelization Characteristics:**

**Step 1 (`current_zero()`):**
- **Naturally parallel** - each rank zeros its own subdomain
- No communication needed

**Step 2 (Species loop):**
- **Naturally parallel** - each rank processes particles in its subdomain
- **Requires communication**: After loop, particles that moved to other subdomains must be migrated
- Current deposited into guard cells must be communicated

**Step 3 (`current_update()`):**
- **Requires communication**: Guard cell updates for periodic boundaries
- Smoothing requires valid guard cells (halo exchange needed)

**Step 4 (`emf_advance()`):**
- **Requires communication**: Guard cells must be updated before field solve
- Field solve stencils require neighbor data

---

### 4.3 `spec_advance()` Function

**Location:** `particles.c`, lines 919-1074

**Structure:**
1. Loop over all particles:
   - Interpolate fields at particle position
   - Advance particle velocity (Boris pusher)
   - Advance particle position
   - Deposit current
2. Calculate energy
3. Handle boundary conditions (periodic/open/moving window)
4. Sort particles (optional, for cache optimization)

**Parallelization Characteristics:**

**Particle Loop (lines 936-1035):**
- **Naturally parallel** - each rank processes particles in its subdomain
- **Communication needed**: 
  - Field interpolation may need guard cells (if particle near boundary)
  - Current deposition into guard cells must be communicated later

**Energy Calculation (line 1038):**
- **Naturally parallel** - local sum
- **Requires global reduction**: For global energy reporting

**Boundary Conditions (lines 1044-1064):**
- **Requires communication**: 
  - Particles crossing subdomain boundaries must be migrated
  - Periodic boundaries require communication between boundary ranks

**Sorting (lines 1067-1069):**
- **Naturally parallel** - each rank sorts its own particles
- No communication needed (but particles may have been migrated, so sorting is local)

---

### 4.4 `emf_advance()` Function

**Location:** `emf.c`, lines 548-577

**Structure:**
1. `yee_b()` - Advance B field (half step)
2. `yee_e()` - Advance E field (full step)
3. `mur_abc()` - Apply absorbing boundaries (if open)
4. `yee_b()` - Advance B field (half step)
5. `emf_update_gc()` - Update guard cells
6. `emf_update_part_fld()` - Update particle fields (if external fields)
7. `emf_move_window()` - Move window (if enabled)

**Parallelization Characteristics:**

**Field Solves (`yee_b()`, `yee_e()`):**
- **Requires communication**: Guard cells must be valid before solve
- Stencils access `E[i+1]`, `B[i-1]`, etc., requiring neighbor data
- **Naturally parallel** within subdomain after guard cells are updated

**Guard Cell Update (`emf_update_gc()`):**
- **Requires communication**: Halo exchange with neighbors
- Periodic boundaries require wrap-around communication

**Moving Window (`emf_move_window()`):**
- **Requires communication**: Data shift requires boundary communication
- All ranks must coordinate window movement

---

## 5. Design Risks

### 5.1 Parts Hard to Parallelize with MPI

**Moving Window Algorithm:**
- `emf_move_window()` and `spec_move_window()` shift all data left
- Requires coordinated movement across all ranks
- Particles and fields must be shifted, with boundary communication
- **Risk**: Complex communication pattern, potential for bugs

**Particle Sorting:**
- `spec_sort()` sorts particles by cell index for cache optimization
- In MPI, sorting is local to each rank, but particles may be unevenly distributed
- **Risk**: Load imbalance if particles cluster in certain subdomains

**Current Smoothing:**
- `current_smooth()` applies multiple passes of filtering
- Each pass requires guard cells, so multiple halo exchanges
- **Risk**: Communication overhead if smoothing is applied frequently

**External Fields:**
- `emf_update_part_fld()` updates fields seen by particles
- If custom external fields depend on global position, may need coordination
- **Risk**: External field functions may assume global indexing

---

### 5.2 Potential Sources of Load Imbalance

**Uneven Particle Distribution:**
- Particles can cluster in certain spatial regions
- Some ranks may have many more particles than others
- **Risk**: Load imbalance in `spec_advance()` particle loop
- **Mitigation**: Dynamic load balancing (particle migration) is complex

**Density Profiles:**
- Non-uniform density profiles (STEP, SLAB, RAMP, CUSTOM) create uneven initial particle distribution
- **Risk**: Initial load imbalance that may persist or worsen

**Moving Window:**
- Particles and fields are shifted, but distribution may become uneven
- **Risk**: Accumulating load imbalance over time

**Boundary Regions:**
- Boundary ranks may have additional work (boundary condition handling, communication)
- **Risk**: Slight load imbalance between interior and boundary ranks

---

### 5.3 Tightly Coupled Data Structures

**EM Fields and Current:**
- `emf_advance()` requires `current` as input
- Current is deposited by particles, then used immediately by field solver
- **Risk**: Tight coupling requires careful synchronization
- Current guard cells must be communicated before field solve

**Particles and Fields:**
- Particles interpolate fields (`interpolate_fld()`)
- Fields are advanced based on current from particles
- **Risk**: Circular dependency requires careful ordering:
  1. Particles need fields (interpolation)
  2. Particles deposit current
  3. Fields need current (field solve)

**Particles and Current:**
- Particles deposit current during `spec_advance()`
- Current is accumulated, then used by field solver
- **Risk**: Current deposition into guard cells requires communication before field solve

**Multiple Species:**
- All species deposit into the same `current` array
- Species are processed sequentially in `sim_iter()`
- **Risk**: Race conditions if parallelizing species loop (would need separate current arrays or synchronization)

**Guard Cells and Interior:**
- Guard cells are tightly coupled to interior cells
- Must be updated together, accessed together
- **Risk**: Inconsistent guard cells lead to incorrect field solves

---

### 5.4 Additional Design Considerations

**Periodic Boundaries:**
- Periodic boundaries require communication between first and last ranks
- More complex than simple neighbor communication
- **Risk**: Special case handling adds complexity

**Diagnostics:**
- Diagnostic functions (`*_report()`) may assume global arrays
- Energy calculations need global reductions
- **Risk**: Diagnostics may need significant refactoring

**Initialization:**
- `sim_new()`, `emf_new()`, `current_new()`, `spec_new()` initialize global structures
- In MPI, each rank must initialize its local portion
- **Risk**: Initialization code may need significant changes

**Dynamic Memory:**
- Particle arrays are dynamically allocated and can grow (`spec_grow_buffer()`)
- In MPI, each rank manages its own particle arrays
- **Risk**: Memory usage may be uneven across ranks

---

## Summary

The ZPIC code is **well-suited for spatial domain decomposition** because:

1. **Grid-based data structures** (`t_emf`, `t_current`) are naturally decomposable by spatial position
2. **Guard cells already exist** - these map directly to MPI halo regions
3. **Particles are associated with spatial positions** - can be distributed by position
4. **Field solver uses local stencils** - requires only neighbor communication

**Main challenges** for MPI parallelization:

1. **Particle migration** - particles moving between subdomains
2. **Halo exchanges** - updating guard cells for field solves and current smoothing
3. **Load balancing** - uneven particle distribution
4. **Moving window** - coordinated data shifts across ranks
5. **Global reductions** - energy calculations and diagnostics
6. **Tight coupling** - careful synchronization between particles, current, and fields

The code structure suggests a **1D domain decomposition** where each MPI rank owns a contiguous subdomain of the spatial grid, along with the particles currently in that subdomain.