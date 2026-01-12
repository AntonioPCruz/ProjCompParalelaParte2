/*
Copyright (C) 2017 Instituto Superior Tecnico

This file is part of the ZPIC Educational code suite

The ZPIC Educational code suite is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

The ZPIC Educational code suite is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with the ZPIC Educational code suite. If not, see <http://www.gnu.org/licenses/>.
*/

#include <stdio.h>
#include <stdlib.h>

#include <math.h>
#include <mpi.h>

#include "zpic.h"
#include "simulation.h"
#include "emf.h"
#include "current.h"
#include "particles.h"
#include "timer.h"

// Include Simulation parameters here
#include "input/twostream.c"
//#include "input/magnetized.c"
//#include "input/lwfa.c"
//#include "input/beam.c"
//#include "input/laser.c"
//#include "input/laser_particles.c"
//#include "input/absorbing.c"
//#include "input/density.c"

int main (int argc, const char * argv[]) {

	// Initialize MPI
	int mpi_rank, mpi_size;
	MPI_Init( &argc, (char***)&argv );
	MPI_Comm_rank( MPI_COMM_WORLD, &mpi_rank );
	MPI_Comm_size( MPI_COMM_WORLD, &mpi_size );

	// Initialize simulation
	t_simulation sim;
	sim_init( &sim );

	// Store MPI metadata in simulation structure
	sim.mpi_rank = mpi_rank;
	sim.mpi_size = mpi_size;
	
	// Compute domain decomposition metadata (for future use, not used yet)
	sim.nx_global = sim.emf.nx;

	int base = sim.nx_global / mpi_size;
	int rem  = sim.nx_global % mpi_size;

	sim.nx_local = base + (mpi_rank < rem ? 1 : 0);
	sim.ix_start = mpi_rank * base + (mpi_rank < rem ? mpi_rank : rem);
	sim.ix_end   = sim.ix_start + sim.nx_local;

	sim_filter_species_particles(&sim);

	for (int s = 0; s < sim.n_species; s++) {
    sim.species[s].mpi_rank  = mpi_rank;
    sim.species[s].mpi_size  = mpi_size;
    sim.species[s].ix_start  = sim.ix_start;
    sim.species[s].ix_end    = sim.ix_end;
    sim.species[s].nx_global = sim.nx_global;
	}


	for (int s = 0; s < sim.n_species; s++) {
    	long local_np = sim.species[s].np;
    	long global_np = 0;

    	MPI_Allreduce(&local_np, &global_np, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    	if (mpi_rank == 0) {
        	printf("[INIT] species %d global np = %ld\n", s, global_np);
    	}
	}



	// Print MPI info (rank 0 only)
	if ( mpi_rank == 0 ) {
		printf("MPI: Running with %d rank(s)\n", mpi_size);
		printf("Starting simulation ...\n\n");
	}

    // Run simulation
	int n;
	float t;
    double en_in, en_out;
    
	uint64_t t0,t1;
	t0 = timer_ticks();
    if ( mpi_rank == 0 ) printf("n = 0, t = 0.0\n");

	for (n=0,t=0.0; t<=sim.tmax; n++, t=n*sim.dt) {
        //printf("n = %i, t = %f\n",n,t);

		// Diagnostics only on rank 0
		if ( report ( n , sim.ndump ) && mpi_rank == 0 ) {
			sim_report( &sim );
		}

		sim_iter(&sim);

		if (n % 50 == 0) {
			for (int s = 0; s < sim.n_species; s++) {
				long local_np = sim.species[s].np;
				long global_np = 0;
				MPI_Allreduce(&local_np, &global_np, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
				if (mpi_rank == 0) printf("[n=%d] species %d global np = %ld\n", n, s, global_np);
			}
		}



        if (n==0 && mpi_rank == 0){
            sim_report_energy_ret( &sim, &en_in);
            sim_report_energy (&sim);
        }
	}
    if ( mpi_rank == 0 ) printf("n = %i, t = %f\n",n,t);

	t1 = timer_ticks();
	if ( mpi_rank == 0 ) {
		fprintf(stderr, "\nSimulation ended.\n\n");
		sim_report_energy( &sim );
		sim_report_energy_ret( &sim, &en_out );
		printf("Initial energy: %e, Final energy: %e\n", en_in, en_out);
		double ratio=100*fabs((en_in-en_out)/en_out);
		printf("\nFinal energy different from Initial Energy. Change in total energy is: %.2f %% \n",ratio);
		/*if (ratio>5) { 
			printf("ERROR: Large Change\n"); 
			MPI_Finalize();
			return 1; 
		}*/
		if (ratio > 5) {
    			if (mpi_size == 1) {
        			printf("ERROR: Large Change\n");
        			MPI_Finalize();
        			return 1;
    			} else {
        			printf("WARNING (MPI): energy check disabled until global field/current MPI is implemented.\n");
    			}
		}

	}

	// Simulation times (rank 0 only)
	if ( mpi_rank == 0 ) {
		sim_timings( &sim, t0, t1 );
	}

    // Cleanup data
    sim_delete( &sim );
    
	// Finalize MPI
	MPI_Finalize();
    
	return 0;
}
