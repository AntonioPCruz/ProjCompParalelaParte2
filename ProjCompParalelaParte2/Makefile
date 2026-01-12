# =========================
# Compiler and flags
# =========================
# NOTE: Make sure MPI module is loaded before compiling:
#   module load OpenMPI
#   (or appropriate MPI module for your system)

CC = mpicc
CFLAGS = -Ofast -g -std=c99 -pedantic -Wall
LDFLAGS = -lm

# =========================
# Sources and target
# =========================

SOURCE = current.c emf.c particles.c random.c timer.c main.c simulation.c zdf.c
OBJ = $(SOURCE:.c=.o)
TARGET = zpic

# =========================
# Default target
# =========================

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CC) $(CFLAGS) -o $@ $(OBJ) $(LDFLAGS)

.c.o:
	$(CC) -c $(CFLAGS) $< -o $@

# =========================
# Run on Deucalion (MPI)
# =========================
# NOTE: 'make run' submits a SLURM job and returns immediately.
# Check job status: squeue -u $USER
# Check output: cat zpic.out
# Check errors: cat zpic.err

run:
	sbatch run.slurm
	@echo "Job submitted. Check status with: squeue -u $$USER"
	@echo "Check output files: zpic.out and zpic.err"

# =========================
# Documentation
# =========================

docs:
	doxygen ./Doxyfile

# =========================
# Clean
# =========================

clean:
	rm -f $(TARGET) $(OBJ)
	rm -rf docs