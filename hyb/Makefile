MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++11 -fopenmp

wave3d_mpi_omp: wave3d_mpi_omp.cpp
	$(MPICXX) $(CXXFLAGS) $< -o $@ -lm

clean:
	rm -f wave3d_mpi_omp
