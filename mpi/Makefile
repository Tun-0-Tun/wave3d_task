MPICXX = mpicxx
CXXFLAGS = -O3 -std=c++11

wave3d_mpi: wave3d_mpi.cpp
	$(MPICXX) $(CXXFLAGS) $< -o $@ -lm

clean:
	rm -f wave3d_mpi
