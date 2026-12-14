CXXFLAGS = -O3 -std=c++11 -fopenmp

wave3d_omp: wave3d_omp.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

clean:
	rm -f wave3d_omp
