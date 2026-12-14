ARCH = sm_60
HOST_COMP = mpicc

wave3d_mpi_cuda: wave3d_mpi_cuda.cu
	nvcc -O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) $< -o $@ -lstdc++ -lm

clean:
	rm -f wave3d_mpi_cuda
