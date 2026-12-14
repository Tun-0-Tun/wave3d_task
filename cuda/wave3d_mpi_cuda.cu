#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>

const double PI = M_PI;
const int KW[3] = {2, 1, 1};
const double TPH = 2*PI;

const int BK = 32, BJ = 8;
const int NB = 512, NT = 256;

int rank, P, lo, hi;
int nx, ny, nz;
double h[3], at;
dim3 block(BK, BJ), grid;
double *d_sx, *d_sy, *d_sz, *d_part;
std::vector<double> part(NB*NT), sbuf, rbuf;
double t_step, t_err, t_copy, t_mpi;

#define IDX(i,j,k) (((size_t)(i)*(ny+2)+(j))*(nz+2)+(k))

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        printf("rank %d: CUDA error: %s\n", rank, cudaGetErrorString(e));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

__global__ void init_kernel(double *u, const double *sx, const double *sy, const double *sz,
                            double c0, int ny, int nz) {
    int k = blockIdx.x * BK + threadIdx.x + 1;
    int j = blockIdx.y * BJ + threadIdx.y + 1;
    int i = blockIdx.z + 1;
    if (j <= ny && k <= nz)
        u[IDX(i,j,k)] = sx[i]*sy[j]*sz[k]*c0;
}

__global__ void step_kernel(double *out, const double *cur, const double *prev,
                            double a, double b, double c,
                            double ix, double iy, double iz, int ny, int nz) {
    int k = blockIdx.x * BK + threadIdx.x + 1;
    int j = blockIdx.y * BJ + threadIdx.y + 1;
    int i = blockIdx.z + 1;
    if (j > ny || k > nz) return;

    size_t p = IDX(i,j,k);
    size_t row = nz + 2;
    size_t plane = (size_t)(ny+2) * (nz+2);

    double u = cur[p];
    double lap = (cur[p-plane] - 2*u + cur[p+plane]) * ix
               + (cur[p-row] - 2*u + cur[p+row]) * iy
               + (cur[p-1] - 2*u + cur[p+1]) * iz;
    out[p] = a*u + b*prev[p] + c*lap;
}

// каждая нить хранит максимум по своим узлам, общий максимум берется на процессоре
__global__ void err_kernel(const double *u, const double *sx, const double *sy, const double *sz,
                           double cs, double *part, int nx, int ny, int nz) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int nthreads = gridDim.x * blockDim.x;
    int total = nx * ny * nz;
    double m = 0;
    for (int q = t; q < total; q += nthreads) {
        int i = q / (ny*nz) + 1;
        int j = (q / nz) % ny + 1;
        int k = q % nz + 1;
        double e = fabs(u[IDX(i,j,k)] - sx[i]*sy[j]*sz[k]*cs);
        if (e > m) m = e;
    }
    part[t] = m;
}

void step(double *out, const double *cur, const double *prev, double a, double b, double c) {
    double t0 = MPI_Wtime();
    step_kernel<<<grid, block>>>(out, cur, prev, a, b, c,
                                 1/(h[0]*h[0]), 1/(h[1]*h[1]), 1/(h[2]*h[2]), ny, nz);
    cudaDeviceSynchronize();
    t_step += MPI_Wtime() - t0;
}

// плоскости по x отправляются через хост
void exchange(double *u) {
    size_t pl = (size_t)(ny+2) * (nz+2);
    size_t bytes = pl * sizeof(double);
    double t0 = MPI_Wtime();
    check(cudaMemcpy(sbuf.data(), u + nx*pl, bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(sbuf.data() + pl, u + pl, bytes, cudaMemcpyDeviceToHost));
    double t1 = MPI_Wtime();
    MPI_Sendrecv(sbuf.data(), pl, MPI_DOUBLE, hi, 0, rbuf.data(), pl, MPI_DOUBLE, lo, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(sbuf.data() + pl, pl, MPI_DOUBLE, lo, 1, rbuf.data() + pl, pl, MPI_DOUBLE, hi, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    double t2 = MPI_Wtime();
    check(cudaMemcpy(u, rbuf.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(u + (nx+1)*pl, rbuf.data() + pl, bytes, cudaMemcpyHostToDevice));
    double t3 = MPI_Wtime();
    t_mpi += t2 - t1;
    t_copy += (t1 - t0) + (t3 - t2);
}

double err(const double *u, double t) {
    double t0 = MPI_Wtime();
    err_kernel<<<NB, NT>>>(u, d_sx, d_sy, d_sz, std::cos(at*t + TPH), d_part, nx, ny, nz);
    cudaDeviceSynchronize();
    double t1 = MPI_Wtime();
    check(cudaMemcpy(part.data(), d_part, NB*NT*sizeof(double), cudaMemcpyDeviceToHost));
    double t2 = MPI_Wtime();
    t_err += t1 - t0;
    t_copy += t2 - t1;
    return *std::max_element(part.begin(), part.end());
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    double tstart = MPI_Wtime();
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    if (argc < 5) {
        if (!rank) printf("usage: %s N Lx Ly Lz [K=20]\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int N = atoi(argv[1]), K = argc > 5 ? atoi(argv[5]) : 20;
    double L[3] = {atof(argv[2]), atof(argv[3]), atof(argv[4])};
    if (N < 2 || K < 2 || P > N) {
        if (!rank) printf("bad arguments\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    double s = 0, a2 = 0;
    for (int d = 0; d < 3; d++) {
        h[d] = L[d]/N;
        s += 1/(h[d]*h[d]);
        a2 += (double)KW[d]*KW[d]/(L[d]*L[d]);
    }
    double tau = 0.9/std::sqrt(s);
    at = PI*std::sqrt(a2);

    int ndev;
    check(cudaGetDeviceCount(&ndev));
    check(cudaSetDevice(rank % ndev));

    // ось x делится на куски по процессам, процессы стоят в кольце
    lo = (rank + P - 1) % P;
    hi = (rank + 1) % P;
    int base = N/P, rem = N%P;
    nx = base + (rank < rem);
    int first = rank*base + (rank < rem ? rank : rem);
    ny = N-1;
    nz = N-1;
    grid = dim3((nz + BK - 1)/BK, (ny + BJ - 1)/BJ, nx);

    std::vector<double> sx(nx+2, 0.0), sy(ny+2, 0.0), sz(nz+2, 0.0);
    for (int i = 1; i <= nx; i++) sx[i] = std::sin(KW[0]*PI*((first+i-1)*h[0])/L[0]);
    for (int j = 1; j <= ny; j++) sy[j] = std::sin(KW[1]*PI*(j*h[1])/L[1]);
    for (int k = 1; k <= nz; k++) sz[k] = std::sin(KW[2]*PI*(k*h[2])/L[2]);

    check(cudaMalloc(&d_sx, sx.size()*sizeof(double)));
    check(cudaMalloc(&d_sy, sy.size()*sizeof(double)));
    check(cudaMalloc(&d_sz, sz.size()*sizeof(double)));
    check(cudaMemcpy(d_sx, sx.data(), sx.size()*sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_sy, sy.data(), sy.size()*sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_sz, sz.data(), sz.size()*sizeof(double), cudaMemcpyHostToDevice));

    size_t tot = (size_t)(nx+2)*(ny+2)*(nz+2);
    double *prev, *cur, *next;
    check(cudaMalloc(&prev, tot*sizeof(double)));
    check(cudaMalloc(&cur, tot*sizeof(double)));
    check(cudaMalloc(&next, tot*sizeof(double)));
    check(cudaMalloc(&d_part, NB*NT*sizeof(double)));
    check(cudaMemset(prev, 0, tot*sizeof(double)));
    check(cudaMemset(cur, 0, tot*sizeof(double)));
    check(cudaMemset(next, 0, tot*sizeof(double)));
    sbuf.resize(2*(ny+2)*(nz+2));
    rbuf.resize(2*(ny+2)*(nz+2));

    std::vector<double> errs(K+1, 0.0);
    cudaDeviceSynchronize();
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    double t_init = t0 - tstart;

    init_kernel<<<grid, block>>>(prev, d_sx, d_sy, d_sz, std::cos(TPH), ny, nz);
    cudaDeviceSynchronize();
    t_step += MPI_Wtime() - t0;
    exchange(prev);

    step(cur, prev, prev, 1, 0, tau*tau/2);
    exchange(cur);
    errs[1] = err(cur, tau);

    for (int m = 1; m < K; m++) {
        step(next, cur, prev, 2, -1, tau*tau);
        exchange(next);
        errs[m+1] = err(next, (m+1)*tau);
        std::swap(prev, cur);
        std::swap(cur, next);
    }

    check(cudaGetLastError());
    double tl = MPI_Wtime() - t0;

    double tt[6] = {t_init, tl, t_step, t_err, t_copy, t_mpi}, tm[6];
    MPI_Reduce(tt, tm, 6, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, errs.data(), K+1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    if (!rank)
        printf("MPI+CUDA P=%d N=%d L=%g,%g,%g K=%d tau=%.3e time=%.6f init=%.6f step=%.6f err=%.6f "
               "copy=%.6f mpi=%.6f max_err=%.6e final_err=%.6e\n",
               P, N, L[0], L[1], L[2], K, tau, tm[1], tm[0], tm[2], tm[3], tm[4], tm[5],
               *std::max_element(errs.begin(), errs.end()), errs[K]);

    MPI_Finalize();
    return 0;
}
