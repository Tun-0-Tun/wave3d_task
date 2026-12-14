#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>

constexpr double PI = M_PI;

static const int KW[3] = {2, 1, 1};
static const double PH[3] = {0, 0, 0};
static const double TPH = 2*PI;
static const int PER[3] = {1, 0, 0};

static int nx, ny, nz;
static double h[3], at, tph;
static std::vector<double> sx, sy, sz;
static double t_step, t_err, t_comm;
static double now() { return MPI_Wtime(); }
#define IDX(i,j,k) (((size_t)(i)*(ny+2)+(j))*(nz+2)+(k))

static void step(double *out, const double *cur, const double *prev,
                 double a, double b, double c) {
    const double ix = 1/(h[0]*h[0]), iy = 1/(h[1]*h[1]), iz = 1/(h[2]*h[2]);
    double tt = now();
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++)
            for (int k = 1; k <= nz; k++) {
                size_t p = IDX(i,j,k);
                double u = cur[p];
                double lap = (cur[IDX(i-1,j,k)] - 2*u + cur[IDX(i+1,j,k)]) * ix
                           + (cur[IDX(i,j-1,k)] - 2*u + cur[IDX(i,j+1,k)]) * iy
                           + (cur[p-1] - 2*u + cur[p+1]) * iz;
                out[p] = a*u + b*prev[p] + c*lap;
            }
    t_step += now() - tt;
}

static double local_err(const double *u, double t) {
    double tt = now();
    double cs = std::cos(at*t + tph), m = 0;
#pragma omp parallel for collapse(2) schedule(static) reduction(max:m)
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++)
            for (int k = 1; k <= nz; k++) {
                double e = std::fabs(u[IDX(i,j,k)] - sx[i]*sy[j]*sz[k]*cs);
                if (e > m) m = e;
            }
    t_err += now() - tt;
    return m;
}

int main(int argc, char **argv) {
    // MPI вызывает только главная нить
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    double ts = MPI_Wtime();
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (argc < 5) {
        if (!rank) std::fprintf(stderr, "usage: %s N Lx Ly Lz [K=20]\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int N = atoi(argv[1]), K = argc > 5 ? atoi(argv[5]) : 20;
    double L[3] = {atof(argv[2]), atof(argv[3]), atof(argv[4])};
    if (N < 2 || K < 2) {
        if (!rank) std::fprintf(stderr, "bad arguments\n");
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
    tph = TPH;

    int dims[3] = {0,0,0}, coord[3], lo[3], hi[3];
    MPI_Comm cart;
    MPI_Dims_create(P, 3, dims);
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, PER, 0, &cart);
    MPI_Cart_coords(cart, rank, 3, coord);
    for (int d = 0; d < 3; d++) MPI_Cart_shift(cart, d, 1, &lo[d], &hi[d]);

    int n[3], first[3];
    for (int d = 0; d < 3; d++) {
        int nunk = PER[d] ? N : N-1, g0 = PER[d] ? 0 : 1;
        int base = nunk/dims[d], rem = nunk%dims[d], c = coord[d];
        n[d] = base + (c < rem);
        first[d] = g0 + c*base + (c < rem ? c : rem);
    }
    nx = n[0]; ny = n[1]; nz = n[2];

    std::vector<double> *f[3] = {&sx, &sy, &sz};
    for (int d = 0; d < 3; d++) {
        f[d]->assign(n[d]+2, 0.0);
        for (int i = 1; i <= n[d]; i++)
            (*f[d])[i] = std::sin(KW[d]*PI*((first[d]+i-1)*h[d])/L[d] + PH[d]);
    }

    MPI_Datatype ty[3][4];
    int sizes[3] = {nx+2, ny+2, nz+2};
    for (int d = 0; d < 3; d++) {
        int pos[4] = {n[d], 0, 1, n[d]+1};
        for (int q = 0; q < 4; q++) {
            int sub[3] = {nx, ny, nz}, st[3] = {1,1,1};
            sub[d] = 1; st[d] = pos[q];
            MPI_Type_create_subarray(3, sizes, sub, st, MPI_ORDER_C, MPI_DOUBLE, &ty[d][q]);
            MPI_Type_commit(&ty[d][q]);
        }
    }
#define EXCHANGE(u) { double tc = MPI_Wtime(); \
    for (int d = 0; d < 3; d++) { \
        MPI_Sendrecv(u, 1, ty[d][0], hi[d], 0, u, 1, ty[d][1], lo[d], 0, cart, MPI_STATUS_IGNORE); \
        MPI_Sendrecv(u, 1, ty[d][2], lo[d], 1, u, 1, ty[d][3], hi[d], 1, cart, MPI_STATUS_IGNORE); \
    } \
    t_comm += MPI_Wtime() - tc; }

    size_t tot = (size_t)(nx+2)*(ny+2)*(nz+2);
    double *prev = new double[tot], *cur = new double[tot], *next = new double[tot];
#pragma omp parallel for schedule(static)
    for (size_t q = 0; q < tot; q++) prev[q] = cur[q] = next[q] = 0;

    std::vector<double> errs(K+1, 0.0);
    MPI_Barrier(cart);
    double t0 = MPI_Wtime();
    double t_init = t0 - ts;

    double c0 = std::cos(tph);
    double ti = now();
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++)
            for (int k = 1; k <= nz; k++)
                prev[IDX(i,j,k)] = sx[i]*sy[j]*sz[k]*c0;
    t_step += now() - ti;
    EXCHANGE(prev)
    errs[0] = local_err(prev, 0);

    step(cur, prev, prev, 1, 0, tau*tau/2);
    EXCHANGE(cur)
    errs[1] = local_err(cur, tau);

    for (int m = 1; m < K; m++) {
        step(next, cur, prev, 2, -1, tau*tau);
        EXCHANGE(next)
        errs[m+1] = local_err(next, (m+1)*tau);
        std::swap(prev, cur); std::swap(cur, next);
    }

    double tt[5] = {MPI_Wtime() - t0, t_init, t_step, t_err, t_comm}, tm[5];
    MPI_Reduce(tt, tm, 5, MPI_DOUBLE, MPI_MAX, 0, cart);
    MPI_Allreduce(MPI_IN_PLACE, errs.data(), K+1, MPI_DOUBLE, MPI_MAX, cart);

    if (!rank) {
        double mx = *std::max_element(errs.begin(), errs.end());
        int th = omp_get_max_threads();
        std::printf("P=%d dims=%dx%dx%d threads=%d N=%d L=%g,%g,%g K=%d tau=%.3e "
               "time=%.6f init=%.6f step=%.6f err=%.6f comm=%.6f max_err=%.6e final_err=%.6e\n",
               P, dims[0], dims[1], dims[2], th, N, L[0], L[1], L[2], K, tau,
               tm[0], tm[1], tm[2], tm[3], tm[4], mx, errs[K]);
    }
    delete[] prev; delete[] cur; delete[] next;
    MPI_Finalize();
    return 0;
}
