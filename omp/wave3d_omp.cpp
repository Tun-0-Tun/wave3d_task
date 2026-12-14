#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>

constexpr double PI = M_PI;

static const int KW[3] = {2, 1, 1};
static const double TPH = 2*PI;
static const int OFF[3] = {0, 1, 1};

static int nx, ny, nz;
static double h[3], at;
static std::vector<double> sx, sy, sz;
static double t_step, t_err, t_comm;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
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

static double err(const double *u, double t) {
    double tt = now();
    double cs = std::cos(at*t + TPH), m = 0;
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

static void periodic_x(double *u) {
    double tt = now();
#pragma omp parallel for schedule(static)
    for (int j = 1; j <= ny; j++)
        for (int k = 1; k <= nz; k++) {
            u[IDX(0,j,k)] = u[IDX(nx,j,k)];
            u[IDX(nx+1,j,k)] = u[IDX(1,j,k)];
        }
    t_comm += now() - tt;
}

int main(int argc, char **argv) {
    double ts = now();
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s N Lx Ly Lz [K=20]\n", argv[0]);
        return 1;
    }
    int N = atoi(argv[1]), K = argc > 5 ? atoi(argv[5]) : 20;
    double L[3] = {atof(argv[2]), atof(argv[3]), atof(argv[4])};
    if (N < 2 || K < 2) { std::fprintf(stderr, "bad arguments\n"); return 1; }

    double s = 0, a2 = 0;

    for (int d = 0; d < 3; d++) {
        h[d] = L[d]/N;
        s += 1/(h[d]*h[d]);
        a2 += (double)KW[d]*KW[d]/(L[d]*L[d]);
    }
    double tau = 0.9/std::sqrt(s);
    at = PI*std::sqrt(a2);

    int n[3] = {N, N-1, N-1};
    nx = n[0]; ny = n[1]; nz = n[2];

    std::vector<double> *f[3] = {&sx, &sy, &sz};
    for (int d = 0; d < 3; d++) {
        f[d]->assign(n[d]+2, 0.0);
        for (int i = 1; i <= n[d]; i++)
            (*f[d])[i] = std::sin(KW[d]*PI*((OFF[d]+i-1)*h[d])/L[d]);
    }

    size_t tot = (size_t)(nx+2)*(ny+2)*(nz+2);
    double *prev = new double[tot], *cur = new double[tot], *next = new double[tot];

// обнуляют те же нити, что потом считают (first touch)
#pragma omp parallel for schedule(static)
    for (size_t q = 0; q < tot; q++) prev[q] = cur[q] = next[q] = 0;

    std::vector<double> errs(K+1, 0.0);
    double t0 = now();
    double t_init = t0 - ts;

    double c0 = std::cos(TPH);
    double ti = now();
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= nx; i++)
        for (int j = 1; j <= ny; j++)
            for (int k = 1; k <= nz; k++)
                prev[IDX(i,j,k)] = sx[i]*sy[j]*sz[k]*c0;
    t_step += now() - ti;
    periodic_x(prev);

    step(cur, prev, prev, 1, 0, tau*tau/2);
    periodic_x(cur);
    errs[1] = err(cur, tau);

    for (int m = 1; m < K; m++) {
        step(next, cur, prev, 2, -1, tau*tau);
        periodic_x(next);
        errs[m+1] = err(next, (m+1)*tau);
        std::swap(prev, cur); std::swap(cur, next);
    }

    double tl = now() - t0;
    int th = omp_get_max_threads();
    std::printf("P=1 threads=%d N=%d L=%g,%g,%g K=%d tau=%.3e time=%.6f init=%.6f step=%.6f err=%.6f comm=%.6f max_err=%.6e final_err=%.6e\n",
                th, N, L[0], L[1], L[2], K, tau, tl, t_init, t_step, t_err, t_comm,
                *std::max_element(errs.begin(), errs.end()), errs[K]);
    delete[] prev; delete[] cur; delete[] next;
    return 0;
}
