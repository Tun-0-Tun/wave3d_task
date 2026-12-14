# Волновое уравнение в 3D

Задание по курсу «Суперкомпьютерное моделирование и технологии», вариант 5.

Задача сделана по этапам, каждый в своей папке:

| Папка | Этап |
|---|---|
| `seq` | последовательная программа |
| `omp` | OpenMP |
| `mpi` | MPI |
| `hyb` | MPI + OpenMP |
| `cuda` | MPI + CUDA |

## Сборка и запуск

В каждой папке `make`. Для `mpi`, `hyb` и `cuda` нужен MPI, для `cuda` еще `nvcc`. На Polus перед сборкой

    source /polusfs/setenv/setup.OpenMPI

В `cuda` можно указать карту и хост-компилятор: `make ARCH=sm_60 HOST_COMP=mpicc`.

Запуск: `N Lx Ly Lz [K]`, где N число ячеек по каждой оси, K число шагов по времени (по умолчанию 20).

    ./wave3d_seq 64 1 1 1 20
    OMP_NUM_THREADS=4 ./wave3d_omp 64 1 1 1 20
    mpirun -np 4 ./wave3d_mpi 64 1 1 1 20
    OMP_NUM_THREADS=4 mpirun -np 2 --bind-to none ./wave3d_mpi_omp 64 1 1 1 20
    mpirun -np 2 ./wave3d_mpi_cuda 64 1 1 1 20

На Polus программы запускаются через очередь, например на двух картах

    bsub -q normal -n 2 -R "span[ptile=2]" -gpu "num=2" -W 00:05 -o out.%J.txt \
      "source /polusfs/setenv/setup.OpenMPI; mpirun -np 2 ./wave3d_mpi_cuda 256 1 1 1 20"

Программа печатает одну строку. В ней общее время `time`, времена по частям (`init`, `step`, `err`, `comm`; у cuda вместо `comm` отдельно `copy` и `mpi`) и погрешности `max_err`, `final_err`.

Проверка: `max_err` при K=20 и L=1 равен 1.643044e-04 при N=64, 1.265872e-05 при N=128, 8.313812e-07 при N=256, 5.260127e-08 при N=512.
