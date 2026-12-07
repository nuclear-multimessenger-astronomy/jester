// The XLA handler of the TOV kernel on the GPU: a block per EOS, whose tables are read once into shared memory,
// and a thread per star of that EOS. The stars of an EOS read the same nodes, so the interpolations of the right-hand
// side are served from shared memory, and every thread stops at its own last step (no star waits for the slowest of
// a batch, as in a vmapped while loop).
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "tov_core.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kSharedLimit = 48 * 1024;   // bytes of shared memory available to a block without opting in

template <bool kShared>
__global__ void tov_family_kernel(const double* __restrict__ tables, const double* __restrict__ pcs, int n, int ndat,
                                  double rtol, double atol, double* M, double* R, double* k2, int32_t* steps) {
  extern __shared__ double shared[];
  const int64_t e = blockIdx.x;
  const double* base = tables + e * 5 * static_cast<int64_t>(n);
  if (kShared) {
    for (int i = threadIdx.x; i < 5 * n; i += blockDim.x) shared[i] = base[i];
    __syncthreads();
    base = shared;
  }
  jtov::Table<double> t{base, base + n, base + 2 * n, base + 3 * n, base + 4 * n, n};
  for (int s = threadIdx.x; s < ndat; s += blockDim.x) {
    const int64_t i = e * ndat + s;
    int count = 0;
    jtov::solve_star<double>(pcs[i], t, rtol, atol, M + i, R + i, k2 + i, &count);
    steps[i] = count;
  }
}

ffi::Error TovFamilyGpu(cudaStream_t stream, ffi::Buffer<ffi::F64> tables, ffi::Buffer<ffi::F64> pcs, double rtol,
                        double atol, ffi::ResultBuffer<ffi::F64> M, ffi::ResultBuffer<ffi::F64> R,
                        ffi::ResultBuffer<ffi::F64> k2, ffi::ResultBuffer<ffi::S32> steps) {
  auto tdims = tables.dimensions();
  auto pdims = pcs.dimensions();
  if (tdims.size() < 2 || pdims.size() < 1) {
    return ffi::Error::InvalidArgument("tov_family: tables must be (..., 5, n) and pcs (..., ndat)");
  }
  const int64_t n = tdims[tdims.size() - 1];
  const int64_t ndat = pdims[pdims.size() - 1];
  if (tdims[tdims.size() - 2] != 5) {
    return ffi::Error::InvalidArgument("tov_family: the tables must have 5 rows");
  }
  const int64_t n_eos = ndat > 0 ? pcs.element_count() / ndat : 0;
  if (tables.element_count() != n_eos * 5 * n) {
    return ffi::Error::InvalidArgument("tov_family: tables and pcs have different batch shapes");
  }
  if (n_eos == 0) return ffi::Error::Success();

  int threads = static_cast<int>(((ndat + 31) / 32) * 32);
  threads = threads > 256 ? 256 : threads;
  const size_t shared_bytes = static_cast<size_t>(5 * n) * sizeof(double);
  const dim3 grid(static_cast<unsigned>(n_eos));
  if (shared_bytes <= static_cast<size_t>(kSharedLimit)) {
    tov_family_kernel<true><<<grid, threads, shared_bytes, stream>>>(
        tables.typed_data(), pcs.typed_data(), static_cast<int>(n), static_cast<int>(ndat), rtol, atol,
        M->typed_data(), R->typed_data(), k2->typed_data(), steps->typed_data());
  } else {
    tov_family_kernel<false><<<grid, threads, 0, stream>>>(
        tables.typed_data(), pcs.typed_data(), static_cast<int>(n), static_cast<int>(ndat), rtol, atol,
        M->typed_data(), R->typed_data(), k2->typed_data(), steps->typed_data());
  }
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("tov_family kernel launch failed: ") + cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(JesterTovFamilyGpu, TovFamilyGpu,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Attr<double>("rtol")
                                  .Attr<double>("atol")
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>());
