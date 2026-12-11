// The XLA handler of the TOV kernel on the CPU: the stars of all EOSs of a call are spread over OpenMP threads.
#include <cstdint>

#include "tov_core.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

ffi::Error TovFamilyCpu(ffi::Buffer<ffi::F64> tables, ffi::Buffer<ffi::F64> pcs, double rtol, double atol,
                        ffi::ResultBuffer<ffi::F64> M, ffi::ResultBuffer<ffi::F64> R,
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
  const double* tab = tables.typed_data();
  const double* pc = pcs.typed_data();
  double* m_out = M->typed_data();
  double* r_out = R->typed_data();
  double* k_out = k2->typed_data();
  int32_t* s_out = steps->typed_data();
  const int64_t total = n_eos * ndat;

#pragma omp parallel for schedule(dynamic, 16)
  for (int64_t i = 0; i < total; ++i) {
    const int64_t e = i / ndat;
    const double* base = tab + e * 5 * n;
    jtov::Table<double> t{base, base + n, base + 2 * n, base + 3 * n, base + 4 * n, static_cast<int>(n)};
    int s = 0;
    jtov::solve_star<double>(pc[i], t, rtol, atol, m_out + i, r_out + i, k_out + i, &s);
    s_out[i] = s;
  }
  return ffi::Error::Success();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(JesterTovFamilyCpu, TovFamilyCpu,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Arg<ffi::Buffer<ffi::F64>>()
                                  .Attr<double>("rtol")
                                  .Attr<double>("atol")
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::F64>>()
                                  .Ret<ffi::Buffer<ffi::S32>>());
