// src/oldgpu/dense_rows.cpp - see dense_rows.hpp.
#include "oldgpu/dense_rows.hpp"

#include "backend/common/lowbit_geometry.hpp"
#include "oldgpu/dense.hpp"

namespace basalt::oldgpu {

uint64_t rows_bytes(int type, int64_t n_in) {
    int elems = 0, bytes = 0;
    if (n_in <= 0 || n_in % 256 != 0 || !backend::lowbit::geometry(static_cast<backend::QuantFormat>(type), elems, bytes) || elems == 1) return 0;
    return static_cast<uint64_t>(n_in / elems * bytes);
}

bool rows_run(cudaStream_t s, const Matrix& m, const float* x, float* out, int64_t ld_out, int rows, std::string& err) {
    if (rows <= 0) return true;
    if (rows_bytes(m.type, m.n_in) == 0 || reinterpret_cast<uintptr_t>(m.w) % 16 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0)
        return err = "a dense product of type " + std::to_string(m.type) + " over " + std::to_string(m.n_in) + " columns, or misaligned", false;
    for (const RowsLaunch launch : {rows_launch_k, rows_launch_iq})
        if (launch(s, m, x, out, ld_out, rows)) {
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) err = std::string("a dense product: ") + cudaGetErrorString(e);
            return e == cudaSuccess;
        }
    return err = "no kernel for dense matrices of type " + std::to_string(m.type), false;
}

}  // namespace basalt::oldgpu
