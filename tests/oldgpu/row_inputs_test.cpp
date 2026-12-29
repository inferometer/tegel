// tests/oldgpu/row_inputs_test.cpp - the form of a dense model's written rows: rounded inputs only while no MLP lies in host
// memory, because the CPU has no rounded rows.
#include "oldgpu/row_inputs.hpp"

#include <cstdio>

using basalt::oldgpu::row_inputs;
using basalt::oldgpu::row_inputs_of;
using basalt::oldgpu::RowInputs;

static int failed = 0;
static void check(bool ok, const char* what) {
    if (!ok) std::printf("FAIL %s\n", what), ++failed;
}

int main() {
    for (const RowInputs asked : {RowInputs::Fp32, RowInputs::Int16, RowInputs::Int8}) {
        check(row_inputs(asked, true, 0) == asked, "every MLP on the card: the form asked for");
        for (const int hosted : {1, 2, 64}) check(row_inputs(asked, true, hosted) == RowInputs::Fp32, "an MLP in host memory: FP32 rows for every matrix");
        for (const int hosted : {0, 1}) check(row_inputs(asked, false, hosted) == RowInputs::Fp32, "a card without FP16 tensor cores: FP32 rows");
    }
    check(row_inputs_of("int16", RowInputs::Fp32) == RowInputs::Int16 && row_inputs_of("int8", RowInputs::Fp32) == RowInputs::Int8, "the flag's rounded forms");
    check(row_inputs_of("fp32", RowInputs::Int16) == RowInputs::Fp32, "fp32 is the way back from a model's own form");
    check(row_inputs_of("auto", RowInputs::Int16) == RowInputs::Int16 && row_inputs_of("", RowInputs::Fp32) == RowInputs::Fp32, "auto and no flag: the model's own form");
    std::printf(failed == 0 ? "ok\n" : "%d checks failed\n", failed);
    return failed == 0 ? 0 : 1;
}
