// src/program/generate.cpp - the generate driver: it composes the components into a token.
//
//     embed_row(token)  ->  48 captured layer graphs (the CPU expert pool behind the doorbell)  ->
//     lm_head(R)        ->  sample        ->  embed_row(next)  ->  ...
//
// There is no tokenizer here: the prompt arrives as ids via `--tokens`, so a logit comparison against a reference runs
// on the same ids on both sides.

#include "basalt/core/start_refusal.hpp"
#include "basalt/platform/system.hpp"
#include "generate/run.hpp"

int main(int argc, char** argv) {
    basalt::platform::ensure_thread_stack_covers_tls();   // before the first thread starts
    return basalt::core::start_exit_code(basalt::program::generate::run(argc, argv));
}
