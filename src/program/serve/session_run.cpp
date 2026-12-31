// src/program/serve/session_run.cpp - the server's start for a model that offers only a ModelSession, in a file of its own: a
// test with a run_session() of its own (tests/program/leaving_chat_test.cpp) stands where the server is.
#include "session_runtime.hpp"
#include "basalt/core/progress.hpp"

namespace basalt::program::serve {

int run_session(CommonOptions& o, basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter,
                basalt::model::Started& started) {
    basalt::core::progress_at("starting the session");
    std::string err;
    SessionRuntime runtime(o, file, err, started);
    const basalt::core::GpuLeftRunningExit left_running;
    runtime.pre_ = adapter.pretokenizer();
    runtime.pres_ = adapter.pretokenizers();
    return runtime.execute();
}

}  // namespace basalt::program::serve
