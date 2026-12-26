#include "help.hpp"

#include "basalt/log.hpp"

// TEGEL-BEGIN: what each profile's `basalt doctor` asks of the machine
#if defined(BASALT_TEGEL_PROFILE_LEGACY)
#define BASALT_NEEDS "the NVIDIA driver (535 or newer), a GTX 10 to RTX 30 card or Tesla P100"
#elif defined(BASALT_TEGEL_PROFILE_MODERN)
#define BASALT_NEEDS "the NVIDIA driver (580 or newer), a GTX 16, RTX 20 or RTX 30 card"
#else
#define BASALT_NEEDS "the NVIDIA driver (CUDA 13), a Blackwell GPU, cuBLAS"
#endif
// TEGEL-END

namespace basalt::program::cli {

void usage() {
    basalt::log::raw_text(BASALT_PROGRAM " serve --config FILE [--python PY] [server args...]\n"
                 BASALT_PROGRAM " serve MODEL.basalt [--python PY] [server args...]\n"
                 "    runs the Python server (serve/) over this binary: the server reads its options and the engine flags\n"
                 "    from the config file and the command line (the model is the config's or MODEL.basalt, which stands\n"
                 "    for --model); --python defaults to .venv/bin/python in the source tree, else python3 (on Windows\n"
                 "    .venv/Scripts/python.exe, else python); the other arguments go to the server.  It runs in the source\n"
                 "    tree; --model and --config paths are made absolute.  It runs the checks of " BASALT_PROGRAM " doctor first and\n"
                 "    stops with their lines when one fails.\n"
                 BASALT_PROGRAM " doctor [--config FILE | MODEL.basalt] [--python PY] [--json] [--models-dir DIR] [server args...]\n"
                 "    checks what serving needs, one line each: " BASALT_NEEDS ", the\n"
                 "    Python environment against uv.lock, the model files the settings name and the server's port. A\n"
                 "    problem is one error line with its fix; the exit code is 1 when there is one, else 0.  --json writes one\n"
                 "    JSON object to standard output instead (docs/configuration/doctor-json.md); --models-dir names the\n"
                 "    folder whose free disk space it reports when no model file is named\n"
                 // TEGEL-BEGIN
                 BASALT_PROGRAM " bench MODEL.basalt | --config FILE | --endpoint URL [--profile quick|standard|full] [server args...]\n"
                 "    measures this machine with the Inferometer benchmark (docs/community.md): starts a server, runs the\n"
                 "    inferometer client against it and stops it; --endpoint measures one that runs already.  Then it\n"
                 "    asks whether to upload the result (--no-upload: no question); " BASALT_PROGRAM " bench --help lists the options\n"
                 // TEGEL-END
                 BASALT_PROGRAM " --version\n"
                 "    prints the engine version\n"
                 BASALT_PROGRAM " config check FILE [--json] [--python PY]\n"
                 "    reads a --config file as the server does, without starting it, and names every setting the server\n"
                 "    would refuse (an unknown key, a value that is not valid, an engine flag the binary lacks).  The exit\n"
                 "    code is 0 when the file is fine and 1 when it has errors; --json writes them as one JSON object\n"
                 BASALT_PROGRAM " --model FILE.basalt --tokens \"1,2,3\" [options]\n"
                 "\n"
#include "flag_help.inc"
    );
}

}  // namespace basalt::program::cli
