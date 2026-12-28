#include "serve.hpp"
#include "doctor.hpp"
#include "help.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <system_error>

namespace basalt::program::cli {

bool read_server_args(int argc, char** argv, ServerArgs& out) {
    bool have_model = false;
    const std::string tag = std::string(BASALT_PROGRAM " ") + (argc >= 2 ? argv[1] : "serve");
    // the working directory changes before the server starts: the paths it reads must not depend on it
    auto path_arg = [&](const char* flag, const std::string& path) {
        std::string real;
        if (basalt::platform::absolute_path(path, real)) {
            out.args.insert(out.args.end(), {flag, real});
            return;
        }
        const bool model = std::strcmp(flag, "--model") == 0;
        out.problems.push_back("the path '" + path + "' (" + flag + ") cannot be made absolute: give the path of " +
                               (model ? "a .basalt model file" : "a basalt_config.json"));
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        // the `--config=FILE` and `--model=FILE` spellings take the same path handling as the two-word forms
        auto joined = [&](const char* flag) -> const char* {
            const size_t n = std::strlen(flag);
            return a.size() > n && a.compare(0, n, flag) == 0 && a[n] == '=' ? a.c_str() + n + 1 : nullptr;
        };
        const bool takes_value = a == "--python" || a == "--model" || a == "--config";
        if (takes_value && i + 1 >= argc) {
            basalt::log::error(tag.c_str(), "%s needs a value", a.c_str());
            return false;
        }
        if (const char* v = joined("--model")) { path_arg("--model", v); have_model = true; }
        else if (const char* v = joined("--config")) path_arg("--config", v);
        else if (a == "--python") out.python = value();
        else if (a == "--model") { path_arg("--model", value()); have_model = true; }
        else if (a == "--config") path_arg("--config", value());
        // only the first argument can be MODEL.basalt; a later bare word is the value of the option before it
        else if (i == 2 && !have_model && !a.empty() && a[0] != '-') { path_arg("--model", a); have_model = true; }
        else out.args.push_back(a);
    }
    return true;
}

// TEGEL-BEGIN: `tegel bench`, `tegel setup` and `tegel tune` start their modules in serve/ the way `tegel serve` starts the server. No
// checks here: the modules make them. The working directory changes, so the module is told where the command was given.
int module_subcommand(int argc, char** argv, const char* module) {
    const std::string tag = std::string(BASALT_PROGRAM " ") + argv[1];
    ServerArgs sa;
    if (!read_server_args(argc, argv, sa)) return 2;
    for (const std::string& p : sa.problems) basalt::log::error(tag.c_str(), "%s", p.c_str());
    if (!sa.problems.empty()) return 2;
    const std::string exe = basalt::platform::module_path(), root = basalt::platform::install_root();
    std::string here;
    if (exe.empty() || root.empty() || !basalt::platform::absolute_path(".", here)) {
        basalt::log::error(tag.c_str(), "cannot find this binary, the directory above it or the current directory");
        return 1;
    }
    if (sa.python.empty()) sa.python = basalt::platform::python_interpreter(root);
    if (basalt::platform::set_working_dir(root) != 0) {
        basalt::log::error(tag.c_str(), "cannot enter %s", root.c_str());
        return 1;
    }
    std::vector<std::string> args = {sa.python, "-m", module, "--engine-bin", exe, "--started-in", here};
    args.insert(args.end(), sa.args.begin(), sa.args.end());
    basalt::platform::exec_replacing(args);
    basalt::log::error(tag.c_str(), "cannot run %s: %s: run `uv sync` in %s, or name an interpreter with --python", sa.python.c_str(),
                       std::strerror(errno), root.c_str());
    return 1;
}

int click_subcommand(char* program) {
    std::string config = basalt::platform::install_root() + "/basalt_config.json";
    std::error_code ec;
    const bool configured = std::filesystem::exists(config, ec);
    std::vector<std::string> words = configured ? std::vector<std::string>{"serve", "--config", config, "--open"} : std::vector<std::string>{"setup", "--web"};
    std::vector<char*> argv = {program};
    for (std::string& w : words) argv.push_back(w.data());
    const int argc = static_cast<int>(argv.size());
    return configured ? serve_subcommand(argc, argv.data()) : module_subcommand(argc, argv.data(), "serve.setup_cli");
}
// TEGEL-END

/// `basalt serve --config FILE` or `basalt serve MODEL.basalt [--python PY] [server args...]`: runs the Python server
/// over this binary.  The server gets `--engine-bin` and the arguments with their model and config paths made absolute;
/// a MODEL.basalt argument stands for `--model MODEL.basalt`. The checks of `basalt doctor` run first, and a problem
/// stops it with their lines. Only returns on failure.
int serve_subcommand(int argc, char** argv) {
    if (argc <= 2) {
        basalt::log::error(BASALT_PROGRAM, "usage: " BASALT_PROGRAM " serve --config FILE | MODEL.basalt [--python PY] [server args...]");
        return 2;
    }
    ServerArgs sa;
    if (!read_server_args(argc, argv, sa)) return 2;
    const std::string exe = basalt::platform::module_path();
    if (exe.empty()) { basalt::log::error(BASALT_PROGRAM " serve", "cannot find this binary"); return 1; }
    const std::string src_dir = basalt::platform::install_root();
    if (src_dir.empty()) { basalt::log::error(BASALT_PROGRAM " serve", "cannot find the directory above this binary"); return 1; }
    if (sa.python.empty()) sa.python = basalt::platform::python_interpreter(src_dir);
    if (basalt::platform::set_working_dir(src_dir) != 0) {
        basalt::log::error(BASALT_PROGRAM " serve", "cannot enter %s", src_dir.c_str());
        return 1;
    }
    // a request for the server's help needs nothing of the machine
    bool help = false;
    for (const std::string& a : sa.args) help = help || a == "--help" || a == "-h";
    if (!help && !run_checks(BASALT_PROGRAM " serve", exe, src_dir, sa, /*quiet=*/true)) return 1;
    std::vector<std::string> args = {sa.python, "-m", "serve.server", "--engine-bin", exe};
    args.insert(args.end(), sa.args.begin(), sa.args.end());
    // Does not return when it works. Windows has no exec, so this process waits for the server and ends with the
    // server's exit code. Reaching the line below means the server never started, and errno says why.
    basalt::platform::exec_replacing(args);
    basalt::log::error(BASALT_PROGRAM " serve", "cannot run %s: %s", sa.python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace basalt::program::cli
