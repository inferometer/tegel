// tests/common/gpu_test_run.cpp - runs a GPU test for ctest and tells a card that lacks a feature from a failure.
//
//     gpu_test_run PROGRAM [ARGS...]
//
// The test's output passes through and its exit code is kept, with one exception: a test that failed at a kernel the
// card cannot run (the build holds no code for the card, or the kernel is refused in a build for older cards) and that
// reported no other failure leaves with 77, which ctest counts as skipped.
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <string>

#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

struct Verdict {
    bool failed = false;   // a check failed for another reason than a missing kernel
    std::string missing;   // the first line that names a missing kernel

    void line(const std::string& s) {
        for (const char* what : {"no kernel image is available for execution on the device", "is unavailable in an old-GPU build"})
            if (s.find(what) != std::string::npos) {
                if (missing.empty()) missing = s;
                return;
            }
        for (const char* what : {"FAIL", "MISMATCH", "DIFFER", "WRONG"})
            if (s.find(what) != std::string::npos) failed = true;
    }
};

}  // namespace

int main(int argc, char** argv) {
    int p[2];
    if (argc < 2 || pipe(p) != 0) {
        std::fprintf(stderr, "usage: gpu_test_run PROGRAM [ARGS...]\n");
        return 2;
    }
    const pid_t child = fork();
    if (child == 0) {
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        dup2(p[1], 1);
        dup2(p[1], 2);
        close(p[0]);
        close(p[1]);
        execvp(argv[1], argv + 1);
        std::fprintf(stderr, "gpu_test_run: %s: %s\n", argv[1], std::strerror(errno));
        _exit(127);
    }
    close(p[1]);
    Verdict v;
    std::string rest;
    char buf[1 << 16];
    for (;;) {
        const ssize_t n = read(p[0], buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        std::fwrite(buf, 1, (size_t) n, stdout);
        std::fflush(stdout);
        rest.append(buf, (size_t) n);
        size_t from = 0;
        for (size_t at; (at = rest.find('\n', from)) != std::string::npos; from = at + 1) v.line(rest.substr(from, at - from));
        rest.erase(0, from);
    }
    v.line(rest);
    int status = 0;
    if (child < 0 || waitpid(child, &status, 0) != child) return 1;
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    if (code == 0 || v.failed || v.missing.empty()) return code;
    std::printf("SKIP: this card cannot run a kernel of the test: %s\n", v.missing.c_str());
    return 77;
}
