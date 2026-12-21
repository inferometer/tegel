// tests/backend/backend_suite_main.cpp - host test suite for the backend core boundary (fake backend, caps, plan,
// form resolution, capture policy, mixed-arch helpers, extensions). Run via tests/backend/run_host_tests.sh.
#include "../common/suite_main.hpp"

int run_backend_registry_test();
int run_backend_caps_test();
int run_backend_plan_test();
int run_backend_ext_test();

int main(int argc, char** argv) {
    return basalt::test::run_suite("backend_core", {
        {"registry", run_backend_registry_test},
        {"caps", run_backend_caps_test},
        {"plan", run_backend_plan_test},
        {"ext", run_backend_ext_test},
    }, argc, argv);
}
