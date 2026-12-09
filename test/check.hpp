#pragma once

#include <cstdlib>
#include <print>

// Minimal check macro; no test-framework dependency.
inline int& check_failures() {
    static int failures = 0;
    return failures;
}

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::println(stderr, "{}:{}: CHECK failed: {}", __FILE__, __LINE__, #cond);            \
            ++check_failures();                                                                    \
        }                                                                                          \
    } while (false)

inline int check_result() {
    return check_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
