#pragma once

#include <cstdlib>
#include <optional>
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

// The value of an optional that the test expects to hold one; a failed check and a default
// value where it is empty.
template<typename T>
T checked_value(std::optional<T> const& value) {
    CHECK(value.has_value());
    return value.value_or(T{});
}

inline int check_result() {
    return check_failures() == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
