#pragma once

// Compile with -Dcpp_args=-DNYAV2_TRACE and set NYAV2_TRACE_FILE for one encode.
// No clocks, buffers or environment checks in a normal build.
#ifdef NYAV2_TRACE
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <vector>

namespace nyav2::worker_trace {

struct Event {
    int64_t time;
    char const* kind;
    int64_t picture;
    int64_t stage;
    int64_t row;
    int64_t col;
};

inline thread_local std::vector<Event> events;
inline thread_local int worker = -1;

inline void record(
    char const* kind,
    int64_t picture = -1,
    int64_t stage = -1,
    int64_t row = -1,
    int64_t col = -1
) {
    auto const now = std::chrono::steady_clock::now().time_since_epoch();
    events.push_back(
        {std::chrono::duration_cast<std::chrono::nanoseconds>(now).count(),
         kind,
         picture,
         stage,
         row,
         col}
    );
}

// One buffer per thread, written at shutdown. For short traces only.
inline void flush() {
    if (auto const* path = std::getenv("NYAV2_TRACE_FILE")) {
        static std::mutex mutex;
        std::scoped_lock const lock(mutex);
        static std::ofstream output(path);
        for (auto const& e : events) {
            output << e.time << ' ' << worker << ' ' << e.kind << ' ' << e.picture << ' ' << e.stage
                   << ' ' << e.row << ' ' << e.col << '\n';
        }
        output.flush();
    }
    events.clear();
}

} // namespace nyav2::worker_trace

#define NY_TRACE(...) ::nyav2::worker_trace::record(__VA_ARGS__)
#else
#define NY_TRACE(...) static_cast<void>(0)
#endif
