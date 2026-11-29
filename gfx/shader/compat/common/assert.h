// Rexcomp replacement for suyu's common/assert.h: same macros; a failed assertion carries on, as suyu's soft asserts do in
// release builds, and is noted (below).
#pragma once
#include <cstdio>
#include <stdexcept>
#include <string>
namespace Common {
// (cradlekit) A failed assertion is noted for the translation running on this thread (gfx/shader/cg_shader.cpp reads
// and clears it: a stage whose translation failed one is not reported translated) instead of printed.
inline thread_local const char* assert_file = nullptr;
inline thread_local int assert_line = 0;
inline thread_local const char* assert_what = nullptr;
inline void AssertFail(const char* file, int line, const char* what) {
    if (!assert_file) assert_file = file, assert_line = line, assert_what = what;
}
[[noreturn]] inline void Unreachable(const char* file, int line) {
    throw std::logic_error(std::string("unreachable code reached at ") + file + ":" + std::to_string(line));
}
} // namespace Common
#define ASSERT_MSG(_a_, ...)                                                                       \
    do {                                                                                           \
        if (!(_a_)) [[unlikely]] {                                                                 \
            ::Common::AssertFail(__FILE__, __LINE__, #_a_);                                        \
        }                                                                                          \
    } while (0)
#define ASSERT(_a_) ASSERT_MSG(_a_, "")
#define UNREACHABLE_MSG(...) ::Common::Unreachable(__FILE__, __LINE__)
#define UNREACHABLE() UNREACHABLE_MSG("")
#define DEBUG_ASSERT(_a_) ((void)0)
#define DEBUG_ASSERT_MSG(_a_, ...) ((void)0)
#define UNIMPLEMENTED() ASSERT(false && "Unimplemented!")
#define UNIMPLEMENTED_MSG(...) ASSERT_MSG(false, __VA_ARGS__)
#define UNIMPLEMENTED_IF(cond) ASSERT((!(cond)) && "Unimplemented!")
#define UNIMPLEMENTED_IF_MSG(cond, ...) ASSERT_MSG(!(cond), __VA_ARGS__)
#define ASSERT_OR_EXECUTE(_a_, _b_)                                                                \
    do {                                                                                           \
        ASSERT(_a_);                                                                               \
        if (!(_a_)) [[unlikely]] {                                                                 \
            _b_                                                                                    \
        }                                                                                          \
    } while (0)
#define ASSERT_OR_EXECUTE_MSG(_a_, _b_, ...) ASSERT_OR_EXECUTE(_a_, _b_)
