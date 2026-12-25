/// How the C functions report what went wrong.
#pragma once

#include <exception>
#include <string>

namespace vsm {

/// The message of this thread's last failure.
extern thread_local std::string last_error;

/// Run `action`; 0, or -1 where it throws, its message in `last_error`.
template <typename Action>
int guarded(Action &&action) {
    try {
        action();
        return 0;
    } catch (const std::exception &error) {
        last_error = error.what();
        return -1;
    }
}

} // namespace vsm
