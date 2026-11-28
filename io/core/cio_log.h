// SPDX-License-Identifier: GPL-3.0-or-later
// The log and fatal hooks for the library's C files (carried-over code). Internal.
#pragma once
// The carried-over C keeps its compact style (several statements on a line), and the PS5 SDK's isfinite warns.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#endif
#if defined(__clang__) && defined(__PROSPERO__)
#pragma clang diagnostic ignored "-Wunreachable-code-generic-assoc"
#endif
#ifdef __cplusplus
extern "C" {
#endif
void cio_log_c(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void cio_fatal_c(const char *fmt, ...) __attribute__((format(printf, 1, 2), noreturn));
#ifdef __cplusplus
}
#endif
