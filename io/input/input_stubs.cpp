// SPDX-License-Identifier: GPL-3.0-or-later
// The console back end where there is no console (input_dev.h): it never starts.
#include "core/cio_internal.h"
#include "input/input_dev.h"

#ifndef __PROSPERO__
namespace cio::input {
static int no_ps5(const CioInputConfig *) { return 0; }
const Backend backend_ps5 = {"ps5", no_ps5, NULL, NULL, NULL};
}  // namespace cio::input
#endif
