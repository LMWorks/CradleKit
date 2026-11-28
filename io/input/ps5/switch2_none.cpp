// SPDX-License-Identifier: GPL-3.0-or-later
// No Bluetooth LE transport for Switch 2 controllers on this system (macOS: CoreBluetooth is Objective-C and not
// ported; PS5: no such transport). The setting only logs; over USB SDL drives the controllers on macOS.
#include "core/cio_internal.h"
#include "input/switch2.h"

extern "C" void switch2_transport_start(int level) {
    if (level) cio::log("input: Switch 2 controllers over Bluetooth are not available on this system");
}
