// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "platform.h"

// Exclusive mutex operations for PS5 fault callbacks.
void ps5_fault_mutex_lock(PlatMutex *m);
void ps5_fault_mutex_unlock(PlatMutex *m);
