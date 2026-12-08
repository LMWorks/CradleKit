// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

// Returns 1 once disabled, or 0 if the write journal is busy.
int plat_mirror_try_disable(void);
