// Cache file helpers. Kept apart from platform.h, whose contents are part of the lift stamp.
#pragma once
#include "platform.h"

#ifdef __cplusplus
extern "C" {
#endif

// Scoped writable mapping of a file already sized to n. NULL on failure or when unsupported.
void *plat_file_map_write(PlatFile *f, size_t n);
void plat_file_unmap_write(void *data, size_t n);

// Sweep the temporary files of all atomic writes in one cache directory.
int plat_file_atomic_cleanup_dir(const char *dir);

#ifdef __cplusplus
}
#endif
