// SPDX-License-Identifier: GPL-3.0-or-later
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
static uint64_t data[4];
static unsigned seen;
void masked(void *);
void plat_mark_host_write(void *p, uint64_t n) {
    if (!n) return;
    if (n != 8 || (p != data + 1 && p != data + 3)) abort();
    unsigned i = (unsigned)((uint64_t *)p - data);
    if (data[i] != i + 1) abort();
    seen |= 1u << i;
}
int main(void) {
    masked(data);
    if (seen != 10 || data[0] || data[2]) return 1;
    puts("masked stores: active lanes 1 and 3 published after write");
}
