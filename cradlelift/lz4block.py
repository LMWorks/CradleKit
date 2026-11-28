# SPDX-License-Identifier: GPL-3.0-or-later
"""LZ4 block decompression: the `lz4` package when it is installed, else this module's own decoder.

Why: NSO segments are LZ4 blocks. The `lz4` package is a C extension the lifter would otherwise need installed; the
fallback keeps the lifter runnable with the standard library and numpy alone (it decodes DKB's 22 MB main in seconds,
once per process).
"""
try:
    from lz4.block import decompress as _c_decompress
except ImportError:   # pragma: no cover - depends on the machine
    _c_decompress = None


def decompress(src, uncompressed_size):
    if _c_decompress is not None:
        return _c_decompress(src, uncompressed_size=uncompressed_size)
    return _decompress(bytes(src), uncompressed_size)


def _decompress(src, size):
    """The LZ4 block format: sequences of a token (literal length, match length), literals, a 2-byte offset."""
    out = bytearray()
    i, n = 0, len(src)
    while i < n:
        token = src[i]
        i += 1
        lit = token >> 4
        if lit == 15:
            while True:
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        out += src[i:i + lit]
        i += lit
        if i >= n:
            break
        off = src[i] | src[i + 1] << 8
        i += 2
        ml = token & 15
        if ml == 15:
            while True:
                b = src[i]
                i += 1
                ml += b
                if b != 255:
                    break
        ml += 4
        if off == 0 or off > len(out):
            raise ValueError('lz4: bad match offset')
        start = len(out) - off
        if off >= ml:
            out += out[start:start + ml]
        else:   # overlapping: the match repeats the last off bytes
            seg = out[start:]
            out += (seg * (ml // off + 1))[:ml]
    if len(out) != size:
        raise ValueError(f'lz4: {len(out)} bytes decoded, {size} expected')
    return bytes(out)
