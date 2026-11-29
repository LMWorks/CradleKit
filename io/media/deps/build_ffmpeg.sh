#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds what io/media links: dav1d and a minimal FFmpeg (LGPL-2.1-or-later, no --enable-gpl) for one target, on this Mac,
# into a prefix outside the repository: $CRADLEKIT_DEPS/<target>/{include,lib,bin} (default
# /Volumes/Working/Git/nx/cradlekit-deps). Nothing here is committed: the products are binaries.
#
#   io/media/deps/build_ffmpeg.sh {darwin|win32|linux|ps5} [--codecs h264,hevc,vp9,av1,aac] [--containers mp4,webm,ivf,raw]
#                                 [--name NAME]
#
# The lists are a game's choice (io/media/README.md, "Per-game codecs"): only those decoders, their parsers and hardware
# paths, and those demuxers are configured (--disable-everything plus the list). Without them everything is built (the
# development superset) into $CRADLEKIT_DEPS/<target>; with --name into $CRADLEKIT_DEPS/<target>-<NAME>, e.g.
#   build_ffmpeg.sh win32 --codecs h264,aac --containers mp4 --name ragingloop
# The same lists go to tools/build.py --media.
#
# Sources (pinned; the tarballs are looked for in $CRADLEKIT_SRC, default the PS5 FFmpeg work's copies):
#   ffmpeg-9.0.2.tar.xz  sha256 8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e  https://ffmpeg.org/releases/
#   dav1d-1.5.1.tar.xz   sha256 401813f1f89fa8fd4295805aa5284d9aed9bc7fc1fdbe554af4292f64cbabe21  https://downloads.videolan.org/pub/videolan/dav1d/1.5.1/
#   libvpx-1.15.2.tar.xz sha256 81da35d1f1980e3b4c1a9ff0660a0fa9f894c414958e657cb4ba52e7af7c7151  (with vp9 only; looked for in
#       $VPX_SRC, default $CRADLEKIT_DEPS/src): `git archive --prefix=libvpx-1.15.2/ v1.15.2 | xz -6` of
#       https://chromium.googlesource.com/webm/libvpx at the tag v1.15.2 (d168454ecd099805c675d4a98c66f4891373302a)
#
# Per codec: h264, hevc, vp9: the decoder and parser (vp9 also builds libvpx's VP9 decoder, io/media's software VP9); av1: libdav1d (software) and FFmpeg's av1 front end (hardware
# only); aac: decoder and parser. Containers: mp4 = mov, webm = matroska, ivf, raw = the h264 / hevc / aac elementary
# demuxers of the chosen codecs. Per target the hardware paths of the chosen video codecs: darwin VideoToolbox; win32 Vulkan Video and D3D11VA; linux Vulkan Video (and VA-API when the sysroot has libva);
# ps5 none (the console's decoder is called by io/media itself). Static libraries, except win32: DLLs with import
# libraries, so the llvm-mingw game build links them as it links SDL3.dll (no libgcc mixing).
# Tools: Homebrew nasm, pkg-config, mingw-w64 (win32), llvm@21 + lld@21 (ps5), the hookshot-cross clang + sysroot
# (linux); meson from hookshot-cross/venv.
set -euo pipefail
target=${1:?usage: build_ffmpeg.sh darwin|win32|linux|ps5 [--codecs LIST] [--containers LIST] [--name NAME]}
shift
codecs=h264,hevc,vp9,av1,aac containers=mp4,webm,ivf,raw name=
while (($#)); do
    case $1 in
        --codecs) codecs=$2; shift 2 ;;
        --containers) containers=$2; shift 2 ;;
        --name) name=$2; shift 2 ;;
        *) echo "build_ffmpeg.sh: unknown option $1" >&2; exit 2 ;;
    esac
done
has() { [[ ",$1," == *",$2,"* ]]; }
for c in ${codecs//,/ }; do case $c in h264|hevc|vp9|av1|aac) ;; *) echo "build_ffmpeg.sh: unknown codec $c" >&2; exit 2 ;; esac; done
for c in ${containers//,/ }; do case $c in mp4|webm|ivf|raw) ;; *) echo "build_ffmpeg.sh: unknown container $c" >&2; exit 2 ;; esac; done
NX=/Volumes/Working/Git/nx
src_dir=${CRADLEKIT_SRC:-$NX/ps5/ffmpeg-ps5/src}
deps=${CRADLEKIT_DEPS:-$NX/cradlekit-deps}
prefix=$deps/$target${name:+-$name}
work=$deps/build-$target${name:+-$name}
jobs=${JOBS:-8}
export TMPDIR=${TMPDIR:-/Volumes/Working/tmp}
export PATH=$NX/hookshot-cross/venv/bin:/opt/homebrew/bin:$PATH
vk_inc=${VULKAN_INC:-/opt/homebrew/opt/vulkan-headers/include}
llvm=/opt/homebrew/opt/llvm@21/bin

check() { echo "$2  $1" | shasum -a 256 -c - >/dev/null || { echo "build_ffmpeg.sh: $1 does not match its pinned hash" >&2; exit 1; }; }
check "$src_dir/ffmpeg-9.0.2.tar.xz" 8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e
check "$src_dir/dav1d-1.5.1.tar.xz" 401813f1f89fa8fd4295805aa5284d9aed9bc7fc1fdbe554af4292f64cbabe21
rm -rf "$work" "$prefix"
mkdir -p "$work" "$prefix"
tar -xf "$src_dir/ffmpeg-9.0.2.tar.xz" -C "$work"
tar -xf "$src_dir/dav1d-1.5.1.tar.xz" -C "$work"

# ---- per-target compilers
cross=() ff_target=() ff_hw=() hw_api=() extra_cflags="-O2" extra_ldflags="" lib_kind=(--disable-shared --enable-static)
dav1d_lib=static
case $target in
darwin)
    ff_target=(--arch=arm64 --cc=clang)
    hw_api=(videotoolbox); ff_hw=(--enable-videotoolbox)
    ;;
win32)
    cat > "$work/cross.txt" <<EOF
[binaries]
c = 'x86_64-w64-mingw32-gcc'
ar = 'x86_64-w64-mingw32-ar'
strip = 'x86_64-w64-mingw32-strip'
windres = 'x86_64-w64-mingw32-windres'
nasm = '/opt/homebrew/bin/nasm'
[host_machine]
system = 'windows'
cpu_family = 'x86_64'
cpu = 'x86_64'
endian = 'little'
EOF
    cross=(--cross-file "$work/cross.txt")
    ff_target=(--enable-cross-compile --arch=x86_64 --target-os=mingw32 --cross-prefix=x86_64-w64-mingw32-)
    # (d3d11va2: the AV_PIX_FMT_D3D11 hwaccels that take a device context; d3d11va the older ad-hoc ones)
    hw_api=(d3d11va d3d11va2 vulkan); ff_hw=(--enable-d3d11va --enable-vulkan)
    extra_cflags="-O2 -I$vk_inc"
    # (libgcc and winpthread static inside the DLLs: the DLLs then need only the Windows system DLLs and the UCRT)
    extra_ldflags="-static"
    lib_kind=(--enable-shared --disable-static)
    ;;
linux)
    cc_l=$NX/hookshot-cross/emsdk/upstream/bin/clang
    sysroot=$NX/hookshot-cross/sysroot
    # (lld only when linking: meson's checks turn unused arguments into errors)
    cat > "$work/cc" <<EOF
#!/bin/sh
for a in "\$@"; do case \$a in -c|-E|-S) exec $cc_l --target=x86_64-unknown-linux-gnu --sysroot=$sysroot "\$@" ;; esac; done
exec $cc_l --target=x86_64-unknown-linux-gnu --sysroot=$sysroot -fuse-ld=lld "\$@"
EOF
    chmod +x "$work/cc"
    cat > "$work/cross.txt" <<EOF
[binaries]
c = '$work/cc'
ar = '$NX/hookshot-cross/emsdk/upstream/bin/llvm-ar'
strip = '$NX/hookshot-cross/emsdk/upstream/bin/llvm-strip'
nasm = '/opt/homebrew/bin/nasm'
[host_machine]
system = 'linux'
cpu_family = 'x86_64'
cpu = 'x86_64'
endian = 'little'
EOF
    cross=(--cross-file "$work/cross.txt")
    ff_target=(--enable-cross-compile --arch=x86_64 --target-os=linux --cc="$work/cc" --ld="$work/cc"
               --ar="$NX/hookshot-cross/emsdk/upstream/bin/llvm-ar" --ranlib="$NX/hookshot-cross/emsdk/upstream/bin/llvm-ranlib"
               --nm="$NX/hookshot-cross/emsdk/upstream/bin/llvm-nm" --strip="$NX/hookshot-cross/emsdk/upstream/bin/llvm-strip")
    hw_api=(vulkan); ff_hw=(--enable-vulkan)
    if [[ -f $sysroot/usr/include/va/va.h ]]; then
        hw_api+=(vaapi); ff_hw+=(--enable-vaapi)
    fi
    extra_cflags="-O2 -fPIC -I$vk_inc"
    ;;
ps5)
    # The console's compiler, as the PS5 FFmpeg work's ps5-cc.sh: x86_64-sie-ps5 against the payload SDK; configure's
    # link probes link the SDK's stubs only, so a function the console lacks shows up as missing
    sdk=$NX/ps5/sdk-ps5
    mkdir -p "$work/bin"
    printf '#!/bin/sh\nexec /opt/homebrew/opt/lld@21/bin/ld.lld "$@"\n' > "$work/bin/prospero-lld"
    chmod +x "$work/bin/prospero-lld"
    cat > "$work/cc" <<EOF
#!/usr/bin/env bash
set -euo pipefail
args=() link=true
for a in "\$@"; do
    case \$a in
        -c|-E|-S|-M|-MM|--version|-dumpversion) link=false; args+=("\$a") ;;
        -lm|-lpthread|-pthread|-ldl|-latomic) ;;
        *) args+=("\$a") ;;
    esac
done
if \$link; then
    args+=(-nostdlib -B $work/bin -Wl,-e,main -Wl,--no-undefined -Wl,--unresolved-symbols=report-all
           -L $sdk/target/lib -lSceLibcInternal -lkernel -lc)
fi
exec $llvm/clang --target=x86_64-sie-ps5 -isysroot $sdk -isystem $sdk/target/include \
    -fvisibility-nodllstorageclass=default -fno-stack-protector -fno-plt -femulated-tls -fdenormal-fp-math=ieee \
    -ffunction-sections -fdata-sections -march=znver2 "\${args[@]}"
EOF
    chmod +x "$work/cc"
    cat > "$work/cross.txt" <<EOF
[binaries]
c = '$work/cc'
ar = '$llvm/llvm-ar'
strip = '$llvm/llvm-strip'
nasm = '/opt/homebrew/bin/nasm'
[host_machine]
system = 'freebsd'
cpu_family = 'x86_64'
cpu = 'x86_64'
endian = 'little'
EOF
    cross=(--cross-file "$work/cross.txt")
    ff_target=(--enable-cross-compile --arch=x86_64 --target-os=freebsd --cc="$work/cc" --ld="$work/cc"
               --ar="$llvm/llvm-ar" --ranlib="$llvm/llvm-ranlib" --nm="$llvm/llvm-nm" --strip="$llvm/llvm-strip")
    ;;
*) echo "build_ffmpeg.sh: unknown target $target" >&2; exit 2 ;;
esac

# ---- the component lists
dec=() par=() dmx=() hwa=()
for c in ${codecs//,/ }; do
    case $c in
        av1) dec+=(av1 libdav1d) ;;
        *) dec+=("$c") ;;
    esac
    par+=("$c")
    if [[ $c != aac ]]; then for a in "${hw_api[@]}"; do hwa+=("${c}_$a"); done; fi
done
has "$containers" mp4 && dmx+=(mov)
has "$containers" webm && dmx+=(matroska)
has "$containers" ivf && dmx+=(ivf)
if has "$containers" raw; then
    for c in h264 hevc aac; do has "$codecs" $c && dmx+=("$c"); done
fi
join() { local IFS=,; echo "$*"; }
if ((${#hwa[@]} == 0)); then ff_hw=(); fi
ff_list=(--enable-decoder="$(join "${dec[@]}")" --enable-parser="$(join "${par[@]}")")
((${#dmx[@]})) && ff_list+=(--enable-demuxer="$(join "${dmx[@]}")") || ff_list+=(--disable-avformat)
((${#hwa[@]})) && ff_list+=(--enable-hwaccel="$(join "${hwa[@]}")")
has "$codecs" av1 && ff_list+=(--enable-libdav1d)

# ---- dav1d (AV1 only)
if has "$codecs" av1; then
meson setup "$work/dav1d-build" "$work/dav1d-1.5.1" "${cross[@]}" --prefix "$prefix" --libdir lib --buildtype release \
    --default-library $dav1d_lib -Denable_tools=false -Denable_tests=false -Denable_examples=false -Dlogging=false
ninja -C "$work/dav1d-build" install
fi

# ---- libvpx (vp9 only): the VP9 decoder alone, static, x86 SIMD through nasm (AVX2 at most on the PS5: Zen 2)
if has "$codecs" vp9; then
    vpx_src=${VPX_SRC:-$deps/src}/libvpx-1.15.2.tar.xz
    check "$vpx_src" 81da35d1f1980e3b4c1a9ff0660a0fa9f894c414958e657cb4ba52e7af7c7151
    tar -xf "$vpx_src" -C "$work"
    vpx_env=() vpx_target=
    case $target in
        darwin) vpx_target=arm64-darwin23-gcc; vpx_env=(CROSS=) ;;
        win32)
            # (clang with the MinGW-w64 sysroot, as tools/build.py builds HOS for Windows)
            vpx_target=x86_64-win64-gcc
            vcc="/opt/homebrew/opt/llvm/bin/clang --target=x86_64-w64-mingw32 --sysroot=/opt/homebrew/opt/mingw-w64/toolchain-x86_64"
            vpx_env=(CC="$vcc" CXX=false LD="$vcc" AR=/opt/homebrew/opt/llvm/bin/llvm-ar NM=/opt/homebrew/opt/llvm/bin/llvm-nm
                     STRIP=/opt/homebrew/opt/llvm/bin/llvm-strip CROSS=) ;;
        linux)
            vpx_target=x86_64-linux-gcc
            mkdir -p "$work/tools"
            ln -sf "$llvm/llvm-readelf" "$work/tools/readelf"   # (configure checks nasm's ELF output with readelf)
            vpx_env=(PATH="$work/tools:$PATH" CC="$work/cc" CXX=false LD="$work/cc" AR="$NX/hookshot-cross/emsdk/upstream/bin/llvm-ar"
                     NM="$NX/hookshot-cross/emsdk/upstream/bin/llvm-nm" STRIP="$NX/hookshot-cross/emsdk/upstream/bin/llvm-strip" CROSS=) ;;
        ps5)
            vpx_target=x86_64-linux-gcc
            mkdir -p "$work/tools"
            ln -sf "$llvm/llvm-readelf" "$work/tools/readelf"   # (configure checks nasm's ELF output with readelf)
            vpx_env=(PATH="$work/tools:$PATH" CC="$work/cc" CXX=false LD="$work/cc" AR="$llvm/llvm-ar" NM="$llvm/llvm-nm"
                     STRIP="$llvm/llvm-strip" CROSS=) ;;
    esac
    vpx_flags=(--target=$vpx_target --prefix="$prefix" --libdir="$prefix/lib"
               --disable-vp8 --disable-vp9-encoder --enable-vp9-decoder --disable-examples --disable-tools --disable-docs
               --disable-unit-tests --disable-install-bins --disable-install-srcs --enable-static --disable-shared --enable-pic
               --enable-multithread --disable-webm-io --disable-libyuv --disable-debug --extra-cflags=-DNDEBUG)
    [[ $target != darwin ]] && vpx_flags+=(--as=nasm)
    [[ $target == ps5 ]] && vpx_flags+=(--disable-runtime-cpu-detect --disable-avx512)
    mkdir -p "$work/vpx-build"
    [[ $target != darwin ]] && vpx_env+=(AS=nasm)
    (cd "$work/vpx-build" && env "${vpx_env[@]}" "$work/libvpx-1.15.2/configure" "${vpx_flags[@]}")
    make -C "$work/vpx-build" -j"$jobs"
    make -C "$work/vpx-build" install
    printf '%q ' "${vpx_flags[@]}" > "$prefix/libvpx-configure.txt"; echo >> "$prefix/libvpx-configure.txt"
    cp "$work/libvpx-1.15.2/LICENSE" "$prefix/LIBVPX-LICENSE.txt"
    cp "$work/libvpx-1.15.2/PATENTS" "$prefix/LIBVPX-PATENTS.txt"
fi

# ---- FFmpeg
mkdir -p "$work/ffmpeg-build"
cd "$work/ffmpeg-build"
configure=("$work/ffmpeg-9.0.2/configure" --prefix="$prefix" "${ff_target[@]}"
    --x86asmexe=/opt/homebrew/bin/nasm --pkg-config=pkg-config --pkg-config-flags=--static
    --disable-autodetect --disable-everything --disable-programs --disable-doc --disable-network
    --disable-avdevice --disable-avfilter --disable-swscale --disable-swresample
    --enable-pthreads
    "${ff_list[@]}" "${ff_hw[@]}" "${lib_kind[@]}"
    --extra-cflags="$extra_cflags" --extra-ldflags="$extra_ldflags")
if [[ $target == win32 ]]; then
    configure=("${configure[@]/--enable-pthreads/--enable-w32threads}")
fi
printf '%q ' "${configure[@]}" > "$prefix/ffmpeg-configure.txt"; echo >> "$prefix/ffmpeg-configure.txt"
PKG_CONFIG_LIBDIR="$prefix/lib/pkgconfig:$prefix/libdata/pkgconfig" PKG_CONFIG_PATH= "${configure[@]}"
if has "$codecs" av1; then
    grep -q '^#define CONFIG_LIBDAV1D_DECODER 1' config_components.h || { echo "build_ffmpeg.sh: no libdav1d decoder" >&2; exit 1; }
fi
make -j"$jobs"
make install
grep -E '^#define CONFIG_[A-Z0-9_]+_(HWACCEL|DECODER|DEMUXER) 1' config_components.h | sed 's/#define CONFIG_//; s/ 1$//' \
    > "$prefix/ffmpeg-components.txt"
cp "$work/ffmpeg-9.0.2/COPYING.LGPLv2.1" "$prefix/FFMPEG-LICENSE.txt"
has "$codecs" av1 && cp "$work/dav1d-1.5.1/COPYING" "$prefix/DAV1D-LICENSE.txt"
printf 'codecs=%s\ncontainers=%s\n' "$codecs" "$containers" > "$prefix/media-list.txt"
rm -rf "$work"
echo "build_ffmpeg.sh: $prefix"
ls -la "$prefix/lib" "$prefix/bin" 2>/dev/null || true
