#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
kit=$(cd -- "$here/../.." && pwd)
cd "$kit"
out=${1:-$kit/build/ps5/import-probe}
mkdir -p "$out"
out=$(cd -- "$out" && pwd -P)
work=$out/link
mkdir -p "$work/obj" "$work/stubs" "$out/title"
nx=/Volumes/Working/Git/nx
sdk=${PS5_SDK:-$nx/ps5/sdk-ps5}
vk=${PS5_VULKAN:-$nx/ps5/PS5_Vulkan}
pack=${PS5_RADV_PACK:-$nx/ps5/radv-local/radvpk}
tool=${PS5_NATIVE_TOOL:-$nx/ps5/tools-local/ps5-native-tool}
llvm=${LLVM_BIN:-/opt/homebrew/opt/llvm@21/bin}
lld=${LLD:-/opt/homebrew/opt/lld@21/bin/ld.lld}
vulkan_inc=${VULKAN_INC:-/opt/homebrew/opt/vulkan-headers/include}
archive=${PS5_RADV_ARCHIVE:?set PS5_RADV_ARCHIVE to the prepared PS5 RADV archive}
archive=$(cd -- "$(dirname -- "$archive")" && pwd -P)/$(basename -- "$archive")
provenance=$(dirname -- "$archive")/PROVENANCE.txt
native=$vk/tooling/native
title_id=ORBP00001

export TMPDIR=${TMPDIR:-/Volumes/Working/tmp}
expected=$(awk '/^archive sha256:/ {print $3}' "$provenance")
digest=$(shasum -a 256 "$archive")
digest=${digest%% *}
driver_id=$(awk '/^build id:/ {print $3}' "$provenance")
if [[ $expected != "$digest" || ! $driver_id =~ ^[[:xdigit:]]+$ ]]; then
    echo "probe: invalid RADV archive provenance" >&2
    exit 1
fi
if [[ $(awk '/^region:/ {print $2}' "$provenance") != 0x8000000000 ]]; then
    echo "probe: expected the RADV archive relocated above the probe window" >&2
    exit 1
fi
printf 'probe: RADV %s (%s)\n' "$driver_id" "$digest"

# The kit build limits its workers, and subsequent tool invocations run serially.
python3 tools/build.py --target ps5 --jobs 1
kit_lib=$kit/build/ps5/libcradlekit.a
"${GLSLANG_VALIDATOR:-glslangValidator}" -V --target-env vulkan1.0 --vn store_spv "$here/store.comp" -o "$work/store_spv.h"
"${GLSLANG_VALIDATOR:-glslangValidator}" -V --target-env vulkan1.0 "$here/store.comp" -o "$work/store.spv"
"${SPIRV_VAL:-spirv-val}" --target-env vulkan1.3 "$work/store.spv"

cc() {
    "$llvm/clang" --target=x86_64-sie-ps5 -isysroot "$sdk" -isystem "$sdk/target/include/c++/v1" \
        -isystem "$sdk/target/include" -fvisibility-nodllstorageclass=default -Dpreserve_all=unused \
        -march=znver2 -fno-stack-protector -fno-plt -femulated-tls -fdenormal-fp-math=ieee -O2 "$@"
}
incs=(-I "$kit/include" -I "$kit/src/ps5" -I "$kit/gfx" -I "$kit/gfx/include" -isystem "$vulkan_inc")
cxx=(-std=c++20 -fno-exceptions -fno-rtti)

objects=()
for source in gfx/driver/{ps5_logic,preset,log,stack}.cpp gfx/driver/ps5/{driver_ps5,vk_loader_ps5}.c; do
    obj=$work/obj/$(basename "${source%.*}").o
    if [[ $source == *.cpp ]]; then
        cc "${cxx[@]}" "${incs[@]}" -c "$source" -o "$obj"
    else
        cc -std=gnu17 "${incs[@]}" -c "$source" -o "$obj"
    fi
    objects+=("$obj")
done
cc "${cxx[@]}" -ffunction-sections -fdata-sections -c "$native/app_crt.cpp" -o "$work/obj/app_crt.o"
cc "${cxx[@]}" -c "$native/app_cpp_runtime.cpp" -o "$work/obj/app_cpp_runtime.o"
objects+=("$work/obj/app_cpp_runtime.o")

build_id=$(
    for input in "$here/build.sh" "$here/probe.cpp" "$here/param.json" "$here/env.txt" "$work/store.spv" \
                 "$kit/gfx/core/vk/vk_host_import.h" "$kit_lib" "${objects[@]}" "$work/obj/app_crt.o"; do
        hash=$(shasum -a 256 "$input")
        printf '%s\n' "${hash%% *}"
    done | shasum -a 256
)
printf '#define PROBE_BUILD "%s"\n#define RADV_BUILD "%s"\n#define RADV_SHA256 "%s"\n' \
    "${build_id%% *}" "$driver_id" "$digest" > "$work/build_id.h"
cc "${cxx[@]}" -Wall -Wextra -Wno-missing-field-initializers "${incs[@]}" -I "$work" -c "$here/probe.cpp" -o "$work/obj/probe.o"

stub() {
    cc -std=c11 -fPIC -c "$vk/vendor/ps5/sdk/stubs/$2" -o "$work/obj/$1_stub.o"
    "$lld" -m elf_x86_64 --shared -z max-page-size=0x4000 --hash-style=gnu \
        -soname "$1.prx" -o "$work/stubs/$1.so" "$work/obj/$1_stub.o"
}
stub libSceAgc agc_canary_link_stub.c
stub libSceAgcDriver agc_driver_canary_link_stub.c

# The native CRT, SDK libraries, wraps and converter options match the game-title RADV recipe.
mkdir -p "$work/resdir/lib/linux" "$work/sdkview/bin" "$work/recipe/tooling"
ln -sfn "$pack/libclang_rt.builtins-x86_64.a" "$work/resdir/lib/linux/libclang_rt.builtins-x86_64.a"
ln -sfn "$sdk/target" "$work/sdkview/target"
ln -sfn "$llvm/llvm-nm" "$work/sdkview/bin/llvm-nm"
ln -sfn "$native" "$work/recipe/tooling/native"
ln -sfn "$vk/tooling/psbc" "$work/recipe/tooling/psbc"
cat > "$work/clang" <<'SH'
#!/usr/bin/env bash
cd -- "$(dirname -- "$0")"
[[ $1 == --print-resource-dir ]] || exit 2
printf '%s/resdir\n' "$PWD"
SH
chmod +x "$work/clang"
source "$vk/tools/radv-link.sh"
PS5_CLANG=$work/clang radv_link_recipe "$work/recipe" "$work/sdkview" "$archive"
ck_link=()
while IFS= read -r flag; do
    flag=${flag%%#*}
    [[ -n $flag ]] || continue
    IFS=, read -r -a parts <<< "${flag#-Wl,}"
    ck_link+=("${parts[@]}")
done < "$kit/src/ps5/link.txt"
sdk_libs=()
for library in "$sdk"/target/lib/*.so; do
    case ${library##*/} in
        libkernel_web.so | libkernel_sys.so | libScePosixForWebKit.so | *_stub_weak.so) ;;
        *) sdk_libs+=("$library") ;;
    esac
done
# Give the shared dirty table an unloaded region before the title's read-only segments.
sed '/INCLUDE ps5-pie.ld/r '"$native/ps5-pie.ld" "$vk/tooling/psbc/ps5-pie-unwind.ld" |
    awk '
        /^INCLUDE ps5-pie.ld/ { next }
        /^[[:space:]]*ro PT_LOAD/ { print "    lazy PT_LOAD FLAGS (0x6);" }
        /^[[:space:]]*\.eh_frame_hdr[[:space:]]*:/ {
            print "    .lazybss (NOLOAD) : ALIGN(65536) {"
            print "        PROVIDE_HIDDEN(__hs_lazybss_start = .);"
            print "        *(.bss.plat_win_dirty_table)"
            print "        PROVIDE_HIDDEN(__hs_lazybss_end = .);"
            print "    } : lazy"
        }
        { print }
    ' > "$work/probe.ld"
printf '{ local: *; };\n' > "$work/title-local.map"
stubs=("$work/stubs/libSceAgc.so" "$work/stubs/libSceAgcDriver.so")
"$lld" -m elf_x86_64 -pie -z max-page-size=0x4000 -mllvm -emulated-tls --threads=2 --hash-style=gnu \
    -z nodynamic-undefined-weak "${ck_link[@]}" -u fclose -u fflush -u malloc_usable_size --eh-frame-hdr \
    -T "$work/probe.ld" "${radv_link_flags[@]}" --version-script "$work/title-local.map" \
    --version-script "$native/app-symbols.map" --exclude-libs=ALL -e _start -o "$work/llvm-pie.elf" -Map="$work/eboot.map" \
    "$work/obj/app_crt.o" "$work/obj/probe.o" "${objects[@]}" "$kit_lib" "${stubs[@]}" "${radv_link_inputs[@]}" \
    --as-needed "${sdk_libs[@]}"

"$llvm/llvm-nm" -D --undefined-only "$work/llvm-pie.elf" |
    awk '$1 == "U" { sub(/@.*/, "", $2); print $2 }' | LC_ALL=C sort -u > "$work/imports.txt"
for library in "${sdk_libs[@]}" "${stubs[@]}"; do
    "$llvm/llvm-nm" -D --defined-only "$library" 2>/dev/null | awk '{ print $NF }'
done | LC_ALL=C sort -u > "$work/exports.txt"
null_imports=$(LC_ALL=C comm -23 "$work/imports.txt" "$work/exports.txt")
if [[ -n $null_imports ]]; then
    printf 'probe: unresolved title imports\n%s\n' "$null_imports" >&2
    exit 1
fi
"$llvm/llvm-objcopy" --set-section-flags .lazybss=noload "$work/llvm-pie.elf"
"$tool" link --in "$work/llvm-pie.elf" --out "$work/eboot.elf" --stub-dir "$sdk/target/lib" \
    --stub "${stubs[0]}" --stub "${stubs[1]}" --module-sdk 0x02000009 --companion-sdk 0x08050001 --file-name eboot.elf

package=$(mktemp -d "$out/title/.package.XXXXXX")
trap 'rm -rf -- "$package"' EXIT
app=$package/$title_id
mkdir -p "$app/sce_sys" "$app/sce_module"
cp "$here/param.json" "$app/sce_sys/param.json"
cp "$pack/libc.prx" "$app/sce_module/libc.prx"
for asset in icon0.png pic0.dds pic1.dds; do
    cp "$vk/sce_sys/$asset" "$app/sce_sys/$asset"
done
cat "$kit/gfx/driver/ps5/env.default.txt" "$here/env.txt" > "$app/env.txt"
"$tool" self --sign --in "$work/eboot.elf" --out "$app/eboot.bin" --magic 0x1D3D154F
"$tool" self --inspect --file "$app/eboot.bin"
python3 "$here/preflight.py" "$app" "$work/eboot.elf"
current=$(shasum -a 256 "$archive")
[[ ${current%% *} == "$digest" ]]
(
    printf 'executable input id: %s\nRADV build id: %s\nRADV archive sha256: %s\n' "${build_id%% *}" "$driver_id" "$digest"
    (cd "$work" && shasum -a 256 eboot.elf eboot.map)
    cd "$app"
    shasum -a 256 ./eboot.bin ./env.txt ./sce_module/libc.prx ./sce_sys/*
) > "$work/link-record.txt"

final=$out/title/$title_id
if [[ -e $final ]]; then mv -- "$final" "$package/previous"; fi
if ! mv -- "$app" "$final"; then
    if [[ -e $package/previous ]]; then mv -- "$package/previous" "$final"; fi
    exit 1
fi
printf 'probe: packaged %s\n' "$final"
