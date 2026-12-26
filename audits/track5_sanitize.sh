#!/usr/bin/env bash
# Run from the repository root on a Linux GCC host with R on PATH.
set -euo pipefail
unset RETICULATE_PYTHON
work=$(mkdir -p "$1" && cd "$1" && pwd)
export R_HOME="$(R RHOME)" R_LIBS_USER="$work/lib"
mkdir -p "$R_LIBS_USER" "$work/objects"
R CMD INSTALL -l "$R_LIBS_USER" r
flags=(-g1 -O1 -fno-omit-frame-pointer -fPIC -fsanitize=address,leak,undefined
       -fno-sanitize-recover=all "-I$R_HOME/include" -Ir/src/include)
objects=()
for src in r/src/*.c r/src/*.cpp; do
    obj="$work/objects/$(basename "$src").o"
    if [[ $src == *.cpp ]]; then
        g++ -std=c++20 "${flags[@]}" -c "$src" -o "$obj"
    else
        gcc -std=c99 "${flags[@]}" -c "$src" -o "$obj"
    fi
    objects+=("$obj")
done
g++ "${flags[@]}" -shared "${objects[@]}" -L"$R_HOME/lib" -lR \
    -o "$R_LIBS_USER/quickmaffs/libs/quickmaffs.so"
export LD_LIBRARY_PATH="$R_HOME/lib:$(dirname "$(dirname "$R_HOME")")/lib:${LD_LIBRARY_PATH:-}"
preload=$(gcc -print-file-name=libasan.so)
# R builds with bundled XDR need an implementation behind ASan's XDR interceptors.
tirpc=$(gcc -print-file-name=libtirpc.so.3)
if [[ -f $tirpc ]]; then preload="$preload:$tirpc"; fi
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1 \
LD_PRELOAD="$preload" "$R_HOME/bin/exec/R" --vanilla --slave -e '
    Sys.unsetenv("LD_PRELOAD")
    library(quickmaffs)
    print(getLoadedDLLs()[["quickmaffs"]])
    source("r/tests/test_quickmaffs_r.R")
    source("r/tests/overlap.R")
    cat("All registered entry points exercised\n")
'
