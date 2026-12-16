#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$1
library=$2
output=$3
read -ra flags <<< "$4"
patch --batch --fuzz=0 -o "$output.cu" "$src/experiments/adjoint_driver.cpp" < "$here/driver.patch"
bash "$here/assemble.sh" "$src" "$output.o" "$4"
nvcc -O3 -std=c++17 -arch=native --extended-lambda --fmad=false "${flags[@]}" \
    -I"$here" -I"$src" -I"$src/experiments" "$output.cu" "$output.o" "$library" -lcublas -o "$output"
