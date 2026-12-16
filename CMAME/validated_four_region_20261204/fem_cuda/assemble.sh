#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
read -ra flags <<< "$3"
patch -f -F0 -o "$2.cpp" "$1/assembler.cpp" < "$here/assembly.patch"
g++ -O3 -std=c++14 "${flags[@]}" -I"$here" -I"$1" -c "$2.cpp" -o "$2"
