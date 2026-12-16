set -eu
flags='-DNX=1081 -DNZ=661 -DNT=2601 -DDX_VAL=0.33333333333333331 -DDZ_VAL=0.33333333333333331 -DDT_VAL=0.0001 -DNABSDEF=180 -DNBH=0 -DMASS_BLEND=0.5'
opts='-O3 -std=c++14 -Wall -Wextra -pedantic'
make -C source_snapshot CXX=g++ CPPFLAGS="$flags" CXXFLAGS="$opts" all
dir=$(make -s -C source_snapshot CXX=g++ CPPFLAGS="$flags" CXXFLAGS="$opts" print-build-dir)
g++ $flags $opts -Isource_snapshot source_snapshot/experiments/adjoint_driver.cpp "source_snapshot/$dir/libcmame_forward.a" -o c2_small_driver
source_snapshot/$dir/fem_forward --build-info > build_info.txt
sha256sum c2_small_driver "source_snapshot/$dir/libcmame_forward.a" >> build_info.txt
