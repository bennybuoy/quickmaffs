CXX           ?= g++
UNAME_S       := $(shell uname -s 2>/dev/null || echo Linux)
UNAME_M       := $(shell uname -m 2>/dev/null || echo unknown)
NATIVE_OPT    ?= 0
NO_OPENMP     ?= 0

ifeq ($(NATIVE_OPT),1)
  DEFAULT_OPTFLAGS := -O3 -march=native
else
  ifeq ($(UNAME_M),x86_64)
    DEFAULT_OPTFLAGS := -O3 -march=x86-64 -mtune=generic
  else
    DEFAULT_OPTFLAGS := -O3
  endif
endif

OPTFLAGS      ?= $(DEFAULT_OPTFLAGS)
WARNFLAGS     ?= -Wall -Wextra -Werror

ifeq ($(UNAME_S),Darwin)
  CXX          := $(if $(filter g++,$(CXX)),clang++,$(CXX))
  SHARED_EXT   := dylib
  SHARED_FLAGS := -fPIC -dynamiclib
  ifeq ($(NO_OPENMP),1)
    OMP_FLAGS  := -Wno-unknown-pragmas
  else ifneq ($(wildcard /opt/homebrew/opt/libomp/include/omp.h),)
    OMP_FLAGS  := -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp -Wl,-rpath,/opt/homebrew/opt/libomp/lib
  else ifneq ($(wildcard /usr/local/opt/libomp/include/omp.h),)
    OMP_FLAGS  := -Xpreprocessor -fopenmp -I/usr/local/opt/libomp/include -L/usr/local/opt/libomp/lib -lomp -Wl,-rpath,/usr/local/opt/libomp/lib
  else
    OMP_FLAGS  := -Wno-unknown-pragmas
  endif
else
  SHARED_EXT   := so
  SHARED_FLAGS := -fPIC -shared
  ifeq ($(NO_OPENMP),1)
    OMP_FLAGS  :=
  else
    OMP_FLAGS  := -fopenmp
  endif
endif

BASE_CXXFLAGS := -std=c++20 $(SHARED_FLAGS) $(OMP_FLAGS)
ALL_CXXFLAGS  = $(OPTFLAGS) $(WARNFLAGS) $(CXXFLAGS) $(BASE_CXXFLAGS)
BUILD_SIG     := $(CXX)|$(ALL_CXXFLAGS)
FLAGS_STAMP   := .build_flags.tmp

LIBS = libquickmaffs_core.$(SHARED_EXT) libquickmaffs_sparse.$(SHARED_EXT) libquickmaffs_splicing.$(SHARED_EXT) libquickmaffs_linalg.$(SHARED_EXT) libquickmaffs_exact.$(SHARED_EXT) libquickmaffs_survival.$(SHARED_EXT) libquickmaffs_manifold.$(SHARED_EXT)

.PHONY: all clean force_check_flags

all: $(LIBS)

$(FLAGS_STAMP): force_check_flags
	@printf '%s\n' '$(BUILD_SIG)' | cmp -s - $@ || printf '%s\n' '$(BUILD_SIG)' > $@

libquickmaffs_core.$(SHARED_EXT): quickmaffs_core.cpp quickmaffs_copies.hpp quickmaffs_design.hpp quickmaffs_eb.hpp quickmaffs_schur_fe.hpp $(FLAGS_STAMP)
	$(CXX) $(ALL_CXXFLAGS) $< -o $@.tmp && mv -f $@.tmp $@

libquickmaffs_sparse.$(SHARED_EXT): quickmaffs_sparse.cpp quickmaffs_copies.hpp quickmaffs_design.hpp quickmaffs_eb.hpp $(FLAGS_STAMP)
	$(CXX) $(ALL_CXXFLAGS) $< -o $@.tmp && mv -f $@.tmp $@

libquickmaffs_splicing.$(SHARED_EXT): quickmaffs_splicing.cpp quickmaffs_design.hpp $(FLAGS_STAMP)
	$(CXX) $(ALL_CXXFLAGS) $< -o $@.tmp && mv -f $@.tmp $@

libquickmaffs_linalg.$(SHARED_EXT): quickmaffs_linalg.cpp $(FLAGS_STAMP)
	$(CXX) $(ALL_CXXFLAGS) $< -o $@.tmp && mv -f $@.tmp $@

libquickmaffs_exact.$(SHARED_EXT): quickmaffs_exact.cpp $(FLAGS_STAMP)
	$(CXX) $(ALL_CXXFLAGS) $< -o $@.tmp.$$$$ && mv -f $@.tmp.$$$$ $@

libquickmaffs_survival.$(SHARED_EXT): quickmaffs_survival.cpp $(FLAGS_STAMP)
	$(CXX) $(ALL_CXXFLAGS) $< -o $@.tmp.$$$$ && mv -f $@.tmp.$$$$ $@

libquickmaffs_manifold.$(SHARED_EXT): quickmaffs_manifold.cpp $(FLAGS_STAMP)
	$(CXX) $(ALL_CXXFLAGS) $< -o $@.tmp.$$$$ && mv -f $@.tmp.$$$$ $@

clean:
	rm -f libquickmaffs_*.so libquickmaffs_*.dylib *.so.tmp *.dylib.tmp *.tmp.* $(FLAGS_STAMP)
