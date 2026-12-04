# Stage-1 builds never touch ../ objects/binaries or baseline/.
# Grid/time stay compile-time; each source/compiler/flag identity gets its own tree.
CXX ?= g++
AR ?= ar
CXXFLAGS ?= -O2 -std=c++14 -Wall -Wextra -pedantic
CPPFLAGS ?=
BUILD_ID := $(shell python3 tools/build_identity.py --compiler='$(CXX)' --flags='$(CPPFLAGS) $(CXXFLAGS)')
ifeq ($(strip $(BUILD_ID)),)
$(error Cannot determine build identity)
endif
BUILD_DIR := build/$(BUILD_ID)
BUILD_DEFINE := -DCMAME_BUILD_ID=\"$(BUILD_ID)\"
CORE := acquisition.cpp initial_state.cpp forward_solver.cpp forward_api.cpp seismogram_io.cpp mesh.cpp material.cpp sparse_matrix.cpp solver_bicgstab.cpp assembler.cpp field_io.cpp tangent_vp.cpp adjoint_vp.cpp
OBJS := $(addprefix $(BUILD_DIR)/,$(CORE:.cpp=.o))
LIB := $(BUILD_DIR)/libcmame_forward.a
CLI := $(BUILD_DIR)/fem_forward
TEST_NAMES := test_source_startup
TEST_BINS := $(addprefix $(BUILD_DIR)/,$(TEST_NAMES))

all: $(CLI)

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/%.o: %.cpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(BUILD_DEFINE) -I. -MMD -MP -c $< -o $@

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

$(CLI): $(BUILD_DIR)/main.o $(LIB)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD_DIR)/test_%: tests/test_%.cpp $(LIB)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(BUILD_DEFINE) -I. $< $(LIB) -o $@

test-binaries: $(TEST_BINS)

# Comprehensive runner creates a unique validation directory, no overwrites.
test:
	python3 experiments/run_small_validation.py --output validation/small_$(shell date +%Y%m%d_%H%M%S)

print-cli:
	@printf '%s\n' '$(CLI)'

print-build-dir:
	@printf '%s\n' '$(BUILD_DIR)'

-include $(OBJS:.o=.d) $(BUILD_DIR)/main.d
.PHONY: all test-binaries test print-cli print-build-dir
