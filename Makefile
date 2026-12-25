CXX ?= g++
OPENMP ?= -fopenmp
CXXFLAGS ?= -O2 -std=c++17 -Wall $(OPENMP)
BUILD_DIR ?= build

KERNELS := \
	teleion_prism_cinema \
	teleion_epic_cinema \
	teleion_odyssey_cinema \
	teleion_hybrid_cinema \
	teleion_vertical_editorial

BINARIES := $(addprefix $(BUILD_DIR)/,$(KERNELS))

.PHONY: all clean test

all: $(BINARIES)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%: kernels/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

test:
	pytest -v

clean:
	rm -rf $(BUILD_DIR)
