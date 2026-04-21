# =====================================================================
#  GPU TLB Covert Channel — Makefile
# =====================================================================
#
#  IMPORTANT: Change -arch=sm_75 to match your GPU.
#             Run ./scripts/setup_env.sh to find your compute capability.
#
#  Targets:
#    make all          — build every binary
#    make benchmark    — pointer_chase + tlb_hierarchy
#    make eviction     — eviction_set + shared_tlb
#    make attack       — prime_probe + trojan + spy
#    make demo         — data_leakage (end-to-end)
#    make clean        — remove build/
# =====================================================================

NVCC       := nvcc
NVCC_FLAGS := -std=c++17 -O2 -arch=sm_90 --expt-relaxed-constexpr
#                              ^^^^^^^^^^^
#              Change this to your GPU: sm_60 / sm_70 / sm_75 / sm_80 / sm_86 / sm_89 / sm_90

BUILD      := build
INCLUDES   := -Isrc/common -Isrc/attack

# Source files
SRCS_BENCH  := src/benchmark/pointer_chase.cu src/benchmark/tlb_hierarchy.cu
SRCS_EVICT  := src/eviction/eviction_set.cu   src/eviction/shared_tlb.cu
SRCS_ATTACK := src/attack/prime_probe.cu      src/attack/trojan.cu   src/attack/spy.cu
SRCS_DEMO   := src/demo/data_leakage.cu

ALL_SRCS    := $(SRCS_BENCH) $(SRCS_EVICT) $(SRCS_ATTACK) $(SRCS_DEMO)
ALL_BINS    := $(patsubst src/%.cu,$(BUILD)/%,$(ALL_SRCS))

# ---- Phony targets ---------------------------------------------------

.PHONY: all benchmark eviction attack demo clean dirs

all: dirs $(ALL_BINS)
benchmark: dirs $(patsubst src/%.cu,$(BUILD)/%,$(SRCS_BENCH))
eviction:  dirs $(patsubst src/%.cu,$(BUILD)/%,$(SRCS_EVICT))
attack:    dirs $(patsubst src/%.cu,$(BUILD)/%,$(SRCS_ATTACK))
demo:      dirs $(patsubst src/%.cu,$(BUILD)/%,$(SRCS_DEMO))

dirs:
	@mkdir -p $(BUILD)/benchmark $(BUILD)/eviction $(BUILD)/attack $(BUILD)/demo experiments

clean:
	rm -rf $(BUILD)

# ---- Build rule (one binary per .cu) ----------------------------------

$(BUILD)/%: src/%.cu | dirs
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $< -o $@
