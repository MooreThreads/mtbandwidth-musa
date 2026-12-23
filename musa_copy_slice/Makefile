# Standalone build for the bounded copy-kernel MUSA slice.
# The target architecture is fixed by the bounded verification contract.
MUSA_HOME ?= /usr/local/musa
MCC ?= $(MUSA_HOME)/bin/mcc
MUSA_ARCH ?= mp_31
PLUGIN := $(MUSA_HOME)/tools/musamapping/libMusaMapping.so
TARGET := musa_copy_harness

MCCFLAGS := -std=c++17 -O2 -x musa -fplugin=$(PLUGIN) \
            -I.. -I$(MUSA_HOME)/include --offload-arch=$(MUSA_ARCH) \
            -DNVBW_MUSA_SLICE
LDFLAGS := -L$(MUSA_HOME)/lib -L/usr/lib/x86_64-linux-gnu \
           -Wl,-rpath,$(MUSA_HOME)/lib -Wl,-rpath,/usr/lib/x86_64-linux-gnu

.PHONY: all clean run

all: $(TARGET)

$(TARGET): ../kernels.cu musa_copy_harness.cu ../kernels.cuh
	$(MCC) $(MCCFLAGS) ../kernels.cu musa_copy_harness.cu $(LDFLAGS) -lmusart -lmusa -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	@echo "clean is intentionally manual; remove $(TARGET) after reviewing it"
