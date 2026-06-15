HIPCC ?= hipcc
all: hip_cap_test hip_cu_test
hip_cap_test: hip_cap_test.cpp
	$(HIPCC) -O3 $< -o $@
hip_cu_test: hip_cu_test.cpp
	$(HIPCC) -O3 $< -o $@
clean:
	rm -f hip_cap_test hip_cu_test
.PHONY: all clean
