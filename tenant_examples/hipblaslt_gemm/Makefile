HIPCC ?= hipcc
hipblaslt_tenant: hipblaslt_tenant.cpp
	$(HIPCC) -O3 $< -o $@ -lhipblaslt
clean:
	rm -f hipblaslt_tenant
.PHONY: clean
