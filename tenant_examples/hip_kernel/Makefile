HIPCC ?= hipcc

saxpy_tenant: saxpy_tenant.cpp
	$(HIPCC) -O3 $< -o $@

clean:
	rm -f saxpy_tenant

.PHONY: clean
