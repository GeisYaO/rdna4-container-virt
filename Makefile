# Build the native userspace pieces. Kernel patches are installed separately
# (sudo kernel_patches/apply_and_build.sh) and the Python extension via its setup.py.
SUBDIRS = control_plane isolation_tests \
          tenant_examples/hip_kernel tenant_examples/hipblaslt_gemm tenant_examples/dmabuf_share

all:
	@for d in $(SUBDIRS); do echo "=== $$d ==="; $(MAKE) -C $$d || exit 1; done
	@echo "built. (python extension: cd tenant_examples/python/pyhipblaslt && python setup.py)"

clean:
	@for d in $(SUBDIRS); do $(MAKE) -C $$d clean; done

.PHONY: all clean
