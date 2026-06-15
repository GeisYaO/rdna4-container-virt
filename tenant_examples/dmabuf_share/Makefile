HIPCC ?= hipcc
dmabuf_share_hip: dmabuf_share_hip.cpp
	$(HIPCC) -O3 $< -o $@
clean:
	rm -f dmabuf_share_hip
.PHONY: clean
