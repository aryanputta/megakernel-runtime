PYTHON ?= .venv/bin/python
NVCC ?= nvcc
ARCH ?= sm_80

.PHONY: verify test build-cuda clean

verify:
	PYTHONPATH=src $(PYTHON) -m megakernel_verifier.cli csrc/megakernel.cu csrc/baseline_kernels.cu

test:
	$(PYTHON) -m pytest -v

build-cuda:
	$(NVCC) -O3 -arch=$(ARCH) --shared -Xcompiler -fPIC csrc/megakernel.cu csrc/baseline_kernels.cu -o libmegakernel.so

clean:
	rm -f libmegakernel.so *.o *.cubin *.ptx
