"""Raw FP32 kernels used by CUDA graph capture."""
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import torch


_ATEN_ROW_ORDER = torch.__version__ == "2.8.0+cu128"


def _spin_products_source():
    return Path(__file__).with_name("_spin_products.cu").read_text()


def _cupy_launch(kernel):
    import cupy as cp

    def launch(grid, block, args):
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            kernel(grid, block, tuple(cp.asarray(v) for v in args))

    return launch


def _spin_product_reduction(launch):
    if not _ATEN_ROW_ORDER:
        return None

    def reduce(product, spins, out):
        launch((len(spins),), (32,), (product, spins, out))

    return reduce


def _torch_launch(kernel):
    def launch(grid, block, args):
        kernel(grid + (1,) * (3 - len(grid)), block + (1,) * (3 - len(block)), args)

    return launch


def _compile_cac(source, options):
    from cuda.bindings import nvrtc
    from torch.cuda._utils import _cuda_load_module

    def check(result):
        status, *values = result
        if status:
            raise RuntimeError(f"NVRTC failed: {status.name}")
        return values[0] if values else None

    program = check(nvrtc.nvrtcCreateProgram(source.encode(), b"cac.cu", 0, [], []))
    try:
        flags = [b"--gpu-architecture=sm_120", b"--ftz=false", *(o.encode() for o in options)]
        status, = nvrtc.nvrtcCompileProgram(program, len(flags), flags)
        if status:
            log = bytes(check(nvrtc.nvrtcGetProgramLogSize(program)))
            check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"NVRTC {status.name}: {log.decode()}")
        binary = bytes(check(nvrtc.nvrtcGetCUBINSize(program)))
        check(nvrtc.nvrtcGetCUBIN(program, binary))
    finally:
        check(nvrtc.nvrtcDestroyProgram(program))
    return _cuda_load_module(binary, ["verify_scores", "sum_spin_products"])


@lru_cache
def _cac_kernels(device, n, batch, rank):
    source = Path(__file__).with_name("_cac_saturation.cu").read_text()
    options = (f"-DN={n}", f"-DB={batch}", f"-DRANK={rank}")
    with torch.cuda.device(device):
        # Only use Torch's internal CUDA loader on the validated build.
        if (_ATEN_ROW_ORDER and torch.cuda.get_device_capability(device) == (12, 0)
                and find_spec("cuda") and find_spec("cuda.bindings")):
            kernels = _compile_cac(source + "\n" + _spin_products_source(), options)
            return (_torch_launch(kernels["verify_scores"]),
                    _spin_product_reduction(_torch_launch(kernels["sum_spin_products"])))

        import cupy as cp
        with cp.cuda.Device(device.index):
            module = cp.RawModule(code=source + "\n" + _spin_products_source(), options=options)
            return (_cupy_launch(module.get_function("verify_scores")),
                    _spin_product_reduction(_cupy_launch(module.get_function("sum_spin_products"))))
