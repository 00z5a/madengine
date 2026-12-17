"""Tests for the rocm-smi backend of the GPU info profiler."""

import ctypes
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import madengine

MODULE_PATH = Path(madengine.__file__).parent / "scripts/common/tools/rocm_smi_utils.py"


def test_get_mem_info_reports_vram_occupancy(monkeypatch):
    used, total = 40 * 2**30, 64 * 2**30

    def read_as(value):
        def getter(*args):
            args[-1].value = value
            return 0

        return getter

    bindings = MagicMock()
    bindings.rsmi_init.return_value = 0
    bindings.rsmi_dev_memory_usage_get.side_effect = read_as(used)
    bindings.rsmi_dev_memory_total_get.side_effect = read_as(total)
    # Memory controller activity: close to 0 when memory is allocated but idle.
    bindings.rsmi_dev_memory_busy_percent_get.side_effect = read_as(0)

    rsmi_bindings = types.ModuleType("rsmiBindings")
    rsmi_bindings.c_uint32 = ctypes.c_uint32
    rsmi_bindings.c_uint64 = ctypes.c_uint64
    rsmi_bindings.c_float = ctypes.c_float
    rsmi_bindings.byref = lambda obj: obj
    rsmi_bindings.initRsmiBindings = lambda silent: bindings
    rsmi_bindings.rsmi_memory_type_t = types.SimpleNamespace(RSMI_MEM_TYPE_VRAM=0)

    rocm_smi = types.ModuleType("rocm_smi")
    rocm_smi.driverInitialized = lambda: True
    rocm_smi.rsmi_ret_ok = lambda ret, *args, **kwargs: ret == 0

    monkeypatch.setitem(sys.modules, "rsmiBindings", rsmi_bindings)
    monkeypatch.setitem(sys.modules, "rocm_smi", rocm_smi)
    monkeypatch.setattr(sys, "path", list(sys.path))

    spec = importlib.util.spec_from_file_location("rocm_smi_utils", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    profiler = module.ProfUtils("vram")
    assert profiler.rocm6
    assert profiler.get_mem_info(0) == 62.5
