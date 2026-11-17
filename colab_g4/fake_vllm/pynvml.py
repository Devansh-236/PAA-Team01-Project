# Dry-run stand-in for nvidia-ml-py: a 300 W (+/- noise) GPU whose energy counter integrates that power. NOT used on the VM.
import os, random, time

_T0 = time.time()
NVML_FI_DEV_POWER_INSTANT = 186
NVML_CLOCK_SM, NVML_CLOCK_MEM, NVML_TEMPERATURE_GPU = 1, 2, 0


def nvmlInit():
    pass


def nvmlDeviceGetHandleByIndex(i):
    return i


def _w():
    return 300.0 + random.uniform(-5, 5)


class _V:
    def __init__(self, mw):
        self.uiVal = int(mw)


class _FV:
    def __init__(self, mw):
        self.nvmlReturn, self.valueType, self.value = 0, 1, _V(mw)


def nvmlDeviceGetFieldValues(h, ids):
    return [_FV(_w() * 1000) for _ in ids]


def nvmlDeviceGetPowerUsage(h):
    return int(_w() * 1000)


def nvmlDeviceGetTotalEnergyConsumption(h):
    return int((time.time() - _T0) * 300.0 * 1000)   # mJ


class _U:
    gpu, memory = 90, 60


class _M:
    used = 40 * 2**30


def nvmlDeviceGetUtilizationRates(h):
    return _U()


def nvmlDeviceGetMemoryInfo(h):
    return _M()


def nvmlDeviceGetCurrentClocksEventReasons(h):
    return 0


def nvmlDeviceGetClockInfo(h, kind):
    if kind != NVML_CLOCK_SM:
        return 12000
    try:   # the fake nvidia-smi (tests/fake_bin) records a locked clock here
        return int(open(os.path.join(os.environ.get("FAKE_GPU_STATE", "/tmp/fake_gpu_state"), "clk")).read())
    except Exception:
        return 2400


def nvmlDeviceGetTemperature(h, kind):
    return 50


def nvmlDeviceGetEnforcedPowerLimit(h):
    return 600000


def nvmlDeviceGetComputeRunningProcesses_v3(h):
    return []
