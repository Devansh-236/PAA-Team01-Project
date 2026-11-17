# Test-only stand-in for torch: records NVTX range pushes/pops with timestamps to $FAKE_NVTX_LOG.
import json, os, time


class _Nvtx:
    @staticmethod
    def _log(ev, name=None):
        with open(os.environ.get("FAKE_NVTX_LOG", "/tmp/fake_nvtx_log"), "a") as f:
            f.write(json.dumps({"ev": ev, "name": name, "t": time.time()}) + "\n")

    def range_push(self, name):
        self._log("push", name)

    def range_pop(self):
        self._log("pop")


class _Cuda:
    nvtx = _Nvtx()


cuda = _Cuda()
