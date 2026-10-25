# Steady FP16 matmul load for the power-sensor step test; prints wall-clock START/END.
import sys, time
import torch

dur = float(sys.argv[1])
a = torch.randn(8192, 8192, device="cuda", dtype=torch.float16)
b = torch.randn_like(a)
for _ in range(3):
    a @ b
torch.cuda.synchronize()
print("START", time.time(), flush=True)
t0 = time.time()
while time.time() - t0 < dur:
    for _ in range(5):
        c = a @ b
    torch.cuda.synchronize()
print("END", time.time(), flush=True)
