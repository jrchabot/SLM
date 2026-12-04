import numpy as np
a=np.fromfile('logits_scalar.bin',np.float32)
b=np.fromfile('neon_logits/logits_matmul_O3.bin',np.float32)
d=np.abs(a-b)
print('max_err:', d.max(), 'mean_err:', d.mean(), 'non_finite:', (~np.isfinite(b)).sum())
