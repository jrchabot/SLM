import numpy as np
a=np.fromfile('logits_q80.bin',np.float32)
b=np.fromfile('logits_q80_unrolled.bin',np.float32)
d=np.abs(a-b)
print('max_err:', d.max(), 'mean_err:', d.mean(), 'non_finite:', (~np.isfinite(b)).sum())

