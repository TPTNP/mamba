import triton
import triton.language as tl
from packaging import version

TRITON3 = version.parse(triton.__version__) >= version.parse("3.0.0")


if TRITON3:
    @triton.jit
    def softplus(dt):
        # log1p(x), compensated (not every backend has tl.math.log1p). Where 1 + x rounds to 1 in
        # float32, below dt = -16.6, the plain log is 0, yet A times the true value can be order one.
        x = tl.math.exp(dt)
        y = 1.0 + x
        log_y = tl.math.log(y)
        small = (x < 1.0) & (y != 1.0)
        denom = tl.where(small, y - 1.0, 1.0)
        return tl.where(y == 1.0, x, tl.where(small, log_y * (x / denom), log_y))
else:
    @triton.jit
    def softplus(dt):
        return tl.math.log1p(tl.exp(dt))