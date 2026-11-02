"""
inv1d2.py - Inversion of 1D Type 2 NUFFT: fitting a Fourier series to scattered data.

We have values c_j at nonuniform points x_j in [-pi, pi), and want Fourier
coefficients f_k, k = -N/2 ... N/2-1 such that:

    c_j ≈ sum_k f_k * exp(i k x_j)   

This is least-squares: f = argmin || A f - c ||^2, where A = NUFFT2.
We solve A^H A f = A^H c via conjugate gradient, using:
  A   = finufft.nufft1d2  (uniform -> nonuniform)
  A^H = finufft.nufft1d1  (nonuniform -> uniform)

Shows both the Plan (guru) interface for reuse, and a math test.
"""
import numpy as np
import finufft

np.random.seed(1)
# --- 1. Problem setup ---
M = 5000  # number of scattered points, M > N for fitting
N = 200   # number of Fourier modes
# nonuniform points in [-pi, pi)
x = 2*np.pi*np.random.uniform(size=M) - np.pi
k = np.arange(-N//2, N//2)
f_true = (np.random.randn(N) + 1j*np.random.randn(N)) / (1+np.abs(k))

# --- use SAME isign everywhere ---
ISIGN = 1  # pick 1 and stick to it

# forward operator for data generation (simple interface with isign)
c_clean = finufft.nufft1d2(x, f_true, eps=1e-12, isign=ISIGN)

# Plans for inversion: A = Type2 with ISIGN, Ah = Type1 with -ISIGN
plan2 = finufft.Plan(2, (N,), isign=ISIGN)      # A
plan1 = finufft.Plan(1, (N,), isign=-ISIGN)     # A^H, opposite sign!
plan2.setpts(x)
plan1.setpts(x)

def A(f): return plan2.execute(f)
def Ah(c): return plan1.execute(c)

# run with NO noise if assert test fails
c = c_clean + 1e-3*(np.random.randn(M)+1j*np.random.randn(M))

rhs = Ah(c)
f = np.zeros(N, dtype=np.complex128)
r = rhs.copy()
p = r.copy()
rsold = np.vdot(r, r).real
for it in range(100):  # more iters
    Ap = Ah(A(p))
    alpha = rsold / np.vdot(p, Ap).real
    f += alpha * p
    r -= alpha * Ap
    rsnew = np.vdot(r, r).real
    if np.sqrt(rsnew) < 1e-10:
        print(f"CG converged at {it}")
        break
    p = r + (rsnew/rsold)*p
    rsold = rsnew

rel_residual = np.linalg.norm(A(f) - c) / np.linalg.norm(c)
rel_coeff = np.linalg.norm(f - f_true) / np.linalg.norm(f_true)

print(f"residual {rel_residual:.3e}")
print(f"coeff error {rel_coeff:.3e}")
# now this should pass
assert rel_residual < 1e-2
