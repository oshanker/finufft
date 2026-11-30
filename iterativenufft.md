Rule of Thumb for Padding
Minimum padding: At least one full Nyquist wavelength (half the sampling interval) on each side of your data extent. This ensures that the spreading kernel can capture all relevant frequency content without aliasing 

Typical practice: Use 2–3× the Nyquist wavelength of padding on each side for robustness, especially if your data has sharp features or high‑frequency content.

For 1D: If your data spans 
x
min
 to 
x
max
, choose a uniform grid from 
x
min
−
Δ
x
pad
 to 
x
max
+
Δ
xpad
, where 
Δ
x
pad
≥
2
π
/
k
max
 and 
k
max
 is the highest wavenumber you care about.

For 2D/3D: Apply the same padding in each dimension.

How to Determine 
kmax
If you know the maximum physical frequency you want to resolve, compute 
kmax

=
2
π
/
λ
min
 (where 
λ
min
 is the smallest wavelength of interest).

If you don’t know it, you can estimate it from the smallest spacing in your data or from the highest frequency component in your signal.

Practical Example
Suppose your 1D data spans 
0
 to 
10
 m, and you want to resolve features down to 
0.1
 m:

kmax
= 2π
/
0.1
 
m^−1

≈
62.83
 
m^−1

Nyquist wavelength = 
0.1
 m

Choose padding 
Δxpad
≈
0.2
–
0.3
 m on each side.

Uniform grid: 
[
−
0.2
,
10.2
]
 m.

Tips
Too little padding → aliasing or loss of accuracy.

Too much padding → wasted memory and slower computation.

FINUFFT’s documentation and examples show that you can set the grid size explicitly; just ensure it covers your data plus the chosen padding 
finufft.readthedocs.io

.

For type 1 transforms (Fourier coefficients), padding is mainly for accuracy; for type 2/3 (inverse transforms), it also affects the spatial support of the reconstructed field.

In short: Pick a padding of at least one Nyquist wavelength, and often 2–3× that, based on your highest desired frequency. This ensures the spreading kernel in FINUFFT captures all relevant information without artifact
This Python script solves an inverse Non-Uniform Fast Fourier Transform (NUFFT) problem to reconstruct a continuous signal on a regular grid from irregularly spaced sample points.
It uses the finufft library combined with SciPy's Conjugate Gradient (cg) solver to find the Fourier coefficients that best fit the scattered data.
Step-by-Step Breakdown
1. Synthetic Data Setup: The script generates 400,000 randomly scattered sample locations (x_scattered) in the interval \([-\pi, \pi]\) and evaluates a known test wave (\(\sin(x) + 0.5\cos(5x)\)) at those points. It sets a target resolution of 398,942 frequency modes (K_modes).
2. Forward and Adjoint Operators: Because the data points are irregularly spaced, a standard inverse FFT cannot be used directly. Instead, the script defines two operations:
Forward (nufft1d2): Evaluates a given set of Fourier coefficients at the scattered sample locations.
Adjoint (nufft1d1): Maps data from the scattered sample locations back into frequency space.
3. Matrix-Free Linear Operator: Explicitly building a 398,942 × 398,942 matrix to solve this system would require too much memory. The script wraps the forward and adjoint functions into a scipy.sparse.linalg.LinearOperator to represent the normal equations (\(A^H A c = A^H y\)) without ever forming the full matrix.
4. Iterative Least-Squares Solving: It passes this operator to SciPy's Conjugate Gradient solver (cg), which iteratively refines the fourier_coefficients until the error drops below a relative tolerance of 1e-5 (or reaches 2,500 iterations).
5. Verification & Uniform Grid Reconstruction: Once solved, the script evaluates the fitted coefficients back at the original scattered points to print the Relative Least-Squares Error and Mean Absolute Deviation (MAD). Finally, it uses a standard numpy.fft.ifft to transform those solved Fourier coefficients onto a clean, evenly spaced grid (x_grid) and compares the first 5 reconstructed values against the true function.

Would you like help adapting this script to your own dataset, or 

would you like an explanation of why preconditioning or density compensation is often added to speed up convergence in problems like this?

In iterative NUFFT problems like the one in iterativenufft.py, density compensation and preconditioningfix the mathematical distortion caused by unevenly spaced samples, which dramatically reduces the number of iterations the Conjugate Gradient (cg) solver needs to converge.
Why Standard Conjugate Gradient Slows Down
When sample points (x_scattered) are clustered closely in some areas and sparse in others, the normal equation matrix (\(A^{H}A\)) becomes ill-conditioned (it has a high condition number).
Over-weighting Clusters: Without correction, the adjoint operator (nufft1d1) simply sums values at nearby points. Dense clusters of samples dominate the calculation, while sparse regions are under-represented.
Slow Convergence: Because some frequencies are heavily over-weighted and others are weak, the solver takes many tiny zigzagging steps to balance them out. In iterativenufft.py, maxiter=2500 is set because an unpreconditioned solve on 400,000 non-uniform points can take hundreds or thousands of iterations.
1. Density Compensation (Sample-Space Weighting)
Density compensation assigns a weight \(w_{j}\) to each scattered sample point \(x_{j}\) based on how crowded its neighborhood is.
How it works: Points in dense clusters receive smaller weights, while isolated points in sparse regions receive larger weights. In 1D, a simple geometric weight is proportional to the spacing between neighboring sorted points (similar to Voronoi cell areas in 2D/3D).
How it changes the math: Instead of solving \(A^H A c = A^H y\), you introduce a diagonal weight matrix W and solve the weighted least-squares system:
\(A^{H}WAc=A^{H}Wy\)
Effect: Applying W makes \(A^{H}WA\) behave much closer to a scaled identity matrix, meaning the adjoint operation becomes a much better approximation of the true inverse.
2. Preconditioning (Frequency-Space Filtering)
While density compensation weights the data points (x), preconditioning transforms the frequency modes(c) so the solver searches in a better-scaled space.
How it works: A preconditioner M is an easily invertible matrix that approximates \(A^{H}A\) (or \(A^{H}WA\)). Because \(A^{H}A\) is a Toeplitz matrix in 1D (or block-Toeplitz in higher dimensions), you can embed it into a larger circulant matrix and invert it rapidly using standard 1D FFTs.
How it changes the math: SciPy's cg solver accepts an M parameter (cg(A_matrix_operator, b_vector, M=preconditioner, ...)) to solve:
\(M^{-1}(A^{H}A)c=M^{-1}A^{H}y\)
Effect: Circulant or diagonal Jacobi preconditioners cluster the eigenvalues of the system tightly around 1. Instead of taking hundreds of iterations, cg often converges to 1e-5 tolerance in 10 to 30 iterations.

Comparison of Approaches

Technique	Where It Operates	Core Mechanism	Best Use Case

Density Compensation	Sample domain (x_scattered)	Weights points inversely to local sampling density (e.g., Voronoi weights).	Data with large gaps or heavy clustering (like MRI radial/spiral trajectories).

Circulant / Toeplitz Preconditioning	Frequency domain (K_modes)	Approximates the inverse of \(A^{H}A\) using fast FFT-based circulant embedding.	Achieving rapid, high-precision convergence without altering the unweighted least-squares objective.
Combined (Weighted + Preconditioned)	Both domains	Applies weights W to balance sample coverage and preconditioner M to accelerate solver steps.	Extremely large or severely non-uniform datasets where fast runtime is critical.


Would you like to see how to modify iterativenufft.py to add 1D spacing weights or a preconditioner, or are you working with 2D/3D scattered data where Voronoi or Pipe-Menon weights are needed?
