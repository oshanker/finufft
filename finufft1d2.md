[finufft.nufft1d2](https://finufft.readthedocs.io/en/latest/python.html#module-finufft)

https://finufft.readthedocs.io/en/latest/math.html#math
[Inverse 1D type 2 NUFFT: fitting a Fourier series to scattered samples](https://finufft.readthedocs.io/en/latest/tutorial/inv1d2.html#inverse-1d-type-2-nufft-fitting-a-fourier-series-to-scattered-samples)

Key characteristics:
Input: irregular points 
xj
​  and their values 
fj .
Output: Fourier coefficients on a uniform grid of integer frequencies.
Direction: “Forward” means spatial → frequency domain.

 How Type‑2 Differs from Type‑1
Type‑1: uniform → non‑uniform (evaluate Fourier series at arbitrary points).
Type‑2: non‑uniform → uniform (recover Fourier coefficients).
Type‑3: non‑uniform → non‑uniform (general case).
If you have scattered data and want FFT‑compatible coefficients, Type‑2 is the correct choice.

How the Forward NUFFT Works Internally
Although implementations vary, most follow three steps:
Spreading (Interpolation):
Non‑uniform samples are “spread” onto a nearby uniform grid using a smooth kernel (e.g., Kaiser–Bessel).
FFT:
A standard FFT is applied to the gridded data.
Deconvolution / Scaling:
The kernel’s frequency response is divided out to recover accurate Fourier coefficients.
This reduces the cost from 
O
(
M
N
)
O(MN) to roughly O(M+NlogN).

Accuracy Considerations
Important parameters in NUFFT libraries include:
Kernel width (spread width): larger → more accurate but slower
Oversampling factor: typically 1.25–2.0
Tolerance: controls error in the deconvolution step
Most libraries achieve near machine‑precision accuracy with moderate parameter choices.
 
 FINUFFT’s 1D type‑2 transform (used by finufft1d2) evaluates the series

f
(
x
)
=
∑ c_m * e^i2πmx/L

with m
=
mmin
mmax

where mmin and mmax
 are the lowest and highest mode numbers in the chosen set.

Number of modes K
: If you pass 
K modes, FINUFFT will choose a symmetric set of 
K
 modes around zero (for real‑valued data, often 
−(K−1)/2
…
(K−1)/2
 if K is odd, 
 
 or 
−K/2
…
K/2−1

 if 
K
 is even) .

Highest frequency: The highest spatial frequency corresponds to the largest absolute mode index in that set.

For odd 
K
: 
mmax=
(K−1)/2

For even K
: 
mmax=K/2−1

The physical frequency in cycles per unit length is then

f_max=m_max/L
where L is the domain length.

Example:
If L=1
 and you request 
K=51 modes, the mode indices are 
−25…25. The highest frequency is 25 cycles per unit length.

Practical note:

The “highest frequency” is not the Nyquist frequency of a uniform grid — it’s the bandlimit set by your 
chosen number of modes.

If you want to evaluate at a frequency higher than this, you must increase 
K so that the mode set includes that frequency.

In MATLAB’s nufft(X,t,f), the f vector you pass must lie within the range of modes you have specified; otherwise, the transform will return zero or extrapolate outside the supported band 

Summary:
With 
K
 frequency modes, the highest frequency you can specify is

fmax
=
⌈
(
K
−
1
)
/
2
⌉
/L
for odd 
K
, or 
(K/2−1)/L
 for even 
K
, where 
L
 is the domain length. This is the bandlimit of your NUFFT evaluation  
