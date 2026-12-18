# Work Log — PC-366 (Size-100 Petrov Droplet Quadrupole Mode & Emission Threshold)

1. **Problem & Verifier Inspection**
   - Reviewed the PC-366 problem specification, benchmark metadata (`problem.yaml`, `records.json`), and the 112-bit interval arithmetic verifier (`check.py`).
   - Identified the exact continuum mathematical formulation: Petrov's rescaled radial ODE $u'' = (2t - 6(u/r)^2 + 5(u/r)^3)u$ with $4\pi\int_0^\infty u^2 dr = 100$ and the symmetric $\ell = 2$ radial BdG pencil $K_2(w) y = 0$ on $[0, \infty)$.
   - Analyzed `check.py`'s certification mechanics: fixed 112-bit dyadic arithmetic (`SCALE = 2^112`), `STEP = 1/32`, `MATCH_RADIUS = 12`, `SPECTRAL_RADIUS = 24`, hardcoded `THRESHOLD_BOX = [0.309384637770, 0.309384637799]`, 24-character decimal JSON token limit without exponents, piecewise-affine potential envelopes, elementwise Poincare lower bound, FEM upper bound (Dirichlet at $r = 24$), and outward-rounded $2\times 2$ block Schur-complement elimination.

2. **Primary Literature Verification**
   - Opened arXiv abstract pages for `1506.08419`, `2010.14729`, `2007.06391`, `2409.16017`, `2603.17745` and verified Crossref metadata for `10.1103/physrevlett.120.235301`.
   - Downloaded and inspected the LaTeX e-print sources of Petrov (2015, `1506.08419`) and Wang, Liu, and Hu (2021, `2010.14729`):
     - Confirmed Petrov's self-evaporation window $20.1 < \tilde{N} < 94.2$, placing $N = 100$ just above the upper threshold where the quadrupole mode first drops below $-\mu$.
     - Confirmed Wang, Liu, and Hu compute $N = 100$ via 5th-order B-splines and plot Fig. 8 without reporting high-precision tabulated values or certified continuum intervals.

3. **First-Principles 55-Digit Continuum Solution (`mpmath`)**
   - Implemented bidirectional order-24 Taylor shooting ($[0, 0.25]$ origin power series, outward $0.25 \to 8$, inward $R_\infty \to 8$ from asymptotic exponential tail) with 3D Newton iteration for $(A, t, C)$.
   - Converged residuals to $1.3 \times 10^{-53}$, obtaining:
     - $A = 1.072423252992595128451384569252098777806\ldots$
     - $t = -\mu = 0.3093846377838715010566651040177204424289\ldots$
     - $C = 21.4898870717127395104653643066\ldots$
   - Computed energy components ($E_{\mathrm{kin}} = 16.702995\ldots$, $E_{\mathrm{MF}} = -87.247726\ldots$, $E_{\mathrm{LHY}} = 50.741598\ldots$, $E_{\mathrm{tot}} = -19.803134\ldots$) and $r_{\mathrm{rms}} = 2.660863\ldots$, confirming the exact 3D virial identity ($-1.50 \times 10^{-39}$) and chemical-potential identity ($-5.82 \times 10^{-40}$).
   - Implemented bidirectional order-24 Taylor propagation for the $\ell = 2$ BdG system matching the 2D regular origin subspace ($r^3$) to the 2D exact modified spherical Bessel decaying tail ($f_\kappa(r) = e^{-\kappa r}(1 + 3/(\kappa r) + 3/(\kappa r)^2)$ with $\kappa_\pm = \sqrt{2(t \mp w)}$) with inward Gram–Schmidt re-orthonormalization.
   - Found $\omega_2 = 0.2973825960165427768826126597149430939465\ldots$ and continuum binding gap $\Delta_2 = t - \omega_2 = 0.01200204176732872417405244430277734848234\ldots$, with $|R_\infty=50 - R_\infty=45| = 1.72 \times 10^{-39}$.

4. **Independent SciPy Finite-Difference Cross-Check**
   - Built an independent $N = 2000$, $R_{\max} = 40$ sparse finite-difference discretization of $K_\ell(w)$ for $\ell = 0, 1, 2, 3$.
   - Confirmed $\omega_2^{\mathrm{FD}} = 0.2973743348$ (within $-8.26 \times 10^{-6}$ of continuum) and provided numerical spectral support across $\ell = 0, 1, 2, 3$ at $w = 0.309$ (note: not a rigorous uniqueness proof on $[0, \infty)$; see item 7).

5. **112-Bit Validated Interval Certification & Exact Floor Bisection**
   - Implemented a self-contained 112-bit outward-rounded interval certifier in `solve_and_certify.py`.
   - Bisected in exact $2^{-112}$ units at benchmark resolution (`h = 1/32, R_match = 12, R_spec = 24`) to obtain the sharpest valid 24-character decimal intervals:
     - `mode = [0.2971784615855668690388, 0.2975860043947276703333]` (width `4.075428091608013e-4`, $24.5373\times$ sharper than $0.01$)
     - `emission = [0.3093846377699999999999, 0.3093846377990000000001]` (width `2.90000000002e-11`)
   - Also ran a higher-resolution independent 112-bit certificate (`h = 1/64, R_match = 16, R_spec = 36`, tail width $2^{-13}$), certifying $A \in [1.0724232529925950, 1.0724232529925953]$, $t \in [0.3093846377838713, 0.3093846377838717]$, and outward-rounded $\omega_2 \in [0.297334913674, 0.297430187948]$ (width $9.53 \times 10^{-5}$).

6. **Isolated Official Verification & Audit**
   - Verified `submission/frequencies.json` against a fresh isolated copy of `check.py` using `python3 -I` and saved verbatim stdout to `check_output.txt` (`valid=true`, `level="A"`, `milestone="L3"`, `improves_record=true`, `score=0.0004075428091608013`).
   - Verified that tightening any of the four endpoints inward by $10^{-22}$ causes `check.py` to reject (`valid=false`).
   - Cleaned all temporary/cache artifacts and audited all deliverable files for zero unintended path/identifier leaks.

7. **Post-review revision (addressing community review #2704)**
   - Replaced string slicing and nearest-float formatting in `solve_and_certify.py` (`main()`) with exact outward decimal rounding (`_fmt_outward`), updating `README.md` and `log.md` to outward-rounded bounds (`0.297430187948`, `0.012206176214`, `0.0120497242`).
   - Clarified that the SciPy finite-difference check on $[0, 40]$ at $w = 0.309$ is numerical evidence only, and credited community review #2704 (Xinglang Zhang & Zhiqing Cui) for the rigorous rational spectral-index uniqueness proof on our fine ground-state boxes; kept `submission/frequencies.json` byte-for-byte unchanged.
