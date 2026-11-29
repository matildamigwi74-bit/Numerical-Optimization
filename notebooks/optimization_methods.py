"""
=============================================================================
  NUMERICAL OPTIMIZATION METHODS — EXAM PREPARATION
  Covers: Fibonacci search, Bisection, Armijo LS, Newton's method (2D + LDLT),
          Linear system solvers, Wolfe LS, Conjugate Gradient (FR & PR)
=============================================================================
  Prerequisites:
      pip install numpy scipy matplotlib sympy
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import sympy as sym
from sympy import solvers
from scipy.linalg import ldl   # for LDLT decomposition (Problem 7)

# ─────────────────────────────────────────────────────────────────────────────
#  YOUR EXISTING TEST FUNCTIONS  (keep these — used throughout)
# ─────────────────────────────────────────────────────────────────────────────

# 1-D function: f(x) = exp(x) + exp(-2x)
f1  = lambda x: np.exp(x) + np.exp(-2*x)
df1 = lambda x: np.exp(x) - 2*np.exp(-2*x)
ddf1 = lambda x: np.exp(x) + 4*np.exp(-2*x)   # second derivative

x1_sym = sym.Symbol('x')
f1_sym  = sym.exp(x1_sym) + sym.exp(-2*x1_sym)
df1_sym = sym.diff(f1_sym, x1_sym)
solution1    = solvers.solve(df1_sym, x1_sym)
real_sol1    = [s for s in solution1 if s.is_real]
print(f"Analytical x* for f1: {float(real_sol1[0]):.6f}\n")

# 1-D function: f(x) = x² + 3x + 5
f2  = lambda x: x**2 + 3*x + 5
df2 = lambda x: 2*x + 3
ddf2 = lambda x: np.full_like(np.atleast_1d(x), 2.0).squeeze()   # constant 2

x2_sym = sym.Symbol('x')
f2_sym  = x2_sym**2 + 3*x2_sym + 5
df2_sym = sym.diff(f2_sym, x2_sym)
solution2 = solvers.solve(df2_sym, x2_sym)
print(f"Analytical x* for f2: {float(solution2[0]):.6f}\n")

# 2-D function: fm(x) = x1 - x2 + 2*x1*x2 + 2*x1² + x2²
# NOTE: here x is a length-2 numpy array, x[0]=x1, x[1]=x2
fm   = lambda x: x[0] - x[1] + 2*x[0]*x[1] + 2*x[0]**2 + x[1]**2
dfm  = lambda x: np.array([1 + 2*x[1] + 4*x[0],
                            -1 + 2*x[0] + 2*x[1]])
ddfm = lambda x: np.array([[4, 2],
                            [2, 2]])   # constant Hessian for this function

x1s, x2s = sym.symbols('x1 x2')
fm_sym    = x1s - x2s + 2*x1s*x2s + 2*x1s**2 + x2s**2
dfm_dx1   = sym.diff(fm_sym, x1s)
dfm_dx2   = sym.diff(fm_sym, x2s)
solutions_m = sym.solve([dfm_dx1, dfm_dx2], (x1s, x2s))
print(f"Stationary point for fm: {solutions_m}\n")


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER — test_single_method  (1-D: plots function + iterates)
# ─────────────────────────────────────────────────────────────────────────────

def test_single_method(G, f, df, ddf, testpts, startpt, a, b, res=300):
    """
    Test a 1-D optimization method G and visualize its iterates.

    Parameters
    ----------
    G        : method with signature G(f, df, ddf, x0, a, b, iter) -> x_iter
    f, df, ddf : objective, 1st and 2nd derivative
    testpts  : number of iterations to run
    startpt  : starting point x0
    a, b     : plot/search interval
    res      : number of points for plotting
    """
    X = np.linspace(a, b, res)
    Y = f(X)

    iterates = np.zeros(testpts)
    for k in range(1, testpts + 1):
        iterates[k-1] = G(f, df, ddf, startpt, a, b, k)

    plt.figure()
    plt.plot(X, Y, 'b-', label='f(x)')
    plt.scatter(iterates, f(iterates), color='red', zorder=5, label='iterates')
    plt.grid(True)
    plt.legend()
    plt.title("test_single_method")
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
#  HELPER — test_method  (2-D: contour + gradient path)
# ─────────────────────────────────────────────────────────────────────────────

def test_method(G, f, df, ddf, testpts, startpt, a, b, c, d, res=100):
    """
    Test a 2-D optimization method G and visualize its path on a contour plot.

    Parameters
    ----------
    G             : method with signature G(f, df, ddf, x0, iter) -> x_next
    f, df, ddf    : R²->R objective, gradient (returns length-2 array), Hessian
    testpts       : total number of points to plot (iterations = testpts-1)
    startpt       : [x0, y0] starting point
    a,b,c,d       : plot region [a,b] x [c,d]
    res           : grid resolution
    """
    X = np.linspace(a, b, res)
    Y = np.linspace(c, d, res)
    Z = np.array([[f(np.array([xi, yi])) for yi in Y] for xi in X])

    path = np.zeros((testpts, 2))
    path[0] = startpt
    for k in range(1, testpts):
        path[k] = G(f, df, ddf, np.array([path[k-1, 0], path[k-1, 1]]), 1)

    plt.figure()
    plt.contour(X, Y, Z.T, levels=100)
    plt.scatter(path[:, 0], path[:, 1], color='red', zorder=5)
    plt.plot(path[:, 0], path[:, 1], '-r', linewidth=1.5)
    plt.title("test_method (2-D path)")
    plt.show()


# =============================================================================
#  PROBLEM 1 — FIBONACCI SEARCH (unimodal, zero-order)
# =============================================================================
# KEY IDEA:
#   Like ternary/golden-section search, but the interval reduction at each
#   step uses Fibonacci numbers instead of a fixed ratio (1/3 or golden).
#   This is *optimal* for zero-order methods: it minimises the number of
#   function evaluations needed to shrink an interval to a given size.
#
#   Fibonacci numbers:  F(0)=1, F(1)=1, F(2)=2, F(3)=3, F(4)=5, ...
#   After n iterations the interval is reduced by factor F(n+2).
#   We place the two interior probes at:
#       x1 = a + F(n)   / F(n+2) * (b - a)
#       x2 = a + F(n+1) / F(n+2) * (b - a)
#   Then eliminate the worse third, exactly as in golden-section search.
# =============================================================================

def fibonacci_search(f, _, __, ___, a, b, iter):
    """
    Fibonacci unimodal search. Finds the minimiser of a unimodal f on [a,b].

    Signature matches test_single_method: (f, df, ddf, x0, a, b, iter)
    x0 is ignored — Fibonacci search only uses the interval [a,b].

    Returns the midpoint of the final interval (best estimate of minimiser).
    """
    # ── 1. Build Fibonacci sequence long enough ──────────────────────────────
    # We need F(iter+2) terms; generate iter+3 to be safe.
    fib = [1, 1]
    while len(fib) < iter + 3:
        fib.append(fib[-1] + fib[-2])
    # fib[k] is F(k) with F(0)=F(1)=1

    # ── 2. Initialise two interior probes ────────────────────────────────────
    n   = iter   # total remaining iterations
    xl, xr = a, b
    x1 = xl + fib[n - 1] / fib[n + 1] * (xr - xl)   # left  probe
    x2 = xl + fib[n]     / fib[n + 1] * (xr - xl)   # right probe
    f1v, f2v = f(x1), f(x2)

    # ── 3. Main loop ─────────────────────────────────────────────────────────
    for k in range(n - 1):                # we do n-1 eliminations
        remaining = n - 1 - k            # iterations left after this one
        if f1v < f2v:
            # Minimum is in [xl, x2]; discard right part
            xr  = x2
            x2, f2v = x1, f1v            # reuse left probe as new right
            # New left probe
            x1  = xl + fib[remaining - 1] / fib[remaining + 1] * (xr - xl)
            f1v = f(x1)
        else:
            # Minimum is in [x1, xr]; discard left part
            xl  = x1
            x1, f1v = x2, f2v            # reuse right probe as new left
            # New right probe
            x2  = xl + fib[remaining]   / fib[remaining + 1] * (xr - xl)
            f2v = f(x2)

    return (xl + xr) / 2.0   # midpoint = best estimate


# ── Quick test ────────────────────────────────────────────────────────────────
print("=== Problem 1: Fibonacci Search ===")
xstar_fib = fibonacci_search(f1, None, None, None, -2, 2, 20)
print(f"  Fibonacci search result: x* ≈ {xstar_fib:.6f}  (true ≈ {float(real_sol1[0]):.6f})\n")
test_single_method(fibonacci_search, f1, df1, ddf1, 20, 0.0, -2, 2)


# =============================================================================
#  PROBLEM 2 — BISECTION METHOD (first-order unimodal line search)
# =============================================================================
# KEY IDEA:
#   First-order means we use the DERIVATIVE (not just function values).
#   At the midpoint m of [a,b]:
#       • df(m) < 0  →  minimum is to the RIGHT  →  new interval [m, b]
#       • df(m) > 0  →  minimum is to the LEFT   →  new interval [a, m]
#       • df(m) = 0  →  m IS the minimiser
#   Convergence: interval halves every iteration → O(1/2^n) accuracy.
#   This is *faster* than ternary search (which reduces by 2/3 per step).
# =============================================================================

def bisection_search(f, df, _, __, a, b, iter):
    """
    Bisection unimodal line search using the first derivative.

    Requires f to be unimodal on [a,b] with df(a)<0 and df(b)>0.
    Returns the midpoint after `iter` bisections.
    """
    xl, xr = a, b
    for _ in range(iter):
        m = (xl + xr) / 2.0
        if df(m) < 0:
            xl = m        # minimum is right of m
        elif df(m) > 0:
            xr = m        # minimum is left of m
        else:
            return m      # exact zero found
    return (xl + xr) / 2.0


# ── Quick test ────────────────────────────────────────────────────────────────
print("=== Problem 2: Bisection Search ===")
xstar_bis = bisection_search(f1, df1, None, None, -2, 2, 30)
print(f"  Bisection result: x* ≈ {xstar_bis:.6f}  (true ≈ {float(real_sol1[0]):.6f})\n")
test_single_method(bisection_search, f1, df1, ddf1, 20, 0.0, -2, 2)


# =============================================================================
#  PROBLEM 3 — ARMIJO LINE SEARCH VISUALISATION  (R → R)
# =============================================================================
# KEY IDEA (Armijo / sufficient-decrease condition):
#   We want to find step length α > 0 such that
#       f(x0 + α) ≤ f(x0) + c · α · f'(x0)
#   where 0 < c < 1 controls how much "sufficient decrease" we require.
#   The separator line is:  L(α) = f(x0) + c · α · f'(x0)
#   Algorithm: start with α = α0, then multiply by ρ ∈ (0,1) until the
#              condition holds (backtracking).
#
#   Effect of parameters:
#     • Large c  → stricter condition → more backtracking → smaller step
#     • Small ρ  → faster backtracking → fewer iterations but coarser step
# =============================================================================

def armijo_ls(f, df, p, x0, alpha0, rho, c):
    """
    Armijo backtracking line search for a GENERAL direction p.

    Returns the accepted step length γ such that:
        f(x0 + γ*p) ≤ f(x0) + c * γ * df(x0)^T p
    """
    alpha = alpha0
    f0    = f(x0)
    slope = df(x0) * p          # directional derivative  (1-D: scalar)
    while f(x0 + alpha * p) > f0 + c * alpha * slope:
        alpha *= rho
    return alpha


def visualize_armijo(f, df, x0, alpha0=1.0, rho=0.5, c=0.2, direction=-1):
    """
    Visualize the Armijo line search for a R→R function.
    Shows: the objective f, the separator line, and all tested points.

    Parameters
    ----------
    direction : +1 or -1 (usually -1 for descent = negative gradient)
    """
    slope = df(x0) * direction   # directional derivative
    f0    = f(x0)

    # ── Collect all α values tested ──────────────────────────────────────────
    alphas_tested  = []
    alpha          = alpha0
    accepted_alpha = None
    for _ in range(50):                          # safety cap
        alphas_tested.append(alpha)
        if f(x0 + alpha * direction) <= f0 + c * alpha * slope:
            accepted_alpha = alpha
            break
        alpha *= rho

    # ── Plot ──────────────────────────────────────────────────────────────────
    a_vals = np.linspace(0, alpha0 * 1.2, 400)
    f_vals = np.array([f(x0 + a * direction) for a in a_vals])  # f along ray
    sep    = f0 + c * a_vals * slope                             # separator

    plt.figure(figsize=(10, 5))
    plt.plot(a_vals, f_vals, 'b-',  label='f(x0 + α·p)')
    plt.plot(a_vals, sep,    'g--', label=f'Separator: f0 + c·α·f\'(x0)  [c={c}]')
    plt.axhline(f0, color='gray', linestyle=':')

    xs = [x0 + a * direction for a in alphas_tested]
    ys = [f(x) for x in xs]
    plt.scatter(alphas_tested, ys, color='red', zorder=5, label='Tested α values')

    if accepted_alpha is not None:
        plt.scatter([accepted_alpha], [f(x0 + accepted_alpha * direction)],
                    color='green', s=150, zorder=6, marker='*',
                    label=f'Accepted α={accepted_alpha:.4f}')

    plt.xlabel('Step length α')
    plt.title(f'Armijo LS  |  c={c}, ρ={rho}, x0={x0}')
    plt.legend(); plt.grid(True); plt.show()

    # ── Compare different (c, ρ) combinations ────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Armijo LS — effect of c and ρ')
    combos = [(0.01, 0.9), (0.4, 0.9), (0.01, 0.3), (0.4, 0.3)]
    for ax, (ci, ri) in zip(axes.flat, combos):
        a_arr = np.linspace(0, alpha0 * 1.2, 400)
        fv    = np.array([f(x0 + a * direction) for a in a_arr])
        sv    = f0 + ci * a_arr * slope
        ax.plot(a_arr, fv, 'b-')
        ax.plot(a_arr, sv, 'g--', label=f'c={ci}')

        a = alpha0
        pts = []
        for _ in range(50):
            pts.append(a)
            if f(x0 + a * direction) <= f0 + ci * a * slope:
                break
            a *= ri
        ax.scatter(pts, [f(x0 + a * direction) for a in pts],
                   color='red', zorder=5)
        ax.set_title(f'c={ci}, ρ={ri}  ({len(pts)} steps)')
        ax.grid(True)
    plt.tight_layout(); plt.show()


# ── Quick test ────────────────────────────────────────────────────────────────
print("=== Problem 3: Armijo LS Visualisation ===")
visualize_armijo(f1, df1, x0=1.0, alpha0=1.0, rho=0.5, c=0.2, direction=-1)


# =============================================================================
#  PROBLEM 4 — NEWTON'S METHOD WITH 3-D SURFACE + TAYLOR APPROXIMATIONS
# =============================================================================
# KEY IDEA (Newton's method in R²):
#   At each step, approximate f around current point xk with its 2nd-order
#   Taylor polynomial (a quadratic/paraboloid), then jump to that paraboloid's
#   minimum:
#       x_{k+1} = x_k  −  H(x_k)^{-1} · ∇f(x_k)
#   where H = Hessian.  If H is positive definite the step is a descent.
#   Here we do NO line search and NO positive-definite correction.
#
#   Taylor 2nd-order around x0:
#       T(x) = f(x0) + ∇f(x0)·(x-x0) + ½(x-x0)ᵀ H(x0) (x-x0)
# =============================================================================

def newton_noLS(f, df, ddf, x0, iter=1):
    """
    One step of Newton's method (no line search, no correction).
    Returns x_{k+iter}.
    """
    x = x0.copy()
    for _ in range(iter):
        g = df(x)
        H = ddf(x)
        x = x - np.linalg.solve(H, g)   # x - H^{-1} g
    return x


def plot_newton_3d(f, df, ddf, x0, steps=5, xlim=(-3,3), ylim=(-3,3), res=60):
    """
    Plot f as a 3-D surface and its 2nd-order Taylor approximation at each
    Newton step.  One combined figure per step.
    """
    xs = np.linspace(xlim[0], xlim[1], res)
    ys = np.linspace(ylim[0], ylim[1], res)
    Xg, Yg = np.meshgrid(xs, ys)
    # Evaluate f on grid
    Zf = np.array([[f(np.array([xi, yi])) for xi in xs] for yi in ys])

    x_cur = x0.copy()
    history = [x_cur.copy()]

    for step in range(steps):
        g   = df(x_cur)
        H   = ddf(x_cur)
        f0  = f(x_cur)

        # ── 2nd-order Taylor surface ─────────────────────────────────────────
        Zt = np.zeros_like(Zf)
        for i, yi in enumerate(ys):
            for j, xi in enumerate(xs):
                d  = np.array([xi, yi]) - x_cur
                Zt[i, j] = f0 + g @ d + 0.5 * d @ H @ d

        fig = plt.figure(figsize=(14, 5))
        fig.suptitle(f'Newton step {step+1}  |  xk = ({x_cur[0]:.3f}, {x_cur[1]:.3f})')

        # ── Left: 3-D view ──────────────────────────────────────────────────
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.plot_surface(Xg, Yg, Zf,  alpha=0.5, cmap='Blues')
        ax1.plot_surface(Xg, Yg, Zt,  alpha=0.5, cmap='Reds')
        ax1.scatter(*x_cur, f(x_cur), color='black', s=60, zorder=5)
        ax1.set_title('Blue=f,  Red=Taylor'); ax1.set_xlabel('x1'); ax1.set_ylabel('x2')

        # ── Right: contour view ─────────────────────────────────────────────
        ax2 = fig.add_subplot(122)
        ax2.contour(Xg, Yg, Zf, levels=30, cmap='Blues', alpha=0.7)
        ax2.contour(Xg, Yg, Zt, levels=30, cmap='Reds',  alpha=0.7)
        for h in history:
            ax2.scatter(h[0], h[1], color='green', zorder=5, s=50)
        if len(history) > 1:
            hpath = np.array(history)
            ax2.plot(hpath[:,0], hpath[:,1], 'g-o', linewidth=1.5)
        ax2.set_title('Contour + path'); ax2.set_xlabel('x1'); ax2.set_ylabel('x2')

        plt.tight_layout(); plt.show()

        # ── Newton step ──────────────────────────────────────────────────────
        x_next = x_cur - np.linalg.solve(H, g)
        x_cur  = x_next
        history.append(x_cur.copy())

    print(f"Newton (no LS) result: x* ≈ {x_cur}")


# ── Quick test ────────────────────────────────────────────────────────────────
print("=== Problem 4: Newton 3-D + Taylor ===")
plot_newton_3d(fm, dfm, ddfm, x0=np.array([2.0, 2.0]), steps=4,
               xlim=(-3, 3), ylim=(-3, 3))


# =============================================================================
#  PROBLEM 5 — SOLVE Ax = b WITH GRADIENT DESCENT
# =============================================================================
# KEY IDEA:
#   Solving Ax = b is equivalent to minimising
#       φ(x) = ½ xᵀ(AᵀA)x − (Aᵀb)·x       (works for ANY invertible A)
#   because ∇φ(x) = AᵀAx − Aᵀb = Aᵀ(Ax − b) = 0 iff Ax = b.
#
#   For POSITIVE DEFINITE A we can instead minimise
#       φ_pd(x) = ½ xᵀAx − b·x
#   ∇φ_pd = Ax − b.  This is nicer (no AᵀA needed).
#
#   EXACT LINE SEARCH (closed form, no Armijo needed!):
#   In the direction p = −∇φ the exact step is:
#       γ = (pᵀp) / (pᵀ M p)
#   where M = AᵀA (general) or M = A (positive definite).
#   Derivation: minimise φ(x + γp) over γ analytically.
# =============================================================================

def solve_linear_gd(A, b, x0=None, tol=1e-10, max_iter=10000):
    """
    Solve Ax = b for ANY invertible A using gradient descent on φ(x)=½‖Ax-b‖².

    Uses exact line search (closed-form step) — no Armijo needed.

    Parameters
    ----------
    A        : (n,n) invertible matrix
    b        : (n,) right-hand side
    x0       : initial guess (zeros if None)
    tol      : stop when ‖residual‖ < tol
    max_iter : maximum iterations

    Returns
    -------
    x        : approximate solution
    residuals: list of ‖Ax-b‖ per iteration
    """
    n   = len(b)
    x   = np.zeros(n) if x0 is None else x0.copy()
    At  = A.T
    AtA = At @ A
    Atb = At @ b

    residuals = []
    for _ in range(max_iter):
        grad = AtA @ x - Atb          # ∇φ = AᵀAx − Aᵀb
        res_norm = np.linalg.norm(A @ x - b)
        residuals.append(res_norm)
        if res_norm < tol:
            break
        p      = -grad                 # steepest descent direction
        # Exact step: minimise φ(x+γp) analytically
        Mp     = AtA @ p               # M = AᵀA
        denom  = p @ Mp
        if abs(denom) < 1e-14:
            break
        gamma  = (p @ p) / denom
        x      = x + gamma * p

    return x, residuals


def solve_linear_gd_pd(A, b, x0=None, tol=1e-10, max_iter=10000):
    """
    Solve Ax = b for SYMMETRIC POSITIVE DEFINITE A using GD on φ(x)=½xᵀAx-bᵀx.

    Uses exact closed-form step γ = (pᵀp) / (pᵀAp).
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.copy()
    residuals = []
    for _ in range(max_iter):
        r = b - A @ x                  # negative gradient = residual
        res_norm = np.linalg.norm(r)
        residuals.append(res_norm)
        if res_norm < tol:
            break
        p     = r                      # descent direction = residual
        Ap    = A @ p
        gamma = (p @ p) / (p @ Ap)    # exact step
        x     = x + gamma * p

    return x, residuals


# ── Quick test ────────────────────────────────────────────────────────────────
print("=== Problem 5: Linear Solver (GD) ===")
np.random.seed(0)
n = 5
# General invertible A
A_gen = np.random.randn(n, n)
b_vec = np.random.randn(n)
x_true = np.linalg.solve(A_gen, b_vec)
x_gd, res_gd = solve_linear_gd(A_gen, b_vec, max_iter=5000)
print(f"  GD solution error (general A): {np.linalg.norm(x_gd - x_true):.2e}")

# Symmetric positive definite A (use A = M^T M)
M      = np.random.randn(n, n)
A_pd   = M.T @ M + n * np.eye(n)     # guaranteed SPD
b_pd   = np.random.randn(n)
x_true_pd = np.linalg.solve(A_pd, b_pd)
x_pd, res_pd = solve_linear_gd_pd(A_pd, b_pd, max_iter=5000)
print(f"  GD solution error (PD A):      {np.linalg.norm(x_pd - x_true_pd):.2e}\n")

plt.figure()
plt.semilogy(res_gd, label='GD general A')
plt.semilogy(res_pd, label='GD PD A')
plt.xlabel('Iteration'); plt.ylabel('‖Ax-b‖'); plt.title('Problem 5: Residual convergence')
plt.legend(); plt.grid(True); plt.show()


# =============================================================================
#  PROBLEM 6 — WOLFE CONDITIONS LINE SEARCH
# =============================================================================
# KEY IDEA:
#   The Wolfe conditions add a CURVATURE condition on top of Armijo:
#       1) Sufficient decrease (Armijo):  f(x+αp) ≤ f(x) + c1·α·∇f(x)ᵀp
#       2) Curvature condition:           ∇f(x+αp)ᵀp ≥ c2·∇f(x)ᵀp
#   Condition 2 prevents α from being too small (ensures we make good progress).
#   Typically c1 ∈ (0,0.5),  c2 ∈ (c1,1).
#
#   ALGORITHM (zoom-based):
#   Phase 1 — bracket: expand α until Armijo violated or function increased.
#   Phase 2 — zoom:    bisect the bracket until both Wolfe conditions hold.
# =============================================================================

def wolfe_ls(f, df, p, x0, alpha0=1.0, c1=0.01, c2=0.9, max_iter=50):
    """
    Wolfe conditions line search.

    Returns step length α satisfying both Wolfe conditions.

    Parameters
    ----------
    p    : search direction (must satisfy df(x0)·p < 0 for descent)
    c1   : Armijo constant (0 < c1 < 0.5)
    c2   : curvature constant (c1 < c2 < 1)
    """
    f0    = f(x0)
    g0    = np.atleast_1d(df(x0))    # support both scalar and vector x0
    p_arr = np.atleast_1d(p)
    slope = float(g0 @ p_arr)        # directional derivative at x0

    alpha_prev = 0.0
    alpha      = alpha0
    f_prev     = f0

    def fval(a):
        return f(x0 + a * p)
    def gval(a):
        return float(np.atleast_1d(df(x0 + a * p)) @ p_arr)

    # ── Phase 1: find bracket [alpha_lo, alpha_hi] ───────────────────────────
    alpha_lo, alpha_hi = 0.0, None
    for _ in range(max_iter):
        fa = fval(alpha)
        # Armijo violated OR function increased → bracket found
        if fa > f0 + c1 * alpha * slope or (alpha_prev > 0 and fa >= f_prev):
            alpha_hi = alpha
            break
        # Curvature condition satisfied AND not going downhill → done
        ga = gval(alpha)
        if abs(ga) <= -c2 * slope:
            return alpha             # both Wolfe conditions satisfied
        if ga >= 0:
            alpha_hi = alpha_prev
            alpha_lo = alpha
            break
        alpha_prev = alpha
        f_prev     = fa
        alpha     *= 2.0             # expand

    if alpha_hi is None:
        return alpha                 # best we found

    # ── Phase 2: zoom into [alpha_lo, alpha_hi] ──────────────────────────────
    for _ in range(max_iter):
        alpha = (alpha_lo + alpha_hi) / 2.0   # bisect
        fa    = fval(alpha)
        if fa > f0 + c1 * alpha * slope or fa >= fval(alpha_lo):
            alpha_hi = alpha
        else:
            ga = gval(alpha)
            if abs(ga) <= -c2 * slope:
                return alpha         # both Wolfe conditions satisfied ✓
            if ga * (alpha_hi - alpha_lo) >= 0:
                alpha_hi = alpha_lo
            alpha_lo = alpha

    return alpha


def grad_descent_wolfe(f, df, _, x0, iter):
    """
    Gradient descent with Wolfe line search. (replaces Armijo in grad_descent)
    """
    x = x0.copy()
    for _ in range(iter):
        p     = -df(x)
        gamma = wolfe_ls(f, df, p, x, alpha0=1.0, c1=0.01, c2=0.9)
        x     = x + gamma * p
    return x


# ── Quick test ────────────────────────────────────────────────────────────────
print("=== Problem 6: Wolfe LS ===")
x_wolfe = grad_descent_wolfe(fm, dfm, None, np.array([2.0, 2.0]), 30)
print(f"  GD+Wolfe result: x* ≈ {x_wolfe}  (true: {solutions_m})\n")
test_method(grad_descent_wolfe, fm, dfm, ddfm, 15, [2.0, 2.0], -3, 3, -3, 3)


# =============================================================================
#  HELPER — ARMIJO (vector version, used in grad_descent and Newton below)
# =============================================================================

def armijo_ls_vec(f, df, p, x0, alpha0=1.0, rho=0.5, c=0.2):
    """Armijo backtracking for vector x0 and descent direction p."""
    alpha = alpha0
    f0    = f(x0)
    slope = float(np.atleast_1d(df(x0)) @ np.atleast_1d(p))
    while f(x0 + alpha * p) > f0 + c * alpha * slope:
        alpha *= rho
    return alpha


def grad_descent(f, df, _, x0, iter):
    """Standard gradient descent with Armijo line search (vector version)."""
    x = x0.copy()
    for _ in range(iter):
        p     = -df(x)
        gamma = armijo_ls_vec(f, df, p, x)
        x     = x + gamma * p
    return x


# =============================================================================
#  PROBLEM 7 — NEWTON WITH LDLT POSITIVE-DEFINITE CORRECTION
# =============================================================================
# KEY IDEA:
#   Newton's method requires the Hessian H to be POSITIVE DEFINITE to
#   guarantee a descent direction p = -H^{-1} g.
#   If H has negative or near-zero eigenvalues, we fix it via LDLᵀ:
#       H = L D Lᵀ   (L lower triangular, D diagonal)
#   Then replace each d_ii in D with max(d_ii, δ) (δ small positive constant).
#   Result: H_mod = L D_mod Lᵀ is positive definite → safe Newton step.
#
#   scipy.linalg.ldl computes L, D, permutation for general symmetric H.
# =============================================================================

def newton_ldlt(f, df, ddf, x0, iter, delta=1e-3):
    """
    Newton's method with LDLᵀ positive-definite Hessian correction.

    Parameters
    ----------
    delta : minimum allowed diagonal value in D (replaces negatives/zeros)
    """
    x = x0.copy()
    for _ in range(iter):
        g = df(x)
        H = ddf(x)

        # ── LDLᵀ decomposition ───────────────────────────────────────────────
        # scipy returns: L (lower), D (block-diag), perm
        # For simplicity we symmetrize and use the decomposition
        H_sym = 0.5 * (H + H.T)          # ensure exact symmetry
        L, D_blk, perm = ldl(H_sym)

        # ── Extract diagonal and correct it ──────────────────────────────────
        # D_blk can have 1x1 and 2x2 blocks; we only fix the 1x1 entries here
        D_fixed = D_blk.copy()
        for i in range(D_fixed.shape[0]):
            if D_fixed[i, i] < delta:
                D_fixed[i, i] = delta    # clamp to δ

        # ── Rebuild corrected Hessian ─────────────────────────────────────────
        H_mod = L @ D_fixed @ L.T
        # Undo permutation
        inv_perm             = np.argsort(perm)
        H_mod_unpermuted     = H_mod[np.ix_(inv_perm, inv_perm)]

        # ── Newton step ──────────────────────────────────────────────────────
        p = np.linalg.solve(H_mod_unpermuted, -g)

        # ── Armijo line search to be safe ────────────────────────────────────
        gamma = armijo_ls_vec(f, df, p, x)
        x     = x + gamma * p

    return x


# ── Quick test ────────────────────────────────────────────────────────────────
print("=== Problem 7: Newton + LDLᵀ correction ===")
x_ldlt = newton_ldlt(fm, dfm, ddfm, np.array([2.0, 2.0]), iter=20)
print(f"  Newton LDLᵀ result: x* ≈ {x_ldlt}  (true: {solutions_m})\n")
test_method(newton_ldlt, fm, dfm, ddfm, 10, [2.0, 2.0], -3, 3, -3, 3)


# =============================================================================
#  PROBLEM 8 — POLAK–RIBIÈRE CONJUGATE GRADIENT
# =============================================================================
# KEY IDEA (Conjugate Gradient — nonlinear):
#   Standard gradient descent wastes work by repeatedly moving along similar
#   directions.  Conjugate gradient builds "conjugate" directions that don't
#   interfere with each other.
#
#   Fletcher-Reeves (FR) update:
#       β_FR = ‖∇f(x_k)‖² / ‖∇f(x_{k-1})‖²
#
#   Polak-Ribière (PR) update (often better in practice):
#       β_PR = ∇f(x_k)·(∇f(x_k) − ∇f(x_{k-1})) / ‖∇f(x_{k-1})‖²
#       β_PR⁺ = max(β_PR, 0)   ← ensures restart when direction deteriorates
#
#   Direction update:  p_k = -∇f(x_k) + β · p_{k-1}
#   Line search gives step γ_k, then x_{k+1} = x_k + γ_k p_k.
# =============================================================================

def polak_ribiere_cg(f, df, _, x0, iter):
    """
    Polak-Ribière conjugate gradient method (nonlinear, uses Armijo LS).

    Returns x after `iter` iterations.
    """
    x    = x0.copy()
    g    = df(x)
    p    = -g                             # first direction = steepest descent

    for k in range(iter):
        gamma = armijo_ls_vec(f, df, p, x, alpha0=1.0)
        x_new = x + gamma * p
        g_new = df(x_new)

        # ── Polak-Ribière β ──────────────────────────────────────────────────
        g_norm_sq = g @ g
        if g_norm_sq < 1e-16:
            break                         # gradient is zero → converged
        beta_pr = (g_new @ (g_new - g)) / g_norm_sq
        beta    = max(beta_pr, 0.0)       # PR+ : reset if direction deteriorates

        p = -g_new + beta * p             # new conjugate direction
        x, g = x_new, g_new

    return x


# ── Quick test ────────────────────────────────────────────────────────────────
print("=== Problem 8: Polak-Ribière CG ===")
x_pr = polak_ribiere_cg(fm, dfm, None, np.array([2.0, 2.0]), 30)
print(f"  PR-CG result: x* ≈ {x_pr}  (true: {solutions_m})\n")
test_method(polak_ribiere_cg, fm, dfm, ddfm, 15, [2.0, 2.0], -3, 3, -3, 3)


# =============================================================================
#  PROBLEM 9 — SOLVE Ax = b WITH CONJUGATE GRADIENT (SPD A)
# =============================================================================
# KEY IDEA:
#   For SYMMETRIC POSITIVE DEFINITE A, the quadratic objective
#       φ(x) = ½ xᵀAx − bᵀx
#   has a UNIQUE global minimum at x* = A^{-1}b (the solution of Ax=b).
#
#   The CG method applied to this quadratic is the CLASSICAL linear CG.
#   Key properties:
#     • Exact step: γ_k = (r_kᵀ r_k) / (p_kᵀ A p_k)   where r_k = b − Ax_k
#     • Conjugate directions: p_kᵀ A p_j = 0 for k ≠ j
#     • FINITE TERMINATION: converges in at most n steps (n = matrix size)
#       because in exact arithmetic the n conjugate directions span R^n.
#     • No outer line search needed — the step is computed in closed form!
#
#   Algorithm:
#       r_0 = b − Ax_0,  p_0 = r_0
#       γ_k = (r_kᵀ r_k) / (p_kᵀ A p_k)
#       x_{k+1} = x_k + γ_k p_k
#       r_{k+1} = r_k − γ_k A p_k
#       β_k     = (r_{k+1}ᵀ r_{k+1}) / (r_kᵀ r_k)
#       p_{k+1} = r_{k+1} + β_k p_k
# =============================================================================

def solve_linear_cg(A, b, x0=None, tol=1e-12):
    """
    Solve Ax = b for SYMMETRIC POSITIVE DEFINITE A using the classical
    Conjugate Gradient method.

    Terminates in at most n steps (exact arithmetic), or when ‖r‖ < tol.

    Parameters
    ----------
    A   : (n,n) symmetric positive definite matrix
    b   : (n,) right-hand side
    x0  : initial guess (zeros if None)
    tol : convergence tolerance on residual norm

    Returns
    -------
    x         : solution
    residuals : list of ‖r_k‖ = ‖b − Ax_k‖ per iteration
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.copy()

    r   = b - A @ x        # initial residual  r_0
    p   = r.copy()          # initial direction p_0 = r_0
    rs  = r @ r             # ‖r_0‖²

    residuals = [np.sqrt(rs)]

    for _ in range(n):     # at most n iterations for exact termination
        if np.sqrt(rs) < tol:
            break
        Ap    = A @ p
        gamma = rs / (p @ Ap)          # exact step length (no line search!)
        x     = x + gamma * p          # update solution
        r     = r - gamma * Ap         # update residual (avoids re-computing A@x)
        rs_new = r @ r
        beta  = rs_new / rs            # CG β
        p     = r + beta * p           # new conjugate direction
        rs    = rs_new
        residuals.append(np.sqrt(rs))

    return x, residuals


# ── Quick test ────────────────────────────────────────────────────────────────
print("=== Problem 9: Linear CG (SPD) ===")
M       = np.random.randn(n, n)
A_spd   = M.T @ M + n * np.eye(n)     # guaranteed SPD
b_spd   = np.random.randn(n)
x_true_spd = np.linalg.solve(A_spd, b_spd)
x_cg, res_cg = solve_linear_cg(A_spd, b_spd)
print(f"  CG solution error: {np.linalg.norm(x_cg - x_true_spd):.2e}")
print(f"  Converged in {len(res_cg)} iterations (n={n})\n")

# Compare CG vs GD on SPD problem
_, res_gd_spd = solve_linear_gd_pd(A_spd, b_spd, max_iter=500)
plt.figure()
plt.semilogy(res_cg,     label=f'CG  (converges in ≤{n} steps)')
plt.semilogy(res_gd_spd, label='GD  (slow convergence)')
plt.xlabel('Iteration'); plt.ylabel('‖r_k‖')
plt.title('Problem 9: CG vs GD for SPD system')
plt.legend(); plt.grid(True); plt.show()


# =============================================================================
#  COMBINED DEMO — compare all methods on fm (2-D quadratic)
# =============================================================================
print("=== Combined demo on fm (2-D) ===")
x_start = np.array([2.0, 2.0])

methods = {
    "GD + Armijo"    : lambda: grad_descent(fm, dfm, None, x_start, 50),
    "GD + Wolfe"     : lambda: grad_descent_wolfe(fm, dfm, None, x_start, 50),
    "Newton (no LS)" : lambda: newton_noLS(fm, dfm, ddfm, x_start, 10),
    "Newton + LDLᵀ"  : lambda: newton_ldlt(fm, dfm, ddfm, x_start, 10),
    "Polak-Ribière"  : lambda: polak_ribiere_cg(fm, dfm, None, x_start, 50),
}

for name, method in methods.items():
    result = method()
    print(f"  {name:20s}: x* ≈ {result}")

print(f"\n  True minimum: {solutions_m}")
