<p align="center"><img src="assets/banner.svg" alt="Numerical Optimization" width="100%"></p>

<p align="center">
![python](https://img.shields.io/badge/python-3-3776AB) ![NumPy](https://img.shields.io/badge/NumPy-SciPy-013243) ![SymPy](https://img.shields.io/badge/SymPy-symbolic-3B5526) ![topic](https://img.shields.io/badge/topic-optimization-6b7785)
</p>

> **How do optimisers actually find a minimum?** Line searches and descent methods implemented from scratch, with their paths drawn on the contour plot.

## Highlights

- **Method comparison on Himmelblau's function** (four global minima): steepest descent, Newton's method and quasi-Newton BFGS from the same starting points
- **BFGS converges in 11 iterations**, and steepest descent needs more and zig-zags along the valley, which the plots show directly
- **Line searches from scratch:** Fibonacci search, bisection, Armijo backtracking and the strong Wolfe conditions
- **Linear algebra underneath:** Newton steps solved with an LDLᵀ factorisation, and Fletcher–Reeves and Polak–Ribière conjugate gradient

## Results

<table>
<tr>
<td width="50%"><img src="assets/bfgs_path.png" alt="BFGS path on the Himmelblau function"></td>
<td width="50%"><img src="assets/steepest_descent.png" alt="Steepest descent paths and function value per iteration"></td>
</tr>
<tr>
<td><img src="assets/newton_path.png" alt="Newton's method progression"></td>
<td><img src="assets/bfgs_exact_line_search.png" alt="BFGS with exact line search"></td>
</tr>
</table>

## Method map

```mermaid
flowchart LR
  A[Choose direction] --> B[Steepest descent]
  A --> C[Newton · LDLᵀ]
  A --> D[Quasi-Newton · BFGS]
  A --> E[Conjugate gradient<br/>FR · PR]
  B --> F[Choose step]
  C --> F
  D --> F
  E --> F
  F --> G[Exact · Fibonacci · bisection]
  F --> H[Inexact · Armijo · Wolfe]
```

## Files

| File | Contents | Run |
| --- | --- | --- |
| [unconstrained_optimization.ipynb](notebooks/unconstrained_optimization.ipynb) | Steepest descent, Newton and BFGS on the Himmelblau function | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/matildamigwi74-bit/Numerical-Optimization/blob/main/notebooks/unconstrained_optimization.ipynb) |
| [optimization_methods.py](notebooks/optimization_methods.py) | Fibonacci, bisection, Armijo, Newton with LDLᵀ, Wolfe line search, conjugate gradient | script |
| [wolfe_line_search.py](notebooks/wolfe_line_search.py) | Wolfe-condition line search | script |

## Run it

```bash
git clone https://github.com/matildamigwi74-bit/Numerical-Optimization.git
cd Numerical-Optimization
pip install -r requirements.txt
python notebooks/optimization_methods.py
```
