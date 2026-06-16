# Solving the 2D Poisson Equation with a Physics-Informed Neural Network (PINN)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/status-learning%2Fportfolio-success.svg)

A clean, well-documented implementation of a **Physics-Informed Neural Network (PINN)** that solves the 2D **Poisson equation** on the **unit disk** $\Omega = \{(x,y) : x^2 + y^2 \le 1\}$ — using **no training data inside the domain**. The network learns the solution purely from the **physics** (the PDE) and the **boundary conditions**.

> Inspired by [matteobonotto/Physics-informed-neural-networks](https://github.com/matteobonotto/Physics-informed-neural-networks), reorganized into a cleaner, better-documented and better-visualized walkthrough, with a few personal additions (residual map, training animation, exact-solution error).

---

## Table of Contents
- [The Problem](#the-problem)
- [How a PINN Solves It](#how-a-pinn-solves-it)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Method Details](#method-details)
- [What I Added Over the Original](#what-i-added-over-the-original)
- [Relation to the Laplace Project](#relation-to-the-laplace-project)
- [Ideas to Go Further](#ideas-to-go-further)
- [References](#references)
- [License](#license)

---

## The Problem

The **Poisson equation** is the generalization of the Laplace equation with a non-zero source term $f$. It models, e.g., the deflection of a loaded membrane, the electrostatic potential of a charge density, or steady-state diffusion with a source. We look for $u(x, y)$ such that:

$$\nabla^2 u = \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = -f \quad \text{inside } \Omega$$

$$u(x, y) = g(x, y) \quad \text{on the boundary } \partial\Omega$$

With a constant source $f = 1$ on the unit disk, the problem has a clean **analytical solution**:

$$u(x, y) = \frac{1}{4}\left(1 - x^2 - y^2\right)$$

which we use both as the boundary condition and as the ground truth to measure the PINN's error against.

---

## How a PINN Solves It

A neural network $u_\theta(x, y)$ is trained so that:

1. It **satisfies the PDE** ($\nabla^2 u + f \approx 0$) at random *collocation points* inside the disk — the physics is the supervision, no labels needed.
2. It **matches the prescribed values** on the boundary circle.

The second derivatives needed for the Laplacian are obtained *for free* via TensorFlow automatic differentiation (`tf.GradientTape`). The total loss combines both requirements:

$$\mathcal{L}(\theta) = \underbrace{\frac{1}{N_r}\sum_i \left|\nabla^2 u_\theta(x_i, y_i) + f\right|^2}_{\text{physics loss}} + \underbrace{\frac{1}{N_b}\sum_j \left|u_\theta(x_j, y_j) - g_j\right|^2}_{\text{boundary loss}}$$

Training uses a **manual loop** with a `train_step` compiled by `@tf.function` (faithful to the original notebook).

---

## Results

The PINN reaches a **relative $L^2$ error of about 0.27%** against the exact solution after 500 epochs.

| Metric | Value |
| --- | --- |
| MSE vs exact solution | ~2.4 x 10^-7 |
| Relative L2 error | ~0.27% |

The notebook produces:
- A **3-panel comparison**: PINN prediction, exact solution, absolute error
- A **3D surface** of the learned solution (a smooth cap over the disk)
- A **PDE-residual map** showing where the physics is least satisfied
- A **training animation** of the solution emerging epoch by epoch

<!-- Replace the path below once you commit the generated GIF -->
![Training evolution](figures/training_evolution_poisson.gif)

> Tip: run the notebook once, then commit the figure it generates (`figures/training_evolution_poisson.gif`) so it shows up here on GitHub.

---

## Repository Structure

```
pinn-poisson-2d/
├── README.md
├── requirements.txt
├── 02_PINN_Poisson.ipynb        # the full, documented walkthrough

```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/pinn-poisson-2d.git
cd pinn-poisson-2d

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

**Dependencies** (`requirements.txt`):

```
tensorflow>=2.10
numpy
scikit-learn
matplotlib
seaborn
pillow
```

> No external PDE solver is required: the Poisson problem on the disk has a known analytical solution, used directly as the reference. On **Google Colab** everything above is already available.

---

## Usage

Open the notebook and run all cells top to bottom:

```bash
jupyter notebook 02_PINN_Poisson.ipynb
```

The notebook is organized into clear sections: setup, reference solution, geometry, the PINN, training, results, diagnostics, training animation. Training 500 epochs takes a couple of minutes on CPU.

---

## Method Details

| Component | Choice |
| --- | --- |
| Framework | TensorFlow 2.x / Keras |
| Network | MLP, `2 -> [20] x 8 -> 1` |
| Activation | Swish |
| Initialization | He-normal |
| Precision | float64 (second derivatives are precision-sensitive) |
| Domain | Unit disk (collocation points masked inside the circle) |
| Collocation points | ~389 random interior points |
| Boundary points | 200 points around the unit circle |
| Optimizer | Adam (learning rate 1e-3) |
| Epochs | 500 |
| Training style | Manual loop with `train_step` + `@tf.function` |
| Loss | physics residual + boundary mismatch (1:1 weighting) |
| Source term | Constant, $f = 1$ |

**The PDE residual** is computed with nested `tf.GradientTape`s: the inner tape gives the first derivative, the outer tape differentiates again to obtain $u_{xx}$ and $u_{yy}$. The residual $r = u_{xx} + u_{yy} + f$ is zero for a perfect solution.

---

## What I Added Over the Original

1. **A clean 3-panel comparison** (prediction / exact / error) with a shared color scale, plus a 3D surface.
2. **A PDE-residual map** $|\nabla^2 u_\theta + f|$ that reveals *where* the physics is least satisfied — a diagnostic the original notebook does not show.
3. **A training animation** (snapshots every 25 epochs assembled into a GIF) so you can watch the PINN learn.
4. **A true error against the exact analytical solution** — no external solver needed, lighter and more rigorous.

The core method is faithful to the original: TensorFlow, nested `GradientTape` autodiff, swish + He-normal MLP, Adam optimizer, and the manual `train_step` training loop.

---

## Relation to the Laplace Project

This is the companion to my [2D Laplace PINN project](https://github.com/<your-username>/pinn-laplace-2d). Poisson generalizes Laplace by adding a source term $f$ (Laplace is the special case $f = 0$). The two projects also showcase the **two standard PINN training styles**:

- **Laplace project** — the Keras `.fit()` API with a custom loss.
- **Poisson project (this one)** — a manual training loop with `train_step` + `@tf.function`.

---

## Ideas to Go Further

- **Variable source term**: try a non-constant $f(x,y)$ (e.g. a Gaussian bump) and derive/plot the matching solution.
- **Loss balancing**: weight the boundary term and watch convergence change.
- **L-BFGS refinement** after Adam for a sharper minimum.
- **Adaptive collocation**: add points where the residual map is brightest.
- Move reusable functions into a `src/` package and import them, keeping the notebook as a clean narrative.

---

## References

1. M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations.* Journal of Computational Physics **378** (2019): 686-707.
2. M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics Informed Deep Learning (Part I): Data-driven Solutions of Nonlinear Partial Differential Equations.* arXiv:1711.10561 (2017).
3. M. Raissi, P. Perdikaris, G. E. Karniadakis. *Physics Informed Deep Learning (Part II): Data-driven Discovery of Nonlinear Partial Differential Equations.* arXiv:1711.10566 (2017).
4. Original inspiration: [matteobonotto/Physics-informed-neural-networks](https://github.com/matteobonotto/Physics-informed-neural-networks).

---

## License

Released under the MIT License. See `LICENSE` for details.
