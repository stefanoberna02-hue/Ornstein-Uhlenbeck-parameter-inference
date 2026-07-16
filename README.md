# Parameter Inference for Stochastic Differential Equations

Collaborative course project completed for **MATH-450 — Numerical Integration of Stochastic Differential Equations** at **EPFL** during the **2025/2026 academic year**.

The project studies parameter inference for the Ornstein–Uhlenbeck process

$$
dX_t = -\alpha X_t\,dt + \sqrt{2\sigma}\,dW_t,
\qquad X_0 = x_0,
$$

where $\alpha>0$ is the drift coefficient, $\sigma>0$ is the diffusion coefficient, and $W_t$ is a standard Brownian motion.

The repository is organized as a portfolio copy of the original coursework. It contains the final report, the MATLAB implementation of the numerical experiments, and a representative result from the joint estimation of the two model parameters.

<p align="center">
  <img src="figures/q8_estimators_evolution.png" width="900"
       alt="Evolution of the drift and diffusion estimators as the number of observations increases">
</p>

<p align="center">
  <em>Evolution of the drift and diffusion estimators obtained from the nonlinear spectral estimating system. The dashed lines indicate the reference values α = 1 and σ = 1.</em>
</p>

## Project overview

The work combines analytical derivations with reproducible numerical experiments. The main topics are:

- exact solution, transition law, invariant measure, and covariance structure of the Ornstein–Uhlenbeck process;
- Euler–Maruyama discretization and verification of the invariant distribution;
- asymptotic bias of drift and diffusion estimators under discrete sampling;
- construction of improved estimating functions from eigenpairs of the infinitesimal generator;
- numerical verification of strong consistency and a central limit theorem;
- joint estimation of $\alpha$ and $\sigma$ through a nonlinear system solved with MATLAB.

## Repository structure

```text
.
├── figures/
│   └── q8_estimators_evolution.png
├── report/
│   └── parameter_inference_for_sdes.pdf
├── scripts/
│   ├── q2_invariant_measure.m
│   ├── q5_sampling_rate_bias.m
│   ├── q7_spectral_drift_estimator.m
│   └── q8_joint_parameter_estimation.m
├── src/
│   ├── euler_maruyama.m
│   └── save_figure.m
├── results/                  # Generated numerical tables
├── NOTICE.md
└── README.md
```

## Authors

- **Stefano Bernasconi**
- **Andrea Saporito**

The report and numerical experiments were developed collaboratively.

**Course instructor:** Prof. Fabio Nobile  
**Teaching assistant:** Riccardo Saporiti

## Requirements

- MATLAB R2022a or later;
- MATLAB Optimization Toolbox for `fsolve` in the joint-estimation experiment.

## Running the experiments

Run the scripts from the repository root or directly from the `scripts/` directory:

```matlab
run("scripts/q2_invariant_measure.m")
run("scripts/q5_sampling_rate_bias.m")
run("scripts/q7_spectral_drift_estimator.m")
run("scripts/q8_joint_parameter_estimation.m")
```

Each script resolves the project paths automatically. Generated figures are saved in `figures/`, while numerical summaries are written to `results/`.

## Report

The complete mathematical derivations and discussion of the numerical results are available in [`report/parameter_inference_for_sdes.pdf`](report/parameter_inference_for_sdes.pdf).
