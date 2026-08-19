# TemperedSMC.jl

A Julia implementation of Sequential Monte Carlo (SMC) samplers for Bayesian
inference and model comparison, built around three orthogonal, pluggable
interfaces: **distribution sequences** (e.g. tempering schedules), **MCMC
kernels** (for particle rejuvenation), and **metric estimators** (for
preconditioning those kernels). It provides both the traditional tempered
particle filter and the waste-free variant of Dau and Chopin, a collection of
adaptive MCMC kernels, and automatic temperature scheduling via the
conditional effective sample size.

This is a research package developed as part of PhD work; the API may change
without notice.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/AxLamelas/TemperedSMC.jl")
```

## Quick start

```julia
using TemperedSMC
using Distributions
import LogDensityProblems as LD

# A LogDensityProblems-compatible target: e.g. a Bayesian model's posterior.
# `ref_logdensity` is the "path start" (typically the prior), and the sequence
# multiplies it by an increasingly weighted likelihood (or any other density
# ratio) as β goes from 0 to 1.
target_loglik = ...          # implements LD.logdensity / logdensity_and_gradient
prior = MvNormal(zeros(d), I)

seq = AdaptiveTempering(target_loglik; α = 0.8)   # CESS target for the β schedule
initial_samples = rand(prior, n_particles)         # d × n_particles matrix

result = smc(seq, prior, initial_samples;
             mcmc_kernel = MALA(),
             store_trace = false)

result.samples        # d × n_particles final particle matrix
result.W               # normalized importance weights
result.log_evidence    # log marginal likelihood estimate
result.acceptance_rate
```

Swap `smc` for `waste_free_smc` to use the waste-free variant (Dau & Chopin,
2022), which reuses every intermediate MCMC state rather than only the last
one per chain, improving sample efficiency at a fixed computational budget:

```julia
result = waste_free_smc(seq, prior, initial_samples; mcmc_kernel = MALA())
```

## Architecture

The package composes three independent interfaces, so that any distribution
sequence can be combined with any MCMC kernel and any metric estimator.

### 1. Distribution sequences (`src/sequences/`)

An `AbstractDistributionSequence` defines an ordered family of distributions to
traverse (from a reference/base distribution towards the target), together with
an `AbstractSequenceState{T}` tracking progress (e.g. the current tempering
`β`). The general SMC algorithm — reweighting, resampling, evidence
accumulation only at resampling steps (eq. 10.3) — follows Chopin &
Papaspiliopoulos (2020).

- `AdaptiveTempering`: standard geometric tempering path, `β: 0 → 1`, with the
  next `β` chosen by bisection on the conditional effective sample size (CESS),
  targeting `α` (Zhou, Johansen & Aston, 2016).
- `KLAdaptiveTempering`: alternative schedule (original to this package) that
  bounds an approximate KL-divergence step between consecutive tempered
  distributions instead of the CESS.

### 2. MCMC kernels (`src/mcmc/`)

An `AbstractMCMCKernel{G}` rejuvenates particles at each tempering step, and is
parametrized by `Val{G}` indicating whether it needs target gradients.
`AbstractIndividualKernel{G}` operates on one particle at a time;
`AbstractPopulationKernel{G}` operates on the whole population at once
(individual kernels are automatically wrapped into a `PopulationKernel` for
batched/parallel execution inside `smc`/`waste_free_smc`).

Available kernels:

| Kernel | Gradient | Notes / reference |
|---|---|---|
| `RWMH` | no | Random-walk Metropolis-Hastings |
| `MALA` | yes | Metropolis-adjusted Langevin algorithm |
| `ULA` | yes | Unadjusted Langevin algorithm |
| `SliceSampling` | no | Stepping-out/shrinkage slice sampler (Neal, 2003) |
| `PathDelayedRejection` | no | Delayed-rejection MH with shrinking proposals (Green & Mira, 2001) |
| `DifferentialEvo` | no | Differential Evolution MCMC with snooker update (ter Braak, 2006; ter Braak & Vrugt, 2008) |
| `FisherMALA` | yes | MALA preconditioned by a recursive empirical-Fisher estimate, Robbins-Monro step size (Titsias, 2023; Andrieu & Thoms, 2008) |
| `FisherULA` | yes | Unadjusted counterpart of `FisherMALA` |
| `AutoStepMALA` / `AutoStepRWMH` | yes / no | Locally, geometrically adapted step size per proposal (Liu, Surjanovic, Biron-Lattes, Bouchard-Côté & Campbell, 2024) |

### 3. Metric estimators (`src/metric_estimators.jl`)

An `AbstractMetric` estimates a covariance (or per-particle covariances) from
the current particle population, used to precondition/scale the MCMC kernels
via `init_kernel_state`.

- `IdentityMetric`, `FixedMetric`: constant metrics.
- `ParticleCov`, `ParticleVar`: empirical (co)variance of the weighted particles.
- `KernelCov`: position-dependent covariance in an RBF feature space (Kernel
  Adaptive Metropolis-Hastings; Sejdinovic, Strathmann, Garcia, Andrieu &
  Gretton, 2014).
- `EmpiricalFisher`, `DiagEmpiricalFisher`: inverse empirical Fisher
  information from particle gradients, the optimal Langevin preconditioner
  (Titsias, 2023).
- `ParticleRepresentation`: passes through the raw particle set (for kernels
  that need it directly, e.g. `DifferentialEvo`).

### Kernel-parameter adaptation (`src/mcmc/kernel_parameters.jl`)

An `AbstractKernelParameters` strategy adapts the scalar scale/step-size fed to
kernels between tempering steps, based on the realized chains.

- `ScaleAdaptation`: resamples each particle's scale from a mixture of Gamma
  distributions weighted by a Rao-Blackwellized estimate of expected squared
  jump distance (Fearnhead & Taylor, 2013).
- `FixedScale`: constant scale, no adaptation.

### Resampling (`src/resampling.jl`)

`AbstractResampler` implementations: `MultinomialResampler`,
`ResidualResampler` (default), `StratifiedResampler`, `SystematicResampler`,
and `SSPResampler` (Srinivasan Sampling Process; Gerber, Chopin & Whiteley,
2019), adapted from AdvancedPS.jl.

### Supporting components

- `src/utils.jl`: `FullLogDensity` (product of the reference and multiplying
  densities), `MetaNumber` (tracks metadata such as the pre-tempering
  log-density alongside a plain scalar), `stabilized_map` (type-stable wrapper
  around a user-supplied `map_func`, enabling e.g. `pmap`/distributed
  execution), `ensure_posdef`/`ensure_posdef_and_invert` (hybrid
  eigendecomposition-based Cholesky for numerically stable, condition-number
  controlled covariance/precision matrices).
- `src/factorized_logdensity.jl`: interface for log-densities that factorize
  over data points (`factorized_logdensity`, `n_data_points`), intended for
  batched/subsampled likelihood evaluation.
- `src/mcmc/chain.jl`: `iterate_mcmc`/`mcmc_chain` drive individual or
  population kernels for a fixed number of steps; `per_particle_chains`
  transposes population-level (time-major) MCMC output into per-particle
  chains for adaptation and write-back.

## Running SMC

`smc` and `waste_free_smc` (both in `src/smc.jl`) are the two entry points;
see their docstrings (`?smc`, `?waste_free_smc`) for the full list of keyword
arguments. Both return an `SMCState` (or a `Vector{SMCState}` trace when
`store_trace=true`) holding the particles, weights, log-evidence estimate,
acceptance rate, MCMC chain states, and per-phase timing information.

```julia
julia> ?smc
julia> ?waste_free_smc
```

## Testing

```bash
julia --project -e 'using Pkg; Pkg.test()'
```

The test suite (`test/`) validates SMC correctness against analytical Gaussian
targets, waste-free SMC, individual kernel behavior, adaptive tempering,
metric estimators, resampling, and type stability/allocations.

A benchmark suite in `benchmark/` profiles performance per log-density call.

## References

Full texts for these are collected in `references/`.

- Chopin, N. and Papaspiliopoulos, O. (2020). *An Introduction to Sequential
  Monte Carlo*. Springer Series in Statistics. Springer.
- Dau, H.-D. and Chopin, N. (2022). Waste-free Sequential Monte Carlo. *Journal
  of the Royal Statistical Society Series B*, 84(1), 114–148.
  https://doi.org/10.1111/rssb.12475
- Zhou, Y., Johansen, A. M. and Aston, J. A. D. (2016). Toward Automatic Model
  Comparison: An Adaptive Sequential Monte Carlo Approach. *Journal of
  Computational and Graphical Statistics*, 25(3), 701–726.
  https://doi.org/10.1080/10618600.2015.1060885
- Fearnhead, P. and Taylor, B. M. (2013). An Adaptive Sequential Monte Carlo
  Sampler. *Bayesian Analysis*, 8(2), 411–438.
  https://doi.org/10.1214/13-BA814
- Andrieu, C. and Thoms, J. (2008). A tutorial on adaptive MCMC. *Statistics
  and Computing*, 18(4), 343–373.
  https://doi.org/10.1007/s11222-008-9110-y
- Titsias, M. K. (2023). Optimal Preconditioning and Fisher Adaptive Langevin
  Sampling. arXiv:2305.14442.
- Green, P. J. and Mira, A. (2001). Delayed rejection in reversible jump
  Metropolis-Hastings. *Biometrika*, 88(4), 1035–1053.
  https://doi.org/10.1093/biomet/88.4.1035
- Liu, T., Surjanovic, N., Biron-Lattes, M., Bouchard-Côté, A. and Campbell, T.
  (2024). AutoStep: Locally adaptive involutive MCMC. arXiv:2410.18929.
  https://doi.org/10.48550/arXiv.2410.18929
- ter Braak, C. J. F. (2006). A Markov Chain Monte Carlo version of the genetic
  algorithm Differential Evolution: easy Bayesian computing for real parameter
  spaces. *Statistics and Computing*, 16(3), 239–249.
  https://doi.org/10.1007/s11222-006-8769-1
- ter Braak, C. J. F. and Vrugt, J. A. (2008). Differential Evolution Markov
  Chain with snooker updater and fewer chains. *Statistics and Computing*,
  18(4), 435–446. https://doi.org/10.1007/s11222-008-9104-9
- Gerber, M., Chopin, N. and Whiteley, N. (2019). Negative association,
  ordering and convergence of resampling methods. *The Annals of Statistics*,
  47(4), 2236–2260.
- Neal, R. M. (2003). Slice sampling. *The Annals of Statistics*, 31(3),
  705–767. https://doi.org/10.1214/aos/1056562461
- Sejdinovic, D., Strathmann, H., Garcia, M. L., Andrieu, C. and Gretton, A.
  (2014). Kernel Adaptive Metropolis-Hastings. *Proceedings of the 31st
  International Conference on Machine Learning (ICML)*, PMLR 32(1),
  1665–1673.
