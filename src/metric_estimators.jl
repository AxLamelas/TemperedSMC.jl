abstract type AbstractMetric end

function estimate_metric(_::AbstractMetric,samples,weights,states,xs,t) end

struct IdentityMetric <: AbstractMetric end

estimate_metric(_::IdentityMetric,samples,weights,_,xs,_) = Fill(PDMat(Diagonal(ones(eltype(samples),size(samples,1)))),length(xs))

struct FixedMetric{T <: PDMat} <: AbstractMetric
	M::T
end

FixedMetric(M::AbstractMatrix) = FixedMetric(PDMat(M))

estimate_metric(m::FixedMetric,samples,weights,_,xs,_) = Fill(m.M,length(xs))

struct ParticleCov <: AbstractMetric end

function estimate_metric(c::ParticleCov,samples,weights,_,xs,_)
	if size(samples,1) == 1
		v = var(samples,FrequencyWeights(weights))
		Fill(PDMat(reshape([v],1,1)),length(xs))
	else
		Fill(ensure_posdef(cov(
			samples,FrequencyWeights(weights),2
		)),length(xs))
	end
end

"""
    KernelCov <: AbstractMetric

Position-dependent covariance estimate computed in an RBF kernel feature space,
following Kernel Adaptive Metropolis-Hastings (Sejdinovic, Strathmann, Garcia,
Andrieu & Gretton, 2014)[^Sejdinovic2014]. Falls back to a `γ`-shrunk diagonal
variance estimate when a starting point has no nearby reference particles.
Reference particles are subsampled to `max_samples` via `resampler` for large
populations.

# References
[^Sejdinovic2014]: Sejdinovic, D., Strathmann, H., Garcia, M. L., Andrieu, C. and Gretton, A. (2014). Kernel Adaptive Metropolis-Hastings. *Proceedings of the 31st International Conference on Machine Learning (ICML)*, PMLR 32(1), 1665–1673.
"""
Base.@kwdef @concrete struct KernelCov <: AbstractMetric
  max_samples = 1000
  resampler = ResidualResampler()
  γ = 0.05
end

struct ParticleVar <: AbstractMetric end

function estimate_metric(c::ParticleVar,samples,weights,_,xs,_)
	if size(samples,1) == 1
		v = var(samples,FrequencyWeights(weights))
		Fill(PDMat(reshape([v],1,1)),length(xs))
	else
		Fill(PDMat(Diagonal(vec(var(samples,FrequencyWeights(weights),2)))),length(xs))
	end
end

function _kernel_estimate(c::KernelCov,V,ref_samples,wfun,xs)
  n_dims,n_samples = size(ref_samples)
  H = I - ones(n_samples,n_samples)/n_samples
  M = similar(H,n_dims,n_samples)

  refdists = pairwise(Euclidean(),ref_samples)
  lengthscale = median(refdists) / sqrt(2) + 1e-8

  # Covariance in kernel space from Kernel Adaptive Metropolis-Hastings
  xzdists = pairwise(SqEuclidean(),xs,eachcol(ref_samples)) 
  return map(eachindex(xs)) do i
    for (j,z) in enumerate(eachcol(ref_samples))
      @. M[:,j] = wfun(j) * 2/lengthscale^2 * exp(-0.5*xzdists[i,j]/lengthscale^2) * (z - xs[i])
    end
    PDMat(c.γ*V + M * H * M')
  end
end

function estimate_metric(c::KernelCov,samples,weights,_,xs,_)
  V = Diagonal(var(samples,FrequencyWeights(weights),2))
  n_samples = size(samples,2)
  if n_samples > c.max_samples
    inds = c.resampler(weights,c.max_samples)
    _kernel_estimate(c,V,samples[:,inds],i -> 1,xs)
  else
    _kernel_estimate(c,V,samples, i->sqrt(n_samples*weights[i]),xs)
  end
end

"""
    EmpiricalFisher <: AbstractMetric

Metric given by the inverse of the empirical Fisher information, estimated as
the average outer product of the particles' log-target gradients. This is the
optimal preconditioner for Langevin diffusion under expected squared jump
distance, per Titsias (2023)[^Titsias2023].

# References
[^Titsias2023]: Titsias, M. K. (2023). Optimal Preconditioning and Fisher Adaptive Langevin Sampling. arXiv:2305.14442.
"""
struct EmpiricalFisher <: AbstractMetric end

function estimate_metric(c::EmpiricalFisher,samples,weights,states::AbstractVector{<:GradientChainState},xs,_)
	# TODO:  Make this more efficient
	F = mean(states) do s
		s.gradlogp * s.gradlogp'
	end

	Fill(ensure_posdef_and_invert(F),length(xs))
end

"""
    DiagEmpiricalFisher <: AbstractMetric

Diagonal approximation of [`EmpiricalFisher`](@ref) (Titsias, 2023)[^Titsias2023]:
uses only the elementwise squared gradients rather than the full outer product.

# References
[^Titsias2023]: Titsias, M. K. (2023). Optimal Preconditioning and Fisher Adaptive Langevin Sampling. arXiv:2305.14442.
"""
struct DiagEmpiricalFisher <: AbstractMetric end

function estimate_metric(c::DiagEmpiricalFisher,samples,weights,states::AbstractVector{<:GradientChainState},xs,_)
	Fd = mean(states) do s
		s.gradlogp .* s.gradlogp
	end

	Fill(PDMat(Diagonal(1 ./ Fd)),length(xs))
end

struct ParticleRepresentation <: AbstractMetric end

function estimate_metric(_::ParticleRepresentation,samples,weights,states,xs,_)
	Fill(samples,length(xs))
end
