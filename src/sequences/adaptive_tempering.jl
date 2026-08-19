struct TemperedState{T} <: AbstractSequenceState{T}
	# Mul log density
	ℓ::Vector{T}
	# Temperature
	β::Vector{T}
end

function TemperedState(log_density)
	ℓ = [v.info.logdensity for v in log_density]
	return TemperedState(ℓ,[zero(eltype(ℓ))])
end

Base.eltype(::TemperedState{T}) where T = T

function progress_info(state::TemperedState)
	[("β",last(state.β)),("Maximum ℓ",maximum(state.ℓ))]
end

progress_fraction(state::TemperedState) = last(state.β)

struct TemperedLogDensity{D,T}
	den::D
	β::T
	dim::Int
end

function TemperedLogDensity(logden,β;dim=LD.dimension(logden))
	return TemperedLogDensity(logden,β,dim)
end

LD.dimension(ℓ::TemperedLogDensity) = ℓ.dim
LD.capabilities(::Type{<:TemperedLogDensity}) = LD.LogDensityOrder{1}()

function LD.logdensity(ℓ::TemperedLogDensity,θ)
	den = LD.logdensity(ℓ.den,θ)
	MetaNumber(ℓ.β * den ,(;logdensity=den))
end

function LD.logdensity_and_gradient(ℓ::TemperedLogDensity,θ)
	den,dengrad = LD.logdensity_and_gradient(ℓ.den,θ)
	MetaNumber(ℓ.β * den,(;logdensity=den,logdensity_grad = dengrad)), ℓ.β * dengrad
end

"""
	_next_β(state::SMCstate, metric_target)

Compute the next value for `β` and the nominal weights `w` using bisection.
Uses the conditional effective sample size as a metric, targeting `metric_target`
(Zhou, Johansen & Aston, 2016)[^Zhou2016].

# References
[^Zhou2016]: Zhou, Y., Johansen, A. M. and Aston, J. A. D. (2016). Toward Automatic Model Comparison: An Adaptive Sequential Monte Carlo Approach. *Journal of Computational and Graphical Statistics*, 25(3), 701–726. https://doi.org/10.1080/10618600.2015.1060885
"""
function _next_β(state::TemperedState,lw,metric_target)
	β = state.β[end]
	low = β
	high = 2one(β)

	local x # Declare variables so they are visible outside the loop

	lΔw = similar(lw)
	ϵ = sqrt(eps(zero(β)))
	nw = logsumexp(lw)

	while (high - low) / ((high + low) / 2) > 1e-12 && high > ϵ
		x = (high + low) / 2
		lΔw .= (x - β) .* state.ℓ
		cess = exp(2 * logsumexp(lw[i]-nw + lΔw[i] for i in eachindex(lΔw)) -
				   logsumexp(lw[i]-nw + 2*lΔw[i] for i in eachindex(lΔw)))

		if cess == metric_target
			break
		end

		if cess < metric_target
			high = x # Reduce highstract
		else
			low = x # Increase low
		end
	end

	return x
end

struct AdaptiveTempering{D} <: AbstractDistributionSequence
	ℓ::D
	α::Float64
end

function AdaptiveTempering(log_density; α = 0.8)
	return AdaptiveTempering(log_density,α)
end

init_sequence_state(seq::AdaptiveTempering,ℓ) = TemperedState(ℓ)

function initial_logdensity(seq::AdaptiveTempering, ::Type{T}=Float64) where T
	return TemperedLogDensity(seq.ℓ,zero(T))
end

function next_logdensity!(seq::AdaptiveTempering,state::TemperedState,lw,prev_logdenisity)
	for (i,v) in enumerate(prev_logdenisity)
		state.ℓ[i] = v.info.logdensity
	end

	T = eltype(state.β)
	βp = last(state.β)
	β = min(one(T), βp + min(T(0.2), _next_β(state,lw,seq.α)-βp)) # Max Δβ as a safety net
	push!(state.β,β)
	return TemperedLogDensity(seq.ℓ,β)
end

function islast(seq::AdaptiveTempering,state::TemperedState)
	last(state.β) >= 1
end

function add_incremental_weights!(lw::AbstractVector,seq::AdaptiveTempering,state::TemperedState)
	Δβ = state.β[end] - state.β[end-1]
	for i in eachindex(lw)
		lw[i] += Δβ * state.ℓ[i]
	end
end

# TODO: define a more general interface that allows the calculation of any γ_i / γ_j instead on only γ_i / γ_i-1
# which would be usefull to allow Persistent Sampling

"""
    KLAdaptiveTempering{D} <: AbstractDistributionSequence

Alternative tempering schedule (original to this package, unpublished) that
picks the next `β` by bounding an approximate KL-divergence step: `Δβ` is chosen
so that `Δβ^2 * var(ℓ) ≈ 2δ`, where `var(ℓ)` is the weighted variance of the
per-particle unnormalized log-densities `ℓ` under the current importance
weights. Compare with [`AdaptiveTempering`](@ref), which instead bisects on the
conditional ESS of Zhou, Johansen & Aston (2016).
"""
struct KLAdaptiveTempering{D} <: AbstractDistributionSequence
	ℓ::D
	δ::Float64
end

function KLAdaptiveTempering(log_density; δ = 1.)
	return KLAdaptiveTempering(log_density,δ)
end

init_sequence_state(_::KLAdaptiveTempering,ℓ) = TemperedState(ℓ)

function initial_logdensity(seq::KLAdaptiveTempering, ::Type{T}=Float64) where T
	return TemperedLogDensity(seq.ℓ,zero(T))
end

function next_logdensity!(seq::KLAdaptiveTempering,state::TemperedState,lw,prev_logdenisity)
	for (i,v) in enumerate(prev_logdenisity)
		state.ℓ[i] = v.info.logdensity
	end

	T = eltype(state.β)
	βp = last(state.β)
	nw = logsumexp(lw)
	W = exp.(lw .- nw)
	var_ℓ = var(state.ℓ,Weights(W))

	β = min(one(T), βp + min(T(0.2), sqrt(T(2)*seq.δ/var_ℓ))) # Max Δβ as a safety net
	push!(state.β,β)
	return TemperedLogDensity(seq.ℓ,β)
end

function islast(_::KLAdaptiveTempering,state::TemperedState)
	last(state.β) >= 1
end

function add_incremental_weights!(lw::AbstractVector,_::KLAdaptiveTempering,state::TemperedState)
	Δβ = state.β[end] - state.β[end-1]
	for i in eachindex(lw)
		lw[i] += Δβ * state.ℓ[i]
	end
end
