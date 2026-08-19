# struct IteratedKernel{G,K<:AbstractMCMCKernel{G}} <: AbstractMCMCKernel{G}
#   kernel::K
#   n_steps::Int
# end
#
# init_kernel_state(k::IteratedKernel,x,scale,Σ) = init_kernel_state(k.kernel,x,scale,Σ)
#
# function (k::IteratedKernel)(target,chain_state::AbstractChainState,state)
#   γ = 1.
#   accepted = 0
#   for i in 1:k.n_steps
#     chain_state,acceptedi,γi,state = k.kernel(target,chain_state,state)
#
#     γ *= γi
#     accepted += acceptedi
#   end
#
#   return chain_state, accepted, γ ^ (1/k.n_steps), state
# end

"""
    DifferentialEvo <: AbstractIndividualKernel{Val{false}}

Differential Evolution MCMC kernel (gradient-free). Proposes moves along the
difference of two other particles' positions (ter Braak, 2006)[^Braak2006], with
occasional "snooker" updates projected along the direction to a third particle,
including the associated Jacobian correction (ter Braak & Vrugt, 2008)[^BraakVrugt2008].

# References
[^Braak2006]: ter Braak, C. J. F. (2006). A Markov Chain Monte Carlo version of the genetic algorithm Differential Evolution: easy Bayesian computing for real parameter spaces. *Statistics and Computing*, 16(3), 239–249. https://doi.org/10.1007/s11222-006-8769-1
[^BraakVrugt2008]: ter Braak, C. J. F. and Vrugt, J. A. (2008). Differential Evolution Markov Chain with snooker updater and fewer chains. *Statistics and Computing*, 18(4), 435–446. https://doi.org/10.1007/s11222-008-9104-9
"""
struct DifferentialEvo <: AbstractIndividualKernel{Val{false}} end

init_kernel_state(k::DifferentialEvo,x,scale,particles) = (; scale,particles)

function (k::DifferentialEvo)(target,chain_state::AbstractChainState,state)
	@unpack scale,particles = state

	x,logp_x = chain_state.x,chain_state.logp

	p_snooker = 0.1
	scale_snooker = rand() + 1.2
	b = 1e-4*scale

	d,n_particles = size(particles)
	y,logq_ratio = if rand() < p_snooker
		z,r1,r2 = sample(1:n_particles,3,replace=false)

		line = x .- @view(particles[:,z])
		line_norm2 = dot(line,line)
		if line_norm2 < 1e-12
			# z essentially coincides with x -> direction undefined, fall back
			return ChainState(x .+ b .* randn(d), logp_x), false, zero(logp_x), state
		end
		diff       = @view(particles[:, r1]) .- @view(particles[:, r2])
		proj_coef  = dot(diff, line) / line_norm2
		projected  = proj_coef .* line
		noise      = b .* randn(d)
		prop       = x .+ scale_snooker .* projected .+ noise

		# Jacobian correction for the non-symmetric snooker move
		# (ter Braak & Vrugt, 2008): factor (||x*-z|| / ||x-z||)^(d-1)
		dist_prop  = norm(prop .- @view(particles[:,z]))
		dist_cur   = norm(line)
		prop, (d - 1) * (log(dist_prop) - log(dist_cur))
	else
		r1,r2 = sample(1:size(particles,2),2,replace=false)
		x .+ scale*(view(particles,:,r1) - view(particles,:,r2)) .+ b * randn(d), zero(logp_x)
	end

	logp_y = LD.logdensity(target,y)

	α = if isnan(logp_y)
		zero(logp_x)
	else
		min(one(logp_x),exp(logp_y - logp_x + logq_ratio))
	end

	if rand() < α
		return ChainState(y, logp_y), true, α, state
	end

	return ChainState(x, logp_x), false, α, state
end

# struct Gibbs{G,K<: Tuple} <: AbstractMCMCKernel{G}
#   ind_blocks::Vector{Vector{Int}}
#   kernels::K
# end
#
# function Gibbs(ind_blocks,kernels)
#   @assert length(ind_blocks) == length(kernels)
#   grad = any(usesgrad.(kernels))
#   k = (kernels...,)
#   return Gibbs{Val{grad},typeof(k)}(ind_blocks,k)
# end
#
#
# function init_kernel_state(g::Gibbs,x,scale,Σ)
#   [init_kernel_state(k,x[inds],scale,Σ[inds,inds]) for (k,inds) in zip(g.kernels,g.ind_blocks)]
# end
#
#
# function (g::Gibbs{Val{false}})(target,x,logp_x,state)
#   order = randperm(length(g.ind_blocks))
#   new_state = copy(state)
#   y = copy(x)
#   logp_y = logp_x
#   γ = 1.
#   accepted = false
#   for i in order
#     ctarget = condition(target,y,vcat((g.ind_blocks[j] for j in eachindex(g.ind_blocks) if j != i)...))
#     z, logp_yi, acceptedi, γi, statei = g.kernels[i](ctarget,view(y,g.ind_blocks[i]),logp_y,state[i])
#     if acceptedi
#       y[g.ind_blocks[i]] .= z
#       logp_y = logp_yi
#     end
#     new_state[i] = statei
#     accepted |= acceptedi
#     γ *= γi
#   end
#   # Geometric mean of the individual γ
#   return y, logp_y, accepted, γ ^ (1/length(order)), new_state
# end
#
#
# # TODO: Implement Gibbs to allow some or all of the kernels to use gradients
# # To do it I would have to implement a BlockLogDensity which is basically a vector
# # of LogDensityies for each bloch and some of the them can be differentiated
# # The state for such a logdensity would have to be a tuple of vectors so that each block
# # can have a different type, i.e., for a combination of discrete and continuous variables
# # It has to have a task local variable of the contitioning values
# # When it is evaluated directly it get the log value and a Tuple of gradients for the components
# # that are differentiable
# function (g::Gibbs{Val{true}})(target,x,logp_x,gradlogp_x,state)
#   throw(error("To be implemented!"))
# end


"""
    AbstractAutoStep{G} <: AbstractIndividualKernel{G}

Base type for involutive MCMC kernels with a locally adapted step size, found by
expanding/contracting the step geometrically until the (jittered) acceptance
log-ratio falls in a target range, following the AutoStep scheme of
Liu, Surjanovic, Biron-Lattes, Bouchard-Côté & Campbell (2024)[^Liu2024].

# References
[^Liu2024]: Liu, T., Surjanovic, N., Biron-Lattes, M., Bouchard-Côté, A. and Campbell, T. (2024). AutoStep: Locally adaptive involutive MCMC. arXiv:2410.18929. https://doi.org/10.48550/arXiv.2410.18929
"""
abstract type AbstractAutoStep{G} <: AbstractIndividualKernel{G} end

function init_kernel_state(_::AbstractAutoStep,x,scale,Σ)
	return (;init_step=scale,Σ=Σ)
end

max_iters(::AbstractAutoStep) = 50
factor_base(::AbstractAutoStep) = 2.

function auto_step_size(type, a, b, θ0, args...)
	loga = abs(log(a))
	logb = abs(log(b))
	b = factor_base(type)
	θ = θ0

	info...,logα = involution(type,θ,args...)
	extra_evals = 0

	inrange = Int(abs(logα) < logb) - Int(abs(logα) > loga)
	δ = b^inrange
	j = 0

	if iszero(inrange)
		return j, extra_evals
	end
	for _ in 1:max_iters(type)
		θ *= δ
		j += inrange
		info...,logα = involution(type,θ,args...)
		extra_evals += 1

		if inrange == 1 && abs(logα) >= logb
			θ /= δ
			break
		end
		if inrange == -1 && abs(logα) <= loga
			break
		end
	end

	return j, extra_evals
end

function (ker::AbstractAutoStep{Val{true}})(target,chain_state::GradientChainState,state)
	x,logp_x,gradlogp_x = chain_state.x,chain_state.logp, chain_state.gradlogp

	z = randn(length(x))
	a0,b0 = rand(),rand()
	a = min(a0,b0)
	b = max(a0,b0)

	jitter_dist = Normal(0.,0.5)

	forward_exp,fevals = auto_step_size(ker,a,b,state.init_step,
									 target,x,logp_x,gradlogp_x,z,state.Σ)

	forward_jitter = rand(jitter_dist)
	θ = state.init_step * factor_base(ker)^(forward_exp+forward_jitter)

	y,logp_y,gradlogp_y,w,logα = involution(ker,θ,target,x,logp_x,gradlogp_x,z,state.Σ)

	reverse_exp, revals = auto_step_size(ker,a,b,state.init_step,
									  target,y,logp_y,gradlogp_y,w,state.Σ)

	reverse_jitter = forward_exp + forward_jitter - reverse_exp
	α = min(1,exp(logα + logpdf(jitter_dist,reverse_jitter) -
				logpdf(jitter_dist,forward_jitter)))

	N = fevals + revals - 1
	# @info "" α θ logpdf(jitter_dist,reverse_jitter) logpdf(jitter_dist,forward_jitter) logp_y logp_x

	if rand() < α
		return GradientChainState(y, logp_y, gradlogp_y),true, α*(1-N/(2max_iters(ker))), state
	end

	return GradientChainState(x, logp_x, gradlogp_y), false, α*(1-N/(2max_iters(ker))), state
end

function (ker::AbstractAutoStep{Val{false}})(target,chain_state::ChainState,state)
	x,logp_x= chain_state.x,chain_state.logp

	z = randn(length(x))
	a0,b0 = rand(),rand()
	a = min(a0,b0)
	b = max(a0,b0)

	jitter_dist = Normal(0.,0.5)

	forward_exp,fevals = auto_step_size(ker,a,b,state.init_step,
									 target,x,logp_x,z,state.Σ)

	forward_jitter = rand(jitter_dist)
	θ = state.init_step * factor_base(ker)^(forward_exp+forward_jitter)

	y,logp_y,w,logα = involution(ker,θ,target,x,logp_x,z,state.Σ)

	reverse_exp,revals = auto_step_size(ker,a,b,state.init_step,
									 target,y,logp_y,w,state.Σ)

	reverse_jitter = forward_exp + forward_jitter - reverse_exp
	α = min(1,exp(logα + logpdf(jitter_dist,reverse_jitter) -
				logpdf(jitter_dist,forward_jitter)))

	N = fevals+revals
	# @info "" α θ logpdf(jitter_dist,reverse_jitter) logpdf(jitter_dist,forward_jitter) logp_y logp_x

	if rand() < α
		return ChainState(y, logp_y), true, α*(1-N/(2max_iters(ker))), state
	end

	return ChainState(x, logp_x), false, α*(1-N/(2max_iters(ker))), state
end

struct AutoStepMALA <: AbstractAutoStep{Val{true}} end

function involution(::AutoStepMALA,θ,target,x,logp_x,gradlogp_x,z,Σ)
	L = Σ.chol.L
	# Leapfrog integrator
	zhalf  = z + θ/2*(L' * gradlogp_x)
	y = L * zhalf
	y .= x .+ θ .* y
	logp_y,gradlogp_y = LD.logdensity_and_gradient(target,y)
	w = -(zhalf + θ/2 * (L' * gradlogp_y))

	logα = if isnan(logp_y)
		typemin(logp_x)
	else
		logp_y - 0.5 * sum(abs2,w) -
		logp_x + 0.5 * sum(abs2,z)
	end

	return y,logp_y,gradlogp_y, w, logα
end

struct AutoStepRWMH <: AbstractAutoStep{Val{false}} end

function involution(::AutoStepRWMH,θ,target,x,logp_x,z,Σ)
	y = x + θ*unwhiten(Σ,z)
	logp_y = LD.logdensity(target,y)
	logα = if isnan(logp_y)
		typemin(logp_x) 
	else
		logp_y - logp_x
	end
	y, logp_y, -z,logα
end

"""
    FisherMALA <: AbstractIndividualKernel{Val{true}}

MALA kernel preconditioned by a low-rank recursive estimate of the (inverse)
empirical Fisher information, updated online from the accepted gradient
differences, following Titsias (2023)[^Titsias2023]. The step size `σ2` is
adapted via the Robbins-Monro scheme of Andrieu & Thoms (2008)[^Andrieu2008],
targeting acceptance rate `αstar`.

# References
[^Titsias2023]: Titsias, M. K. (2023). Optimal Preconditioning and Fisher Adaptive Langevin Sampling. arXiv:2305.14442.
[^Andrieu2008]: Andrieu, C. and Thoms, J. (2008). A tutorial on adaptive MCMC. *Statistics and Computing*, 18(4), 343–373. https://doi.org/10.1007/s11222-008-9110-y
"""
Base.@kwdef @concrete struct FisherMALA <: AbstractIndividualKernel{Val{true}}
	λ = 10.
	αstar = 0.574
end

function init_kernel_state(_::FisherMALA,x,scale,Σ)
	(;iter=1,σ2 = scale,R = Matrix(Σ.chol.L), s=0,prev_err=0.)
end

function (k::FisherMALA)(target,chain_state::GradientChainState,state)
	@unpack iter,σ2,R = state
	@unpack λ,αstar = k

	x,logp_x,gradlogp_x = chain_state.x, chain_state.logp, chain_state.gradlogp

	ϵ = sqrt(σ2/(sum(abs2,R)/length(x)))

	# Leapfrog integrator
	velocity = randn(length(x))
	velocity_middle  = velocity + ϵ/2*R'*gradlogp_x
	y = x + ϵ * R*velocity_middle
	logp_y,gradlogp_y = LD.logdensity_and_gradient(target,y)
	velocity_end = -velocity_middle - ϵ/2*R'*gradlogp_y

	α = if isnan(logp_y) || any(isnan,velocity_end)
		zero(logp_x)
	else
		min(1.,exp(logp_y - 0.5 * sum(abs2,velocity_end) -
			 logp_x + 0.5 * sum(abs2,velocity)))
	end


	s_R = sqrt(α)*(gradlogp_y-gradlogp_x)

	nextR = if iter == 1
		ϕ = R'*s_R
		n = λ + ϕ'*ϕ
		r = 1/(1+sqrt(λ/n))
		w = R*ϕ
		R_new = 1/sqrt(λ) * copy(R)
		BLAS.ger!(-r/n, w, ϕ, R_new)
		R_new
	else
		ϕ = R'*s_R
		n = 1 + ϕ'*ϕ
		r = 1/(1+sqrt(1/n))
		w = R*ϕ
		R_new = copy(R)
		BLAS.ger!(-r/n, w, ϕ, R_new)
		R_new
	end

	# From 10.1007/s11222-008-9110-y
	err = α-αstar
	s = max(0,state.s+tanh(state.prev_err*err))
	nextσ2 = exp(log(σ2) + s*err)

	next_state = (;iter = iter+1,σ2 = nextσ2, R = nextR, prev_err = err, s )

	if rand() < α
		return GradientChainState(y, logp_y, gradlogp_y), true, α, next_state
	end

	return GradientChainState(x, logp_x, gradlogp_x), false, α, next_state
end

"""
    FisherULA <: AbstractIndividualKernel{Val{true}}

Unadjusted (ULA) counterpart of [`FisherMALA`](@ref): same Fisher-preconditioned
Langevin proposal (Titsias, 2023)[^Titsias2023] and Robbins-Monro step-size
adaptation (Andrieu & Thoms, 2008)[^Andrieu2008]), but the Metropolis correction
`α` is only used to drive the adaptation, not to accept/reject the move.

# References
[^Titsias2023]: Titsias, M. K. (2023). Optimal Preconditioning and Fisher Adaptive Langevin Sampling. arXiv:2305.14442.
[^Andrieu2008]: Andrieu, C. and Thoms, J. (2008). A tutorial on adaptive MCMC. *Statistics and Computing*, 18(4), 343–373. https://doi.org/10.1007/s11222-008-9110-y
"""
Base.@kwdef @concrete struct FisherULA <: AbstractIndividualKernel{Val{true}}
	λ = 10.
	αstar = 0.574
end

function init_kernel_state(_::FisherULA,x,scale,Σ)
	(;iter=1,σ2 = scale,R = Matrix(Σ.chol.L), s=0,prev_err=0.)
end

function (k::FisherULA)(target,chain_state::GradientChainState,state)
	@unpack iter,σ2,R = state
	@unpack λ,αstar = k

	x,logp_x,gradlogp_x = chain_state.x,chain_state.logp, chain_state.gradlogp

	ε = sqrt(σ2/(sum(abs2,R)/length(x)))

	# Leapfrog integrator
	velocity = randn(length(x))
	velocity_middle  = velocity + ε/2*R'*gradlogp_x
	y = x + ε * R*velocity_middle
	logp_y,gradlogp_y = LD.logdensity_and_gradient(target,y)
	velocity_end = -velocity_middle - ε/2*R'*gradlogp_y

	α = if isnan(logp_y) || any(isnan,velocity_end)
		zero(logp_x)
	else
		min(1.,exp(logp_y - 0.5 * sum(abs2,velocity_end) -
			 logp_x + 0.5 * sum(abs2,velocity)))
	end

	s = sqrt(α)*(gradlogp_y-gradlogp_x)

	if iter == 1
		ϕ = R'*s
		n = λ + ϕ'*ϕ
		r = 1/(1+sqrt(λ/n))
		w = R*ϕ
		nextR = 1/sqrt(λ) * copy(R)
		BLAS.ger!(-r/n, w, ϕ, nextR)
	else
		ϕ = R'*s
		n = 1 + ϕ'*ϕ
		r = 1/(1+sqrt(1/n))
		w = R*ϕ
		nextR = copy(R)
		BLAS.ger!(-r/n, w, ϕ, nextR)
	end

	# From 10.1007/s11222-008-9110-y
	err = α-αstar
	s = max(0,state.s+tanh(state.prev_err*err))
	nextσ2 = exp(log(σ2) + s*err)


	next_state = (;iter = iter+1,σ2 = nextσ2, R = nextR, prev_err = err, s )

	if isinf(logp_y)
		return GradientChainState(x, logp_x, gradlogp_x), false, α, next_state
	end

	return GradientChainState(y, logp_y, gradlogp_y), true, α, next_state
end

struct MALA <: AbstractIndividualKernel{Val{true}} end

function init_kernel_state(_::MALA,x,scale,Σ)
	(;ϵ=scale,R=Σ.chol.L)
end

function (k::MALA)(target,chain_state::GradientChainState,state)
	@unpack ϵ, R = state

	x,logp_x,gradlogp_x = chain_state.x,chain_state.logp, chain_state.gradlogp
	# Leapfrog integrator
	velocity = randn(length(x))
	velocity_middle  = velocity + ϵ/2*R'*gradlogp_x
	y = x + ϵ * R *velocity_middle
	logp_y,gradlogp_y = LD.logdensity_and_gradient(target,y)
	velocity_end = -velocity_middle - ϵ/2*R'*gradlogp_y

	α = if isnan(logp_y) || any(isnan,velocity_end)
		zero(logp_x)
	else
		min(1.,exp(logp_y - 0.5 * sum(abs2,velocity_end) -
			 logp_x + 0.5 * sum(abs2,velocity)))
	end

	if rand() < α
		return GradientChainState(y, logp_y, gradlogp_y), true, α, state
	end

	return GradientChainState(x, logp_x, gradlogp_x), false, α, state
end

struct ULA <: AbstractIndividualKernel{Val{true}} end

function init_kernel_state(_::ULA,x,scale,Σ)
	(;ϵ=scale/(tr(Σ)/length(x)),R=Σ.chol.L)
end

function (k::ULA)(target,chain_state::GradientChainState,state)
	@unpack ϵ, R = state

	x,logp_x,gradlogp_x = chain_state.x,chain_state.logp, chain_state.gradlogp
	# Leapfrog integrator
	velocity = randn(length(x))
	velocity_middle  = velocity + ϵ/2*R'*gradlogp_x
	y = x + ϵ * R *velocity_middle
	logp_y,gradlogp_y = LD.logdensity_and_gradient(target,y)
	velocity_end = -velocity_middle - ϵ/2*R'*gradlogp_y

	α = if isnan(logp_y) || any(isnan,velocity_end)
		zero(logp_x)
	else
		min(1.,exp(logp_y - 0.5 * sum(abs2,velocity_end) -
			 logp_x + 0.5 * sum(abs2,velocity)))
	end

	if isinf(logp_y)
		return GradientChainState(x, logp_x, gradlogp_x), false, α, state
	end

	return GradientChainState(y, logp_y, gradlogp_y), true, α, state
end

"""
    PathDelayedRejection <: AbstractIndividualKernel{Val{false}}

Gradient-free delayed-rejection Metropolis-Hastings kernel: on rejection, a
further proposal is attempted from a shrunk proposal distribution (scaled by
`factor` at each of the `n_stages`), with the acceptance ratio corrected so
that the chain still targets the correct distribution
(Green & Mira, 2001)[^GreenMira2001].

# References
[^GreenMira2001]: Green, P. J. and Mira, A. (2001). Delayed rejection in reversible jump Metropolis-Hastings. *Biometrika*, 88(4), 1035–1053. https://doi.org/10.1093/biomet/88.4.1035
"""
Base.@kwdef @concrete struct PathDelayedRejection <: AbstractIndividualKernel{Val{false}}
	proposal_dist = Normal()
	n_stages = 4
	factor = 0.25
end

_scaled_logpdf(dist,u,scale) = sum(logpdf(dist,u/scale)) - length(u)*log(scale)

function _scaled_logΔ(proposal_dist,logps,us,factor,seq)
	stage = length(seq)-1
	if stage == 1
		return logps[seq[1]] + sum(logpdf(proposal_dist,us[seq[2]]-us[seq[1]]))
	end

	q = _scaled_logpdf(proposal_dist,us[seq[end]]-us[seq[1]],factor^(stage-1))

	next_seq = seq[1:end-1]
	a = _scaled_logΔ(proposal_dist,logps,us,factor,next_seq)

	next_seq[1], next_seq[end] = next_seq[end], next_seq[1]

	b = _scaled_logΔ(proposal_dist,logps,us,factor,next_seq)

	return  q + logsubexp(a,b)
end

function _logα(proposal_dist,logps,us,factor,stage)
	seq = collect(1:stage+1)
	forward_Δ = _scaled_logΔ(proposal_dist,logps,us,factor,seq)
	seq[1],seq[end] = seq[end],seq[1]
	backward_Δ = _scaled_logΔ(proposal_dist,logps,us,factor,seq)

	if isinf(backward_Δ) && isinf(forward_Δ)
		return  forward_Δ
	end
	return backward_Δ - forward_Δ
end

function (k::PathDelayedRejection)(target,chain_state::ChainState,C::PDMat)
	@unpack proposal_dist,factor,n_stages = k

	x,logp_x = chain_state.x,chain_state.logp
	n = length(x)

	us = Vector{Vector{eltype(x)}}(undef,n_stages+1)
	logps = Vector{typeof(logp_x)}(undef,n_stages+1)
	us[1] = zeros(n)
	logps[1] = logp_x

	local α
	for i in 1:n_stages
		us[i+1] = factor^(i-1) * rand(proposal_dist,n)
		y = x + unwhiten(C,us[i+1])
		logps[i+1] =  LD.logdensity(target,y)

		α = if isnan(logps[i+1])
			zero(logp_x)
		else
			min(1.,exp(_logα(
				proposal_dist,
				logps,us,
				factor,i
			)))
		end

		if rand() < α
			return ChainState(y,logps[i+1]), true, α*(1-(i-1)/n_stages),C
		end
	end

	return chain_state, false, α/n_stages, C
end

Base.@kwdef @concrete struct RWMH <: AbstractIndividualKernel{Val{false}}
	proposal_dist = Normal()
end

function (k::RWMH)(target,chain_state::ChainState,C::PDMat)
	@unpack proposal_dist = k
	x,logp_x = chain_state.x,chain_state.logp
	u = rand(proposal_dist,length(x))
	y = x + unwhiten(C,u)
	logp_y = LD.logdensity(target,y)

	α = if isnan(logp_y)
		zero(logp_x)
	else
		min(1.,exp.(logp_y + sum(logpdf(proposal_dist,-u)) - logp_x - sum(logpdf(proposal_dist,u))))
	end
	if rand() < α
		return ChainState(y, logp_y), true, α, C
	end

	return ChainState(x, logp_x), false, α, C
end

"""
    SliceSampling <: AbstractIndividualKernel{Val{false}}

Gradient-free kernel implementing (multivariate, single-direction) slice
sampling with the stepping-out and shrinkage procedures of
Neal (2003)[^Neal2003]. The slice direction is drawn from a zero-mean normal
whitened by the supplied metric; `m` bounds the number of stepping-out
log-density evaluations.

# References
[^Neal2003]: Neal, R. M. (2003). Slice sampling. *The Annals of Statistics*, 31(3), 705–767. https://doi.org/10.1214/aos/1056562461
"""
Base.@kwdef @concrete struct SliceSampling <: AbstractIndividualKernel{Val{false}}
	m = 20 # Determines the maximum number of log density evaluation in the stepping-out procedure
end

function init_kernel_state(_::SliceSampling,x,scale,Σ)
	(;w=scale/2,Σ)
end

function (k::SliceSampling)(target,chain_state::ChainState,state)
	@unpack w,Σ = state
	@unpack m = k

	x,logp_x = chain_state.x,chain_state.logp
	counter = 0

	# Slice direction -> From a zero mean multivariate normal 
	d = randn(length(x))
	unwhiten!(Σ,d)

	# Defining the level
	z = logp_x  - rand(Exponential())

	# Fiding the interval that contains the slice using the stepping-out procedure
	u = rand()
	# Interval o length w randomly positioned around x
	L = -w*u
	R = L + w
	v = rand()
	J = floor(Int,m*v) # Maximum number of changes to L
	K = m-1-J # Maximum number of changes to R
	while J > 0 && z < LD.logdensity(target,x + L*d)
		counter += 1
		L -= w
		J -= 1
	end

	while K > 0 && z < LD.logdensity(target,x + R*d)
		counter += 1
		R += w
		K -= 1
	end

	# Sampling uniformly from the interval until a point in the slice if found
	# using the shrinking procedure

	while true
		counter += 1
		u = rand()
		Δ = L + u*(R-L)
		y = x + Δ*d
		logp_y = LD.logdensity(target,y)
		if z < logp_y
			return ChainState(y, logp_y), true, 1/counter, state
		end
		if Δ < 0
			L = Δ
		else
			R = Δ
		end
	end
end

# ============================================================================
# PopulationKernel: Generic wrapper to apply individual kernels to populations
# ============================================================================

"""
    PopulationKernel{G,K<:AbstractIndividualKernel{G}} <: AbstractPopulationKernel{G}

Wraps an individual kernel to apply it independently to each particle in a population.
Uses map_func for parallel/distributed execution.

Kernel state is a Vector of individual kernel states (one per particle).
Calling convention: (target, chain_states::Vector, ker_states::Vector)
                    → (new_chain_states::Vector, accepted::Vector{Bool}, metrics::Vector, new_ker_states::Vector)
"""
struct PopulationKernel{G,K<:AbstractIndividualKernel{G}} <: AbstractPopulationKernel{G}
    kernel::K
    map_func::Function  # Captured at construction; default is `map`, can be pmap/distributed
end

function PopulationKernel(k::AbstractIndividualKernel{G}; map_func=map) where G
    PopulationKernel{G, typeof(k)}(k, map_func)
end

"""
    init_chain_state(k::PopulationKernel, target, xs::Vector{<:AbstractVector})

Batch initialization: builds a PopulationChainState from a vector of particle positions.
Each particle gets its own individual ChainState/GradientChainState via the wrapped kernel.
"""
function init_chain_state(k::PopulationKernel, target, xs::Vector{<:AbstractVector})
    PopulationChainState(k.map_func(xs) do x
        init_chain_state(k.kernel, target, x)
    end)
end

"""
    init_kernel_state(k::PopulationKernel, xs::Vector, scales, Σs)

Batch initialization: builds a PopulationKernelState from vectors of particle positions,
scales (per-particle or Fill), and metrics (per-particle or Fill).
Each particle gets its own individual kernel state via the wrapped kernel.
"""
function init_kernel_state(k::PopulationKernel, xs::Vector, scales, Σs)
    PopulationKernelState(k.map_func(xs, scales, Σs) do x, s, Σ
        init_kernel_state(k.kernel, x, s, Σ)
    end)
end

"""
    (k::PopulationKernel)(target, chain_state::PopulationChainState, ker_state::PopulationKernelState)

Apply the wrapped individual kernel to each particle independently via map_func.
Chain state and kernel state are population-level aggregates (single chain_state/ker_state value,
containing all particles' individual states).

Returns: (new_chain_state::PopulationChainState, accepted::Vector{Bool}, γ::Vector, new_ker_state::PopulationKernelState)
- accepted and γ are per-particle (the acceptance signal/metric, not state)
"""
function (k::PopulationKernel)(target, chain_state::PopulationChainState, ker_state::PopulationKernelState)
    results = k.map_func(chain_state.states, ker_state.states) do cs, ks
        k.kernel(target, cs, ks)
    end

    # Unpack results: Vector of (new_cs, acc, metric, new_ks) tuples
    new_states     = getindex.(results, 1)
    accepted       = getindex.(results, 2)   # Vector{Bool} — per-particle
    γs             = getindex.(results, 3)   # Vector — per-particle
    new_ker_states = getindex.(results, 4)

    return PopulationChainState(new_states), accepted, γs, PopulationKernelState(new_ker_states)
end
