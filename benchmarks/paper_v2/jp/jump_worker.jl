# JumpProcesses.jl worker for jump_bench.py.
# One call = one aggregator on one network: N trajectories from the given evolved states over [0, T], ensemble on all
# Julia threads (CPU) or one trajectory per GPU thread (EnsembleGPUKernel, JumpProcesses PR 499). Writes final states
# (check mode) or wall seconds (time mode). Packages: jp/Project.toml + Manifest.toml (versions printed in the header).
#
#   julia -t 16 --project=jp jp/jump_worker.jl <net> <states.csv> <names.txt> <agg> <mode> <N> <T> <out> [combinatoric]
#   agg: DirectCR | RSSACR | SortingDirect | Direct | GPU ;  mode: check | time | info
using ReactionNetworkImporters, Catalyst, JumpProcesses, DelimitedFiles, Pkg

function versions()
    deps = Pkg.dependencies()
    pick = ["JumpProcesses", "Catalyst", "ReactionNetworkImporters", "DiffEqGPU", "CUDA", "KernelAbstractions"]
    join(["$(d.name) $(d.version)" for d in values(deps) if d.name in pick], ", ")
end

const net, statesf, namesf, aggname, mode = ARGS[1:5]
const N = parse(Int, ARGS[6]); const T = parse(Float64, ARGS[7]); const out = ARGS[8]
const combinatoric = length(ARGS) >= 9 && ARGS[9] == "combinatoric"

rn = loadrxnetwork(BNGNetwork(), net)           # ReactionNetworkImporters >= 1.5: the ReactionSystem, maps as metadata
rn = Catalyst.iscomplete(rn) ? rn : complete(rn)
sp = species(rn)
v2n = ReactionNetworkImporters.get_varstonames(rn)
pmap = Catalyst.get_parameter_map(rn)
# species order: ours is the .net index order; refuse to run if the importer's order differs
names_ours = readlines(namesf)
names_jl = [String(v2n[Symbol(split(string(s), "(")[1])]) for s in sp]   # keys :S1..; values the BNG names
names_jl == names_ours || error("species order differs from the .net order (first difference at " *
                                 string(findfirst(i -> names_jl[i] != names_ours[i], eachindex(names_jl))) * ")")
U = round.(Int64, readdlm(statesf, ',', Float64))   # rows = evolved states, columns = species (.net order)
if mode == "info"
    open(out, "w") do f
        println(f, "julia ", VERSION, " | threads ", Threads.nthreads(), " | ", versions(), " | species ", length(sp),
                " | reactions ", length(reactions(rn)), " | combinatoric_ratelaws ", combinatoric)
    end
    exit(0)
end
u0 = [sp[i] => U[1, i] for i in eachindex(sp)]
make(agg) = JumpProblem(rn, u0, (0.0, T), pmap; aggregator = agg, combinatoric_ratelaws = combinatoric,
                        save_positions = (false, false))
const jp0 = make(aggname == "GPU" ? Direct() : getfield(JumpProcesses, Symbol(aggname))())
# the problem's state order (unknowns of the generated jump system) is not promised to be the species order
const SII = isdefined(Catalyst, :SymbolicIndexingInterface) ? Catalyst.SymbolicIndexingInterface :
            JumpProcesses.SciMLBase.SymbolicIndexingInterface
const slot = [SII.variable_index(jp0, s) for s in sp]
function state(i)
    u = similar(jp0.prob.u0)
    @inbounds for k in eachindex(slot)
        u[slot[k]] = U[mod1(i, size(U, 1)), k]
    end
    u
end
species_order(u) = [u[slot[k]] for k in eachindex(slot)]

# SciMLBase >= 2.x calls prob_func(prob, ctx::EnsembleContext) and output_func(sol, ctx); older ones (prob, i, repeat)
struct PF; Tn::Float64; end
(f::PF)(p, i::Integer, r) = remake(p; u0 = state(i), tspan = (0.0, f.Tn))
(f::PF)(p, ctx) = remake(p; u0 = state(ctx.sim_id), tspan = (0.0, f.Tn))
last_state(sol, ctx...) = (sol.u[end], false)

function run_ensemble(Tn, n)
    pf = PF(Tn)
    if aggname == "GPU"
        @eval using CUDA, KernelAbstractions   # (Adapt comes with CUDA) triggers JumpProcessesKernelAbstractionsExt (PR 499's kernel)
        # The kernel refuses a prob_func ("the reaction data is uploaded to the device once and shared by every
        # trajectory"): every GPU trajectory starts from evolved state 1 (deviation, recorded in the results header).
        ep = EnsembleProblem(remake(jp0; u0 = state(1), tspan = (0.0, Tn)); safetycopy = false)
        # JumpProcesses' own EnsembleGPUKernel (src/simple_regular_solve.jl), NOT DiffEqGPU's (that one is the ODE path)
        return Base.invokelatest(() -> solve(ep, SSAStepper(), JumpProcesses.EnsembleGPUKernel(CUDA.CUDABackend());
                                             trajectories = n, saveat = [Tn]))
    end
    ep = EnsembleProblem(jp0; prob_func = pf, output_func = last_state, safetycopy = false)
    solve(ep, SSAStepper(), EnsembleThreads(); trajectories = n)
end

if mode == "check"                                      # N trajectories from state 1 only (the check's reference start)
    U = U[1:1, :]
    sol = run_ensemble(T, N)
    # GPU (PR 499): an EnsembleSolution of per-trajectory solutions, x.u[end] = state at T; CPU: output_func's states
    F = aggname == "GPU" ? hcat([species_order(Array(x.u[end])) for x in sol.u]...)' :
                           hcat([species_order(Array(u)) for u in sol.u]...)'
    writedlm(out, round.(Int64, F), ',')
else                                                    # time: warm-up, then best of 2 at T and at T/4 (fixed cost cancels)
    run_ensemble(T / 100, min(N, 64))
    tf = minimum(@elapsed(run_ensemble(T, N)) for _ in 1:2)
    tq = minimum(@elapsed(run_ensemble(T / 4, N)) for _ in 1:2)
    open(out, "w") do f
        println(f, tf, ",", tq)
    end
end
