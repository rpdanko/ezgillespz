# C3: the Julia environment for jump_worker.jl (jp/Project.toml + Manifest.toml; the Manifest pins every version).
#   julia --project=jp jp/setup.jl
# Downloads from the Julia General registry (several hundred packages).
using Pkg
Pkg.activate(@__DIR__)
Pkg.add([PackageSpec(name = "JumpProcesses", version = "9.31"),   # >= 9.31.0: the GPU SSA kernel (PR 499)
         PackageSpec(name = "Catalyst"),
         PackageSpec(name = "ReactionNetworkImporters"),
         PackageSpec(name = "DiffEqGPU"),
         PackageSpec(name = "CUDA"),
         PackageSpec(name = "KernelAbstractions")])
Pkg.precompile()
Pkg.status()
