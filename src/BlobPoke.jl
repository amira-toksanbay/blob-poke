# BlobPoke.jl — loads everything, in dependency order. In the notebook:
#
#     include(joinpath(@__DIR__, "src", "BlobPoke.jl"))
#
# After editing a function in one of these files, include it again (or this whole file).
# After changing a struct (Mesh, Poke, Material, Scene, BlobState, SimResult), restart the kernel.
# After changing the physics, run clear_caches!() so no stored simulations are reused.

using Gen
using Plots
using StaticArrays, LinearAlgebra, Statistics, Random, Printf

include("mesh.jl")         # geometry: mesh, material points            (needs nothing)
include("scene.jl")        # pokes, materials, scenes, constants        (needs mesh)
include("physics.jl")      # step_frame, settled shape, simulate_poke   (needs mesh, scene)
include("viz.jl")          # drawing and animation                      (needs physics)
include("model.jl")        # the Gen model                              (needs physics)
include("inference.jl")    # data, summaries, tempered SMC, grid        (needs model)
include("predict.jl")      # heuristic and blind-physics predictions    (needs inference)
include("experiments.jl")  # condition grid and stimulus selection      (needs predict)
include("tracker.jl")      # the tracking observer                      (needs physics, inference)
