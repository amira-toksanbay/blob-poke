# scene.jl — what happens in a trial: the tool's poke, the material, and the scene.
#
#   constants          sizes, time steps, gravity, contact and tool settings
#   Poke               one poke: where, how sharp, and either a path (:displacement) or a force (:force)
#   Material, lame     stiffness E, damping α (inferred); Poisson's ratio ν and density ρ (fixed)
#   Scene, make_scene  a mesh, a list of pokes, the located surface dots and hidden marker, noise σ
#   poke_duration      how long a poke's video lasts (never depends on unknowns, so frame counts match)
#   tool_y             the tool's height over time in :displacement mode

const R_BLOB        = 1.0      # blob radius
const Y_START       = 1.35     # height of the tool's centre when parked
const FRAME_DT      = 0.01     # one observed frame every 10 ms
const DT_MAX        = 2e-4     # largest simulation substep
const CFL           = 0.2      # safety factor for the substep size
const G             = 9.8      # gravity
const K_CONTACT     = 1e5      # how hard the tool pushes back per unit of overlap
const TOOL_MASS     = 0.05     # force mode: the tool's mass
const TOOL_DAMP     = 20.0     # force mode: damping on the tool's motion (stops it bouncing)
const RETRACT_TIME  = 0.20     # force mode: seconds spent pulling away
const RETRACT_SPEED = 2.0      # force mode: pull-away speed

# a single poke
Base.@kwdef struct Poke
    x::Float64 = 0.0              # horizontal tool position
    r::Float64 = 0.15             # tool tip radius (smaller = sharper)
    mode::Symbol = :displacement  # :displacement or :force
    speed::Float64 = 1.0          # displacement mode
    depth::Float64 = 0.25         # displacement mode
    F::Float64 = 0.0              # force mode
    ramp::Float64 = 0.10          # force mode: seconds to build up to F
    hold::Float64 = 0.10          # seconds held at the bottom
    settle::Float64 = 0.10        # seconds of free sagging before the tool arrives
    rebound::Float64 = 0.50       # seconds of free motion after it leaves
end

# helper: same poke, different force -> used to guess an unknown force
with_force(p::Poke, F) = Poke(x = p.x, r = p.r, mode = p.mode, speed = p.speed, depth = p.depth,
                              F = F, ramp = p.ramp, hold = p.hold, settle = p.settle, rebound = p.rebound)

Base.@kwdef struct Material
    E::Float64                 # stiffness (Young's modulus)
    α::Float64                 # damping, per second (damping rate)
    ν::Float64 = 0.4           # fixed -> Poisson's ratio 
    ρ::Float64 = 1.0           # fixed -> density 
end

# Lamé parameters μ (resists change of shape) and λ (resists change of size), plane strain (2d not 3d)
lame(mat::Material) = (mat.E / (2(1 + mat.ν)),
                       mat.E * mat.ν / ((1 + mat.ν) * (1 - 2mat.ν)))

struct Scene
    name::Symbol               
    mesh::Mesh
    pokes::Vector{Poke}
    surf::Vector{MatPoint}     # visible surface dots
    marker::MatPoint           # hidden marker
    σ::Float64                 # observation noise assumed by the model
end

# use default values for K, marker positions, and assumed noise
function make_scene(name, mesh, pokes; K = 25, marker = V2(0.15, 0.55), σ = 0.005)
    surf = [locate(mesh, p) for p in surface_dot_positions(K)]
    Scene(name, mesh, pokes, surf, locate(mesh, marker), σ)
end

# same scene, different noise level -> used by tempered SMC
with_sigma(sc::Scene, σ) = Scene(sc.name, sc.mesh, sc.pokes, sc.surf, sc.marker, σ)

function poke_duration(poke::Poke)
    if poke.mode == :force
        poke.settle + poke.ramp + poke.hold + RETRACT_TIME + poke.rebound
    else
        t_down = (Y_START - (R_BLOB + poke.r - poke.depth)) / poke.speed
        poke.settle + 2t_down + poke.hold + poke.rebound
    end
end

n_frames(poke::Poke) = floor(Int, poke_duration(poke) / FRAME_DT)

# tool's center's y coordinate (height) at time t for :displacement mode
function tool_y(poke::Poke, t)
    y_bottom = R_BLOB + poke.r - poke.depth
    t_down = (Y_START - y_bottom) / poke.speed
    τ = t - poke.settle
    τ <= 0                   ? Y_START :
    τ <= t_down              ? Y_START - poke.speed * τ :
    τ <= t_down + poke.hold  ? y_bottom :
    τ <= 2t_down + poke.hold ? y_bottom + poke.speed * (τ - t_down - poke.hold) :
                               Y_START
end
