"""Export an odIMDP and reach-avoid specification to IntervalMDP.jl."""

import logging
import subprocess
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def _display_path(out: Path) -> Path:
    try:
        return out.resolve().relative_to(Path.cwd().resolve())
    except ValueError:
        return out


CHUNK_STATES = 20000


def _julia_state_order(dims: tuple[int, ...]):
    """Row-major state ids listed in Julia (column-major) order."""
    return np.arange(np.prod(dims)).reshape(dims).ravel(order="F")


def _build_marginal_csc(odimdp, dims: tuple[int, ...], num_actions: int, d: int):
    """Build compressed sparse column (CSC) arrays for marginal dimension d."""
    sink_row = dims[d]  # the sink is one row past the grid along d
    states = _julia_state_order(dims)
    counts_parts, row_parts, lower_parts, upper_parts = [], [], [], []

    for start in range(0, len(states), CHUNK_STATES):
        chunk = states[start:start + CHUNK_STATES]
        bounds = odimdp.marginals[d][chunk]  # (n, actions, slice + 1, 2), last is sink
        num_slice = bounds.shape[2] - 1
        first_row = odimdp.frs_idx_lb[chunk, :, d].astype(np.int64)  # (n, actions)

        rows = first_row[:, :, None] + np.arange(num_slice)
        if odimdp.partition.wrap[d]:
            rows = rows % dims[d]
        sink_column = np.full(first_row.shape + (1,), sink_row, dtype=np.int64)
        rows = np.concatenate([rows, sink_column], axis=2)

        # sort each column by row (CSC needs sorted rows)
        order = np.argsort(rows, axis=2, kind="stable")
        rows = np.take_along_axis(rows, order, axis=2)
        lo = np.take_along_axis(bounds[..., 0], order, axis=2)
        hi = np.take_along_axis(bounds[..., 1], order, axis=2)

        keep = hi > 0  # drop invalid successors
        counts_parts.append(keep.sum(axis=2).ravel())
        row_parts.append(rows[keep])
        lower_parts.append(lo[keep])
        upper_parts.append(hi[keep])

    counts = np.concatenate(counts_parts)
    colptr = np.concatenate([[0], np.cumsum(counts)])
    return (
        colptr.astype(np.int32),
        np.concatenate(row_parts).astype(np.int32),
        np.concatenate(lower_parts).astype(np.float64),
        np.concatenate(upper_parts).astype(np.float64),
    )


def _cartesian_index(s: int, dims: tuple[int, ...]) -> str:
    """1-based Julia CartesianIndex literal for the flat row-major state id's."""
    coords = (str(v + 1) for v in np.unravel_index(s, dims))
    return f"CartesianIndex({', '.join(coords)})"


def _write_marginal(out: Path, odimdp, dims: tuple[int, ...], num_actions: int, d: int):
    """Write the four CSC arrays of marginal d as raw binary buffers."""
    colptr, rowval, lower, upper = _build_marginal_csc(odimdp, dims, num_actions, d)
    arrays = (("colptr", colptr), ("rowval", rowval), ("lower", lower), ("upper", upper))
    for name, arr in arrays:
        (out / f"marginal_{d}_{name}.bin").write_bytes(arr.tobytes())


def export_odimdp(odimdp, partition, output_dir="julia", model_name="ODIMDP",
                  epsilon=1e-6, time_horizon=None) -> Path:
    """Write marginal binaries, metadata.jl and the loader/synthesis scripts; returns the folder."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    display_path = _display_path(out)  # shorter path for the logs
    logger.info("Exporting odIMDP to Julia framework at: %s", display_path)

    dim = int(partition.dimension)
    dims = tuple(int(n) for n in partition.number_per_dim)  # grid cells per dim, without sink
    actions = partition.regions['actions']                  # (1 or num_cells, num_actions, action_dim)
    num_actions = int(actions.shape[1] if actions.ndim >= 2 else len(actions))
    action_vars = (num_actions,)
    state_vars = dims[:-1] + (dims[-1] + 1,)      # one extra slice at the last dim for the sink
    num_choices = num_actions * int(np.prod(dims))  # columns per marginal

    logger.info("- Dimension: %d", dim)
    logger.info("- Source dims: %s", dims)
    logger.info("- State vars: %s (including sink slice)", state_vars)
    logger.info("- Action vars: %s", action_vars)
    logger.info("- Total choices per marginal: %d", num_choices)

    # raw CSC buffers, one marginal per dimension
    for d in range(dim):
        _write_marginal(out, odimdp, dims, num_actions, d)

    goal_idxs = list(partition.goal['idxs'])
    reach_pts = [_cartesian_index(s, dims) for s in goal_idxs]
    avoid_pts = [_cartesian_index(s, dims) for s in partition.critical['idxs']]
    s_init_str = _cartesian_index(int(odimdp.s_init), dims)
    th_str = str(time_horizon) if time_horizon is not None else "nothing"

    (out / "metadata.jl").write_text(
        f"# Model: {model_name}\n"
        f"const DIMENSION = {dim}\n"
        f"const STATE_VARS = {state_vars}\n"
        f"const SOURCE_DIMS = {dims}\n"
        f"const ACTION_VARS = {action_vars}\n"
        f"const CONVERGENCE_EPS = {epsilon}\n"
        f"const TIME_HORIZON = {th_str}\n\n"
        f"const S_INIT = {s_init_str}\n"
        f"const REACH_STATES = CartesianIndex{{{dim}}}[{', '.join(reach_pts)}]\n"
        f"const AVOID_STATES = CartesianIndex{{{dim}}}[{', '.join(avoid_pts)}]\n"
    )

    # Julia sources, filled in at export time
    (out / "load_odimdp.jl").write_text(LOADER_TEMPLATE)
    (out / "synthesis_odimdp.jl").write_text(SYNTHESIS_TEMPLATE.format(model_name=model_name))

    logger.info("odIMDP export successfully completed.")
    logger.info("Run synthesis with: julia %s/synthesis_odimdp.jl", display_path)
    return out


def run_julia_synthesis(julia_dir, threads="auto"):
    script = Path(julia_dir) / "synthesis_odimdp.jl"
    command = ["julia", f"--threads={threads}", "--project", str(script)]
    logger.info("Running: %s", " ".join(command))

    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        logger.info("[julia] %s", line.rstrip())
    process.wait()


def read_julia_results(julia_dir, dims):
    """Read value_function.bin and policy.bin into row-major arrays (absorbing state last)."""
    julia_dir = Path(julia_dir)
    dims = tuple(int(n) for n in dims)
    state_vars = dims[:-1] + (dims[-1] + 1,)  # grid plus one sink slice at the last dim

    values_full = np.fromfile(julia_dir / "value_function.bin", dtype=np.float64)
    values_full = values_full.reshape(state_vars, order="F")
    grid_slice = tuple(slice(0, n) for n in dims)  # drop the sink slices
    values_grid = values_full[grid_slice]

    policy_grid = np.fromfile(julia_dir / "policy.bin", dtype=np.int32)
    policy_grid = policy_grid.reshape(dims, order="F")

    # state ids are row-major (the absorbing state is last)
    values = np.append(values_grid.ravel(order="C"), 0.0)
    policy = np.append(policy_grid.ravel(order="C"), -1).astype(np.int32)
    return values, policy


LOADER_TEMPLATE = '''
using IntervalMDP, SparseArrays

include("metadata.jl")

# Load the marginals and build the reach-avoid spec.
function load_odimdp(dir = @__DIR__)
    # raw binary -> typed vector
    function read_bin(T, f)
        bytes = read(joinpath(dir, f))           # file -> bytes
        return Vector{T}(reinterpret(T, bytes))  # bytes -> T elements
    end

    num_choices = prod(ACTION_VARS) * prod(SOURCE_DIMS)  # one column per (cell, action)
    var_idx = ntuple(identity, DIMENSION)                # dim indices (1, 2, ...)

    # one marginal per dimension
    marginals = ntuple(DIMENSION) do d
        stem = "marginal_$(d - 1)"  # bin files are 0-based

        # CSC buffers; +1 for 1-based rows
        colptr = read_bin(Int32, "$(stem)_colptr.bin") .+ Int32(1)
        rowval = read_bin(Int32, "$(stem)_rowval.bin") .+ Int32(1)
        lower = read_bin(Float64, "$(stem)_lower.bin")
        upper = read_bin(Float64, "$(stem)_upper.bin")

        # interval boxes over the successor cells
        amb = IntervalAmbiguitySets(;
            lower = SparseMatrixCSC(STATE_VARS[d], num_choices, colptr, rowval, lower),
            upper = SparseMatrixCSC(STATE_VARS[d], num_choices, colptr, rowval, upper),
        )
        # wrap as one marginal of the joint process
        return Marginal(amb, var_idx, (1,), SOURCE_DIMS, ACTION_VARS)
    end

    # factored process: one state var per dimension
    mdp = FactoredRobustMarkovDecisionProcess(
        STATE_VARS,
        ACTION_VARS,
        SOURCE_DIMS,
        marginals,
        AllAvailableActions(ACTION_VARS),  # all actions available
        [S_INIT],
    )
    model_memory_bytes = Base.summarysize(mdp)
    model_memory_mib = model_memory_bytes / 1024^2
    println("Model memory: $(round(model_memory_mib, digits=2)) MiB ($(model_memory_bytes) bytes)")

    # unsafe: critical set + every sink outside reach
    avoid = copy(AVOID_STATES)
    reach_set = Set(REACH_STATES)
    for I in CartesianIndices(STATE_VARS)
        is_sink = any(Tuple(I) .> SOURCE_DIMS)  # some coord is a sink
        if is_sink && I ∉ reach_set
            push!(avoid, I)
        end
    end

    # finite horizon if set, infinite otherwise
    if isnothing(TIME_HORIZON)
        prop = InfiniteTimeReachAvoid(REACH_STATES, avoid, CONVERGENCE_EPS)
    else
        prop = FiniteTimeReachAvoid(REACH_STATES, avoid, TIME_HORIZON)
    end

    # pessimistic intervals, maximizing
    spec = Specification(prop, Pessimistic, Maximize)

    n_states = prod(STATE_VARS)
    println("Loaded odIMDP: dims=$(SOURCE_DIMS), states=$(n_states), reach=$(length(REACH_STATES)), avoid=$(length(avoid))")
    return mdp, spec, S_INIT
end
'''

SYNTHESIS_TEMPLATE = '''
using IntervalMDP

include("load_odimdp.jl")

# Load the model, solve it, write out the results.
println("Threads: $(Threads.nthreads())")
mdp, spec, s_init = load_odimdp()  # model, spec, init state

t_prev = Ref(time())  # mutable box for the callback

# args[1] = value vector, args[end] = iteration
progress_cb = (args...) -> begin
    dt = round(time() - t_prev[], digits=2)  # sec since last call
    t_prev[] = time()

    values = args[1]
    v_s0 = round(values[s_init], digits=6)
    v_avg = round(sum(values) / length(values), digits=6)
    println("Iter $(args[end]) | V(s0) = $v_s0 | avg(V) = $v_avg | $(dt)s")
end

println("Solving ControlSynthesisProblem...")
t_start = time()
sol = solve(ControlSynthesisProblem(mdp, spec); callback = progress_cb)
elapsed = round(time() - t_start, digits=2)  # solve time in sec

iterations = num_iterations(sol)
v_init = value_function(sol)[s_init]  # value of the init state
println("Done in $(elapsed)s | Iterations: $(iterations) | V(s0): $(v_init)")

# key: value lines for the results file
results_path = joinpath(@__DIR__, "synthesis_results.txt")
report = string(
    "Model: {model_name}\\n",
    "Iterations: $(iterations)\\n",
    "SolveTimeSeconds: $(elapsed)\\n",
    "InitialState: $s_init\\n",
    "InitialValue: $v_init\\n",
)
write(results_path, report)
write(joinpath(@__DIR__, "value_function.bin"), Float64.(vec(value_function(sol))))

# 0-based action per grid cell, -1 for reach/avoid cells
actions = strategy(sol).strategy
policy_grid = zeros(Int32, SOURCE_DIMS)
for cell in CartesianIndices(SOURCE_DIMS)
    policy_grid[cell] = actions[cell][1] - 1
end
for cell in REACH_STATES
    policy_grid[cell] = -1
end
for cell in AVOID_STATES
    policy_grid[cell] = -1
end
write(joinpath(@__DIR__, "policy.bin"), vec(policy_grid))
'''
