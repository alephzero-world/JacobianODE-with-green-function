"""Run a one-seed, resource-measuring FHN pilot for JacobianODE and SPIN Stage 1."""

import argparse
import csv
from datetime import datetime, timezone
from functools import partial
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
EXPERIMENT = CODE / "experiments" / "exp_gpu_pilot"
DATA_DIR = CODE / "experiments" / "exp05_fhn" / "datasets" / "paper_sampling"
SPIN_COMMIT = "3010e2b991df5ab92091855a2164af0f49b577fb"
WIDTHS = (512, 512)
BATCH_SIZE = 16
GREEN_HORIZON_STEPS = 5
GREEN_SUBSTEPS = 8
GREEN_ROLLOUT_ARM = "scaled_jacobianode_green_rollout"
GREEN_JACOBIAN_ARM = "green_jacobianode"
GREEN_ARMS = (GREEN_ROLLOUT_ARM, GREEN_JACOBIAN_ARM)
GREEN_LINE_RESET_ARM = "scaled_jacobianode_green_line_reset"
STEPS_PER_EPOCH = 78  # 1,248 training windows / batch size 16
MAX_EPOCHS = 1000
DEFAULT_STEPS = STEPS_PER_EPOCH * MAX_EPOCHS
PLATEAU_START_EPOCH = 10
PLATEAU_PATIENCE = 10
PLATEAU_IMPROVEMENT = 0.001
PLATEAU_CONFIG = dict(
    plateau_start_epoch=PLATEAU_START_EPOCH,
    plateau_patience=PLATEAU_PATIENCE,
    plateau_min_relative_improvement=PLATEAU_IMPROVEMENT,
    plateau_monitor="mean validation clean-state MSE",
    plateau_reference="best qualifying validation MSE since plateau_start_epoch",
)
sys.path.insert(0, str(CODE))

from experiments.exp13_converged_quadrature.common import digest, windows, write


def load_spin():
    source = ROOT.parent / "reference_code" / "SPIN-ODE-v1.0.0"
    if not source.is_dir():
        source = CODE / ".spin-ode-v1.0.0"
    if not source.is_dir():
        raise SystemExit(
            "Pinned SPIN-ODE v1.0.0 source is missing; "
            "run SETUP_FHN_GPU_PILOT.sh first."
        )
    import subprocess

    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--", "nn_jax.py"],
        text=True,
    )
    if revision != SPIN_COMMIT or changes:
        raise SystemExit(f"SPIN source revision mismatch at {source}: {revision}")
    sys.path.insert(0, str(source))
    from nn_jax import NeuralODE, ScaleMLP, ScaleMSELoss
    return NeuralODE, ScaleMLP, ScaleMSELoss, source


def load_data(noise_percent):
    import numpy as np

    path = DATA_DIR / f"fhn_noise_{noise_percent:02d}.npz"
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest["files"][path.name]["sha256"]
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"FHN data hash mismatch for {path.name}: {actual}")
    with np.load(path, allow_pickle=False) as archive:
        result = {}
        for split in ("train", "val", "test"):
            ids = archive[f"{split}_ids"]
            result[split] = {
                "ids": ids.copy(),
                "observed": archive["values"][ids].copy(),
                "clean": archive["clean_values"][ids].copy(),
            }
    return result, manifest, actual


def reference_functions(manifest):
    if manifest.get("benchmark") == "lorenz96":
        from experiments.exp_lorenz96.system import jacobian, rhs
        return jacobian, rhs
    if manifest.get("benchmark") == "lanmm":
        from experiments.exp_lanmm.system import jacobian, rhs
        return jacobian, rhs
    from experiments.exp05_fhn.system import jacobian, rhs
    parameters = dict(epsilon=manifest["epsilon"], a=manifest["a"])
    return partial(jacobian, **parameters), partial(rhs, **parameters)


def finite(*values):
    import numpy as np

    return all(np.isfinite(np.asarray(value)).all() for value in values)


def update_plateau(step, val_mse, reference_mse, bad_checks):
    if step < PLATEAU_START_EPOCH * STEPS_PER_EPOCH or step % STEPS_PER_EPOCH:
        return reference_mse, bad_checks
    if reference_mse is None or (
        val_mse < reference_mse and val_mse <= reference_mse * (1 - PLATEAU_IMPROVEMENT)
    ):
        return val_mse, 0
    return reference_mse, bad_checks + 1


def device_memory(device):
    stats = device.memory_stats() or {}
    tracked = {"peak_bytes_in_use", "bytes_in_use", "peak_bytes_reserved", "bytes_reserved"}
    return {key: int(value) for key, value in stats.items() if key in tracked}


def reset_device_memory(device):
    reset = getattr(device, "reset_memory_stats", None)
    if reset is not None:
        reset()


def gpu_metadata():
    import subprocess

    try:
        query = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
        output = subprocess.check_output(query, text=True, stderr=subprocess.DEVNULL).strip()
        return output.splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def output_directory(arm, seed):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S_%fZ")
    path = EXPERIMENT / "outputs" / f"{stamp}_{arm}_seed{seed}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def trapezoid_rule(points):
    import numpy as np

    weights = np.ones(points) / (points - 1)
    weights[[0, -1]] *= .5
    return np.linspace(0., 1., points), weights


def prepare_jacobian(windows_array, dt, warmup, nodes, weights, CubicSpline, *, green_steps=0,
                     paper_training=False):
    import numpy as np

    knots = np.arange(warmup) * dt
    if paper_training:
        anchor_nodes, anchor_weights = trapezoid_rule(4 * (warmup - 1) + 2)
        sample_times = knots[-1] * anchor_nodes
        integral_weights = sample_times * knots[-1] * anchor_weights
    else:
        sample_times = (knots[:-1, None] + dt * nodes).reshape(-1)
        integral_weights = sample_times * np.tile(dt * weights, warmup - 1)
    if green_steps:
        if windows_array.shape[1] < warmup + green_steps:
            raise ValueError("Green horizon exceeds the observation window")
        future_knots = dt * np.arange(green_steps + 1)
        stage_times = (dt / GREEN_SUBSTEPS) * (
            np.arange(green_steps * GREEN_SUBSTEPS)[:, None] + np.arange(4) / 3
        )
    batches = []
    for batch in windows_array:
        spline = CubicSpline(knots, batch[:warmup], axis=0, bc_type="natural")
        prepared = (
            batch,
            spline(sample_times),
            spline(sample_times, 1) * integral_weights[:, None],
        )
        if green_steps:
            reference = CubicSpline(
                future_knots, batch[warmup - 1:warmup + green_steps], axis=0, bc_type="natural"
            )
            prepared += (spline(knots[-1], 1), reference(stage_times))
        batches.append(prepared)
    return tuple(map(lambda values: np.asarray(values), zip(*batches)))


def jacobian_arm(args, data, manifest, data_hash, device, jax, jnp, np, optax):
    from scipy.interpolate import CubicSpline
    from experiments.exp13_converged_quadrature.evaluation import metrics
    from experiments.exp13_converged_quadrature.numerics import gaussian_arrays
    from experiments.exp_gpu_pilot.progress import Checkpoints, analyze_run, reached_time_limit, save_weights

    main_run = getattr(args, "main_run", None)
    paper_training = getattr(args, "paper_training", False)
    accumulation = 4 if paper_training else 1
    updates_per_epoch = math.ceil(STEPS_PER_EPOCH / accumulation)
    initial_lr = 1e-4 if paper_training else 1e-3
    loop_weight = .001 if paper_training else .01
    rk_substeps = 1 if paper_training else 8
    scaling_mode = getattr(
        args, "jacobian_scaling", "coordinate" if getattr(args, "coordinate_scaled", True) else "none"
    )
    coordinate_scaled = scaling_mode == "coordinate"
    name = "Scaled JacobianODE" if main_run and scaling_mode != "none" else "JacobianODE"
    green_weight = getattr(args, "green_weight", 0.)
    plateau_patience = getattr(args, "plateau_patience", PLATEAU_PATIENCE)
    fixed_time_budget = bool(getattr(args, "fixed_time_budget", False))
    green_line_reset = args.arm == GREEN_LINE_RESET_ARM
    green_rollout = args.arm in (*GREEN_ARMS, GREEN_LINE_RESET_ARM)
    if green_weight:
        name += " + Green loss"
    if green_line_reset:
        name = "Scaled JacobianODE with Green rollout and output-point line reset"
    elif green_rollout:
        name = "Green-JacobianODE" if scaling_mode == "none" else "Scaled JacobianODE with Green rollout"
    dt = manifest["dt"]
    warmup = manifest["warmup"]
    true_jacobian, rhs = reference_functions(manifest)
    train = windows(data["train"]["observed"])
    dim = train.shape[-1]
    if len(train) != STEPS_PER_EPOCH * BATCH_SIZE:
        raise ValueError(
            f"Expected {STEPS_PER_EPOCH * BATCH_SIZE} training windows for the "
            f"{STEPS_PER_EPOCH}-update epoch, got {len(train)}"
        )
    val = windows(data["val"]["observed"])
    test = windows(data["test"]["observed"])
    train_clean = windows(data["train"]["clean"])
    val_clean = windows(data["val"]["clean"])
    test_clean = windows(data["test"]["clean"])
    minimum = data["train"]["observed"].min(axis=(0, 1))
    ranges = np.ptp(data["train"]["observed"], axis=(0, 1))
    if not np.isfinite(ranges).all() or (ranges <= 0).any():
        raise ValueError("Training ranges must be finite and positive")
    if coordinate_scaled:
        jacobian_scale = jnp.asarray(ranges[:, None] / ranges[None, :])
    elif scaling_mode == "output_only":
        jacobian_scale = jnp.asarray(ranges[:, None])
    elif scaling_mode == "none":
        jacobian_scale = None
    else:
        raise ValueError(f"Unknown Jacobian scaling mode: {scaling_mode!r}")
    nodes, weights = gaussian_arrays(16)
    line_rule = trapezoid_rule(20) if paper_training else gaussian_arrays(24)
    line_nodes, line_weights = map(jnp.asarray, line_rule)
    train_prepared = prepare_jacobian(
        train, dt, warmup, nodes, weights, CubicSpline,
        green_steps=GREEN_HORIZON_STEPS if green_weight else 0, paper_training=paper_training,
    )
    val_prepared = prepare_jacobian(val, dt, warmup, nodes, weights, CubicSpline, paper_training=paper_training)
    test_prepared = prepare_jacobian(test, dt, warmup, nodes, weights, CubicSpline, paper_training=paper_training)
    test_clean_prepared = prepare_jacobian(test_clean, dt, warmup, nodes, weights, CubicSpline, paper_training=paper_training)
    rollout = data["test"]["observed"][:, :warmup + 100]
    rollout_prepared = prepare_jacobian(rollout, dt, warmup, nodes, weights, CubicSpline, paper_training=paper_training)
    dim_layers = list(zip([dim, *WIDTHS], [*WIDTHS, dim**2]))

    def initialize(seed):
        rng = np.random.default_rng(seed)
        parts = []
        for ins, outs in dim_layers:
            bound = 1 / math.sqrt(ins)
            parts.extend((rng.uniform(-bound, bound, (ins, outs)).reshape(-1),
                          rng.uniform(-bound, bound, outs)))
        return np.concatenate(parts)

    def physical_jacobian(theta, state):
        value = (state - jnp.asarray(minimum)) / jnp.asarray(ranges) if coordinate_scaled else state
        offset = 0
        for index, (ins, outs) in enumerate(dim_layers):
            count = ins * outs
            weight = theta[offset:offset + count].reshape(ins, outs)
            offset += count
            bias = theta[offset:offset + outs]
            offset += outs
            value = value @ weight + bias
            if index < len(WIDTHS):
                value = jax.nn.silu(value)
        matrix = value.reshape(*state.shape[:-1], dim, dim)
        return matrix if jacobian_scale is None else matrix * jacobian_scale

    def line_increment(theta, anchor, state):
        delta = state - anchor
        node_shape = (1,) * (delta.ndim - 1) + (line_nodes.shape[0], 1)
        points = anchor[..., None, :] + line_nodes.reshape(node_shape) * delta[..., None, :]
        matrices = physical_jacobian(theta, points)
        return jnp.einsum("...qij,...j,q->...i", matrices, delta, line_weights)

    def anchor_velocity(theta, batch, states, weighted_velocity):
        increment = jnp.einsum("bqij,bqj->bi", physical_jacobian(theta, states), weighted_velocity)
        return (batch[:, warmup - 1] - batch[:, 0] + increment) / ((warmup - 1) * dt)

    def field(theta, anchor, velocity, state):
        return velocity + line_increment(theta, anchor, state)

    def integrate_observation(state, rhs):
        h = dt / rk_substeps

        def rk_step(_, current):
            k1 = rhs(current)
            k2 = rhs(current + h * k1 / 3)
            k3 = rhs(current + h * (k2 - k1 / 3))
            k4 = rhs(current + h * (k1 - k2 + k3))
            return current + h * (k1 + 3 * k2 + 3 * k3 + k4) / 8

        return jax.lax.fori_loop(0, rk_substeps, rk_step, state)

    def integrate(state, theta, anchor, velocity, steps):
        def rhs(current):
            return field(theta, anchor, velocity, current)

        def observation(current, _):
            next_state = integrate_observation(current, rhs)
            return next_state, next_state

        _, prediction = jax.lax.scan(observation, state, None, length=steps)
        return prediction.swapaxes(0, 1)

    def predict_green(theta, batch, anchor, initial_velocity, alpha, teacher_forcing):
        def rhs(current):
            position, velocity = current[:, 0], current[:, 1]
            acceleration = jnp.einsum("bij,bj->bi", physical_jacobian(theta, position), velocity)
            return jnp.stack((velocity, acceleration), axis=1)

        def observation(current, target):
            propagated = integrate_observation(current, rhs)
            position, velocity = propagated[:, 0], propagated[:, 1]
            if green_line_reset or teacher_forcing:
                corrected = (1 - alpha) * position + alpha * target if teacher_forcing else position
                reconstructed = field(theta, anchor, initial_velocity, corrected)
                if not green_line_reset:
                    # Fade out the velocity correction with the same schedule as the position correction.
                    reconstructed = (1 - alpha) * velocity + alpha * reconstructed
                propagated = jnp.stack((corrected, reconstructed), axis=1)
            return propagated, position

        initial = jnp.stack((anchor, initial_velocity), axis=1)
        targets = batch[:, warmup:].swapaxes(0, 1) if teacher_forcing else None
        _, prediction = jax.lax.scan(observation, initial, targets, length=batch.shape[1] - warmup)
        return prediction.swapaxes(0, 1)

    def predict(theta, prepared, alpha=0., teacher_forcing=False):
        batch, states, weighted_velocity = prepared
        anchor = batch[:, warmup - 1]
        velocity = anchor_velocity(theta, batch, states, weighted_velocity)
        if green_rollout:
            future = predict_green(theta, batch, anchor, velocity, alpha, teacher_forcing)
        elif teacher_forcing:
            def observation(current, target):
                value = integrate(current, theta, anchor, velocity, 1)[:, 0]
                return (1 - alpha) * value + alpha * target, value
            _, future = jax.lax.scan(observation, anchor, batch[:, warmup:].swapaxes(0, 1))
            future = future.swapaxes(0, 1)
        else:
            future = integrate(anchor, theta, anchor, velocity, batch.shape[1] - warmup)
        return jnp.concatenate((batch[:, :warmup], future), axis=1)

    def green_displacement(theta, velocity, states):
        h = dt / GREEN_SUBSTEPS
        matrices = physical_jacobian(theta, states).swapaxes(0, 1)

        def rk_step(carry, stages):
            v, displacement = carry
            a1, a2, a3, a4 = stages.swapaxes(0, 1)
            k1 = a1 @ v
            v2 = v + h * k1 / 3
            k2 = a2 @ v2
            v3 = v + h * (k2 - k1 / 3)
            k3 = a3 @ v3
            v4 = v + h * (k1 - k2 + k3)
            k4 = a4 @ v4
            next_v = v + h * (k1 + 3 * k2 + 3 * k3 + k4) / 8
            next_displacement = displacement + h * (v + 3 * v2 + 3 * v3 + v4) / 8
            return (next_v, next_displacement), None

        velocity = velocity[..., None]
        (_, displacement), _ = jax.lax.scan(rk_step, (velocity, jnp.zeros_like(velocity)), matrices)
        return displacement[..., 0]

    def objective(theta, prepared, loop_indices, alpha, teacher_forcing):
        batch = prepared[0]
        prediction = predict(theta, prepared[:3], alpha, teacher_forcing)
        error = prediction[:, warmup:] - batch[:, warmup:]
        if not paper_training:
            error /= jnp.asarray(ranges)
        trajectory_loss = jnp.mean(jnp.square(error))
        vertices = batch.reshape(-1, dim)[loop_indices]
        residual = line_increment(theta, vertices, jnp.roll(vertices, -1, axis=1)).sum(axis=1)
        loop_loss = jnp.mean(jnp.square(residual))
        loss = trajectory_loss + loop_weight * loop_loss
        if not green_weight:
            return loss, (trajectory_loss, loop_loss) if paper_training else ()
        predicted_delta = green_displacement(theta, prepared[3], prepared[4])
        observed_delta = batch[:, warmup - 1 + GREEN_HORIZON_STEPS] - batch[:, warmup - 1]
        assert predicted_delta.shape == observed_delta.shape
        green_loss = jnp.mean(jnp.square((predicted_delta - observed_delta) / ranges))
        return loss + green_weight * green_loss, (trajectory_loss, loop_loss, green_loss)

    @jax.jit
    def forecast(theta, prepared):
        return predict(theta, prepared)

    def forecast_batches(theta, prepared):
        if main_run or getattr(args, "replay", None):
            return np.concatenate([
                np.asarray(forecast(theta, tuple(x[start:start + BATCH_SIZE] for x in prepared)))
                for start in range(0, len(prepared[0]), BATCH_SIZE)
            ])
        return np.asarray(forecast(theta, prepared))

    jacobian_at = jax.jit(physical_jacobian)

    @jax.jit
    def forcing_target(theta, states):
        # A single QR column is equivalent to propagating and normalizing a vector.
        matrix_exp = jax.vmap(jax.scipy.linalg.expm)
        vector = jnp.broadcast_to(jnp.eye(dim)[0], (states.shape[0], dim))

        def advance(vector, jacobians):
            mapped = jnp.einsum("bij,bj->bi", matrix_exp(dt * jacobians), vector)
            size = jnp.maximum(jnp.linalg.norm(mapped, axis=-1), jnp.finfo(mapped.dtype).tiny)
            return mapped / size[:, None], jnp.log(size)

        _, gains = jax.lax.scan(advance, vector, physical_jacobian(theta, states).swapaxes(0, 1))
        return jnp.maximum(0., -jnp.expm1(-jnp.max(jnp.mean(gains, axis=0))))

    def evaluate_test(theta):
        points = data["test"]["clean"].reshape(-1, dim)
        anchors = test[:, warmup - 1]
        arrays = dict(
            windows_true=test_clean,
            windows_pred=forecast_batches(theta, test_prepared),
            windows_pred_clean_input=forecast_batches(theta, test_clean_prepared),
            rollout_true=data["test"]["clean"][:, :warmup + 100],
            rollout_pred=forecast_batches(theta, rollout_prepared),
            jacobian_states=points,
            jacobian_true=true_jacobian(points),
            jacobian_pred=np.asarray(jacobian_at(theta, jnp.asarray(points))),
            vector_field_true=rhs(anchors),
            vector_field_pred=np.asarray(anchor_velocity(theta, *test_prepared)),
        )
        return arrays

    if getattr(args, "replay", None):
        return analyze_run(args, data, manifest, lambda weights: jnp.asarray(weights["theta"]),
                           jacobian_at, lambda theta: metrics(evaluate_test(theta), w=warmup), true_jacobian)

    loss_grad = jax.jit(jax.value_and_grad(objective, argnums=0, has_aux=True), static_argnums=4)
    theta = jnp.asarray(initialize(args.seed), dtype=jnp.float64)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), *(
        (optax.scale_by_adam(), optax.add_decayed_weights(1e-4)) if paper_training
        else (optax.adamw(initial_lr, weight_decay=1e-4),)
    ))
    state = optimizer.init(theta)

    @jax.jit
    def update(theta, state, grads, lr):
        changes, state = optimizer.update(grads, state, theta)
        if paper_training:
            changes = -lr * changes
        return optax.apply_updates(theta, changes), state

    if args.check:
        small = tuple(jnp.asarray(x[:BATCH_SIZE]) for x in train_prepared)
        indices = jnp.tile(jnp.arange(20), (BATCH_SIZE, 1))
        (loss, components), grads = loss_grad(theta, small, indices, 1., True)
        prediction = forecast(theta, tuple(jnp.asarray(x[:2]) for x in val_prepared))
        if prediction.shape != (2, 25, dim) or not finite(loss, grads, prediction, *components):
            raise FloatingPointError("JacobianODE preflight produced invalid values")
        if paper_training:
            target = float(forcing_target(theta, small[0]))
            checked_theta, _ = update(theta, state, grads, initial_lr)
            if not 0 <= target <= 1 or not finite(checked_theta):
                raise FloatingPointError("Paper-settings teacher forcing or AdamW preflight failed")
            print(f"Paper settings preflight: forcing target={target:.6g}, AdamW update finite", flush=True)
        if green_rollout:
            (free_loss, _), free_grads = loss_grad(theta, small, indices, 0., False)
            if not finite(free_loss, free_grads):
                raise FloatingPointError("Green rollout preflight produced invalid free-rollout gradients")
        print(
            f"JacobianODE preflight passed: output={prediction.shape}, "
            f"parameters={theta.size}",
            flush=True,
        )
        return None

    reset_device_memory(device)
    output = main_run or output_directory("jacobianode", args.seed)
    scaling = {"minimum": minimum.tolist(), "range": ranges.tolist()}
    config = dict(
        method=name,
        seed=args.seed,
        widths=list(WIDTHS),
        parameters=int(theta.size),
        data_file=manifest.get("data_file", f"fhn_noise_{args.noise_percent:02d}.npz"),
        data_sha256=data_hash,
        noise_percent=args.noise_percent,
        dtype="float64",
        device=str(device),
        gpu=gpu_metadata(),
        backend="JAX",
        solver="RK4 3/8 x8",
        path_quadrature="Gauss-Legendre 16 anchor / 24 line",
        loss="range-normalized future-state MSE + 0.01 physical loop MSE",
        optimizer="clipped AdamW",
        learning_rate=initial_lr,
        weight_decay=1e-4,
        gradient_clip_norm=1.0,
        batch_size=BATCH_SIZE,
        max_updates=args.steps,
        max_epochs=MAX_EPOCHS,
        validation_frequency="end_of_epoch",
        **PLATEAU_CONFIG,
        teacher_forcing_decay_updates=720,
        scaling=scaling,
    )
    if main_run:
        config.update(arm=args.arm, jacobian_scaling=scaling_mode, coordinate_scaled=coordinate_scaled,
                      max_minutes=args.max_minutes or None, checkpoint_every_epochs=args.checkpoint_every)
        config["plateau_patience"] = plateau_patience
        config["fixed_time_budget"] = fixed_time_budget
        config["plateau_stops_training"] = not fixed_time_budget
    if fixed_time_budget:
        config["max_epochs"] = math.ceil(args.steps / updates_per_epoch)
    if paper_training:
        config.pop("teacher_forcing_decay_updates")
        config.update(
            solver="RK4 3/8 x1", path_quadrature="Trapezoid 58 anchor / 20 line",
            loss="physical future-state MSE + 0.001 physical loop MSE",
            loop_closure_weight=loop_weight, gradient_accumulation_batches=accumulation,
            minimum_learning_rate=1e-6, learning_rate_schedule="paper D.8.4, k=1",
            teacher_forcing_initial=1., teacher_forcing_gamma=.999,
            teacher_forcing_update_interval_batches=5, window_stride=25,
        )
    if fixed_time_budget or manifest.get("benchmark") == "lanmm":
        config["benchmark"] = manifest.get("benchmark", "fhn")
        noise_metadata = {**manifest, **manifest.get("files", {}).get(config["data_file"], {})}
        config["observation_noise"] = {key: noise_metadata[key] for key in (
            "noise_policy", "noise_seed", "noise_signal_power_train", "noise_std_per_coordinate",
            "clean_rms_train_by_channel", "noise_rms_train_by_channel", "clean_data_sha256",
            "observed_sha256",
        ) if key in noise_metadata}
    if green_line_reset:
        config.update(trajectory_solver="green_velocity_line_reset",
                      velocity_reset="at output points, using the fixed observed anchor",
                      teacher_forcing_velocity="reconstruct velocity at corrected state")
    elif green_rollout:
        config.update(trajectory_solver="green_velocity",
                      teacher_forcing_velocity="blend propagated and reconstructed velocity at corrected state")
    if green_weight:
        config.update(loss=config["loss"] + f" + {green_weight:g} range-normalized Green displacement MSE",
                      green_weight=green_weight, green_horizon_steps=GREEN_HORIZON_STEPS,
                      green_horizon_seconds=GREEN_HORIZON_STEPS * dt,
                      green_velocity="past-only natural cubic spline endpoint derivative",
                      green_solver=f"RK4 3/8 x{GREEN_SUBSTEPS} on observed natural cubic spline")
    write(output / "config.json", config)
    rng = np.random.default_rng(args.seed)
    loop_rng = np.random.RandomState(args.seed)
    best_val = float("inf")
    plateau_reference = None
    bad_checks = 0
    stop_reason = "max_updates"
    best_step = 0
    best_theta = theta
    first_update_seconds = None
    checkpoints = Checkpoints(output, args.checkpoint_every, updates_per_epoch) if main_run else None
    if checkpoints:
        checkpoints.record(0, 0., None, initial_lr, {"theta": np.asarray(theta)})
    train_start = time.perf_counter()
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        history = csv.writer(stream)
        columns = ("step", "train_last_batch_loss" if main_run else "train_loss",
                   "val_clean_mse", "bad_checks", "elapsed_seconds")
        if main_run:
            columns += ("epoch", "learning_rate")
        if green_weight:
            columns += ("train_last_batch_trajectory_loss", "train_last_batch_loop_loss",
                        "train_last_batch_green_loss")
        elif paper_training:
            columns += ("train_last_batch_trajectory_loss", "train_last_batch_loop_loss", "teacher_forcing_alpha")
        history.writerow(columns)
        step, ended = 0, False
        alpha, lr = 1., initial_lr
        while step < args.steps and (fixed_time_budget or bad_checks < plateau_patience):
            order = rng.permutation(len(train))
            grad_sum, pending = None, 0
            for offset in range(0, len(order), BATCH_SIZE):
                if step >= args.steps:
                    break
                indices = order[offset:offset + BATCH_SIZE]
                if len(indices) < BATCH_SIZE:
                    continue
                batch = tuple(jnp.asarray(value[indices]) for value in train_prepared)
                if paper_training:
                    if (offset // BATCH_SIZE + 1) % 5 == 0:
                        alpha = .999 * alpha + .001 * float(forcing_target(theta, batch[0]))
                        lr = 1e-6 + (initial_lr - 1e-6) * alpha / (alpha + (1 - alpha) * math.exp(-alpha))
                else:
                    alpha = max(0., 1 - step / 720)
                loop_indices = loop_rng.choice(len(indices) * 25, (len(indices), 20))
                start = time.perf_counter()
                (loss, components), grads = loss_grad(theta, batch, jnp.asarray(loop_indices), alpha, alpha > 0)
                if paper_training:
                    if not finite(alpha, loss, grads, *components):
                        raise FloatingPointError(f"Nonfinite JacobianODE gradient after {step} updates: {output}")
                    grad_sum = grads if grad_sum is None else grad_sum + grads
                    pending += 1
                    if (pending < accumulation and offset + BATCH_SIZE < len(order)
                            and not reached_time_limit(args, train_start)):
                        continue
                    grads = grad_sum / pending
                    grad_sum, pending = None, 0
                theta, state = update(theta, state, grads, lr)
                jax.block_until_ready(theta)
                elapsed = time.perf_counter() - start
                step += 1
                if first_update_seconds is None:
                    first_update_seconds = elapsed
                if not finite(loss, grads, theta, *components):
                    raise FloatingPointError(
                        f"Nonfinite JacobianODE update at step {step}; "
                        f"partial results: {output}"
                    )
                time_limit = main_run and reached_time_limit(args, train_start)
                if offset + BATCH_SIZE < len(order) and step != args.steps and not time_limit:
                    continue
                prediction = forecast_batches(theta, val_prepared)
                val_mse = float(np.mean((prediction[:, warmup:] - val_clean[:, warmup:]) ** 2))
                if not np.isfinite(val_mse) and not paper_training:
                    raise FloatingPointError(f"Nonfinite JacobianODE validation at step {step}")
                if not np.isfinite(val_mse):
                    val_mse = float("inf")
                if val_mse < best_val:
                    best_val, best_step, best_theta = val_mse, step, theta
                    save_weights(output / "best_params.npz", {"theta": np.asarray(best_theta)})
                plateau_reference, bad_checks = update_plateau(
                    step, val_mse, plateau_reference, bad_checks
                )
                if bad_checks >= plateau_patience and not fixed_time_budget:
                    stop_reason = "validation_plateau"
                elif main_run and reached_time_limit(args, train_start):
                    stop_reason = "time_limit"
                ended = step == args.steps or stop_reason != "max_updates"
                elapsed = time.perf_counter() - train_start
                logged_mse = val_mse if math.isfinite(val_mse) else None
                row = (step, float(loss), logged_mse, bad_checks, elapsed)
                if main_run:
                    row += (step / updates_per_epoch, lr)
                extra = tuple(map(float, components))
                history.writerow((*row, *extra, alpha) if paper_training else (*row, *extra))
                stream.flush()
                if checkpoints:
                    checkpoints.record(step, elapsed, logged_mse, lr, {"theta": np.asarray(theta)}, final=ended)
                print(
                    f"{name} step {step}/{args.steps} | "
                    f"val clean MSE {val_mse:.6g} | "
                    f"plateau {bad_checks}/{plateau_patience}",
                    flush=True,
                )
                if ended:
                    break
            if ended:
                break
    train_seconds = time.perf_counter() - train_start
    if best_step == 0:
        raise FloatingPointError(f"No checkpoint with finite validation MSE: {output}")
    training_gpu_memory = device_memory(device)
    arrays = evaluate_test(best_theta)
    result = dict(
        **metrics(arrays, w=warmup),
        best_step=best_step,
        best_validation_clean_mse=best_val,
        optimizer_updates=step,
        stop_reason=stop_reason,
        plateau_patience=plateau_patience,
        plateau_reached=(bad_checks >= plateau_patience),
        fixed_time_budget=fixed_time_budget,
        train_seconds=train_seconds,
        first_update_seconds=first_update_seconds,
        steady_updates_per_second=(step - 1) / max(
            train_seconds - (first_update_seconds or 0), 1e-9
        ),
        training_gpu_memory_bytes=training_gpu_memory,
        gpu=gpu_metadata(),
    )
    np.savez_compressed(output / "predictions.npz", **arrays)
    write(output / "metrics.json", result)
    print(f"{name} result: {output}", flush=True)
    return output


def spin_arm(args, data, manifest, data_hash, device, jax, jnp, np, optax, nnx):
    from experiments.exp13_converged_quadrature.evaluation import metrics
    from experiments.exp_gpu_pilot.progress import Checkpoints, analyze_run, reached_time_limit, save_weights

    main_run = getattr(args, "main_run", None)
    plateau_patience = getattr(args, "plateau_patience", PLATEAU_PATIENCE)
    fixed_time_budget = getattr(args, "fixed_time_budget", False)
    patience = getattr(args, "spin_lr_patience", 0) * STEPS_PER_EPOCH
    NeuralODE, ScaleMLP, ScaleMSELoss, source = load_spin()
    warmup = manifest["warmup"]
    dt = manifest["dt"]
    true_jacobian, rhs = reference_functions(manifest)
    train = windows(data["train"]["observed"])
    dim = train.shape[-1]
    if len(train) != STEPS_PER_EPOCH * BATCH_SIZE:
        raise ValueError(
            f"Expected {STEPS_PER_EPOCH * BATCH_SIZE} training windows for the "
            f"{STEPS_PER_EPOCH}-update epoch, got {len(train)}"
        )
    val = windows(data["val"]["observed"])
    val_clean = windows(data["val"]["clean"])
    test = windows(data["test"]["observed"])
    test_clean = windows(data["test"]["clean"])
    minimum = data["train"]["observed"].min(axis=(0, 1))
    ranges = np.ptp(data["train"]["observed"], axis=(0, 1))
    if not np.isfinite(ranges).all() or (ranges <= 0).any():
        raise ValueError("Training ranges must be finite and positive")
    scaling = {"yMin": minimum, "yScale": ranges, "ytScale": ranges / manifest["t_end"]}
    times = jnp.arange(11, dtype=jnp.float64) * dt
    long_times = jnp.arange(101, dtype=jnp.float64) * dt

    with jax.default_device(device):
        model = NeuralODE(ScaleMLP(dim, 0, scaling, hidden_size=WIDTHS[0], rngs=nnx.Rngs(args.seed)))
        nnx.update(
            model,
            jax.tree.map(
                lambda value: value.astype(jnp.float64),
                nnx.state(model, nnx.Param),
            ),
        )
        parameter_count = sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)))
        expected_parameters = sum((ins + 1) * outs for ins, outs in zip([dim, *WIDTHS], [*WIDTHS, dim]))
        if parameter_count != expected_parameters:
            raise ValueError(f"Unexpected SPIN parameter count: {parameter_count}")

        @nnx.jit
        def predict(model, initial, time_values):
            return model(initial, time_values)[:, 1:]

        def objective(model, batch):
            prediction = model(batch[:, warmup - 1], times)[:, 1:]
            return ScaleMSELoss(prediction, batch[:, warmup:], jnp.asarray(ranges))

        @nnx.jit
        def train_step(model, optimizer, batch):
            loss, grads = nnx.value_and_grad(objective)(model, batch)
            if patience:
                optimizer.update(model, grads, value=loss)
            else:
                optimizer.update(model, grads)
            return loss, optax.global_norm(grads)

        def forecast(initial_model, values, time_values):
            outputs = []
            for start in range(0, len(values), BATCH_SIZE):
                initial = jnp.asarray(values[start:start + BATCH_SIZE, warmup - 1])
                outputs.append(np.asarray(predict(initial_model, initial, time_values)))
            return np.concatenate((values[:, :warmup], np.concatenate(outputs)), axis=1)

        @nnx.jit
        def jacobian_prediction(initial_model, states):
            derivative = jax.jacfwd(lambda state: initial_model.ode(0., state))
            return jax.vmap(derivative)(states)

        def parameters(initial_model):
            return {
                f"layer{i}_{key}": np.asarray(getattr(layer, key)[...])
                for i, layer in enumerate(
                    (initial_model.ode.linear1, initial_model.ode.linear2, initial_model.ode.linear3), 1
                )
                for key in ("kernel", "bias")
            }

        def restore(weights):
            for i, layer in enumerate((model.ode.linear1, model.ode.linear2, model.ode.linear3), 1):
                for key in ("kernel", "bias"):
                    getattr(layer, key)[...] = jnp.asarray(weights[f"layer{i}_{key}"])
            return model

        def evaluate_test(initial_model):
            points = data["test"]["clean"].reshape(-1, dim)
            anchors = test[:, warmup - 1]
            return dict(
                windows_true=test_clean,
                windows_pred=forecast(initial_model, test, times),
                rollout_true=data["test"]["clean"][:, :warmup + 100],
                rollout_pred=forecast(
                    initial_model, data["test"]["observed"][:, :warmup + 100], long_times
                ),
                jacobian_states=points,
                jacobian_true=true_jacobian(points),
                jacobian_pred=np.asarray(jacobian_prediction(initial_model, points)),
                vector_field_true=rhs(anchors),
                vector_field_pred=np.asarray(initial_model.ode(0., jnp.asarray(anchors))),
            )

        if getattr(args, "replay", None):
            return analyze_run(args, data, manifest, restore, jacobian_prediction,
                               lambda trained: metrics(evaluate_test(trained), w=warmup), true_jacobian)

        if args.check:
            small = jnp.asarray(train[:BATCH_SIZE])
            loss, grads = nnx.jit(nnx.value_and_grad(objective))(model, small)
            predicted = forecast(model, val[:2], times)
            jac = jacobian_prediction(model, val[:2, warmup - 1])
            valid_shapes = predicted.shape == (2, 25, dim) and jac.shape == (2, dim, dim)
            valid_values = finite(loss, *jax.tree.leaves(grads), predicted, jac)
            if not valid_shapes or not valid_values:
                raise FloatingPointError("SPIN Stage 1 preflight produced invalid values")
            print(
                f"SPIN Stage 1 preflight passed: output={predicted.shape}, "
                f"parameters={parameter_count}",
                flush=True,
            )
            return None

        tx = optax.adam(1e-3)
        if patience:
            tx = optax.chain(tx, optax.contrib.reduce_on_plateau(patience=patience))
        optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
        output = main_run or output_directory("spin_stage1", args.seed)
        write(
            output / "config.json",
            dict(
                method="SPIN-ODE v1.0.0 Stage 1",
                upstream_commit=SPIN_COMMIT,
                upstream_source=str(source),
                seed=args.seed,
                widths=list(WIDTHS),
                parameters=parameter_count,
                data_file=manifest.get("data_file", f"fhn_noise_{args.noise_percent:02d}.npz"),
                data_sha256=data_hash,
                noise_percent=args.noise_percent,
                dtype="float64",
                device=str(device),
                backend="JAX",
                gpu=gpu_metadata(),
                solver="Kvaerno3",
                dt0=0.0002,
                rtol=1e-6,
                atol=1e-3,
                loss="training-range-normalized trajectory MSE",
                optimizer="Adam",
                learning_rate=1e-3,
                batch_size=BATCH_SIZE,
                max_updates=args.steps,
                max_epochs=MAX_EPOCHS,
                validation_frequency="end_of_epoch",
                **dict(PLATEAU_CONFIG, plateau_patience=plateau_patience),
                scaling={key: value.tolist() for key, value in scaling.items()},
                **(dict(arm=args.arm, max_minutes=args.max_minutes or None, checkpoint_every_epochs=args.checkpoint_every,
                        fixed_time_budget=fixed_time_budget, plateau_stops_training=not fixed_time_budget,
                        scheduler=(dict(name="reduce_on_plateau", monitor="batch training loss",
                                        patience_updates=patience, factor=0.1, rtol=1e-4)
                                   if patience else dict(name="none")))
                   if main_run else {}),
            ),
        )
        rng = np.random.default_rng(args.seed)
        optimizer_steps, ended = 0, False
        best_val = float("inf")
        plateau_reference = None
        bad_checks = 0
        stop_reason = "max_updates"
        best_step = 0
        best_model = nnx.clone(model)
        first_update_seconds = None
        checkpoints = Checkpoints(output, args.checkpoint_every, STEPS_PER_EPOCH,
                                  validation_targets=getattr(args, "validation_targets", None)) if main_run else None
        if checkpoints:
            checkpoints.record(0, 0., None, 1e-3, parameters(model))
        train_start = time.perf_counter()
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            history = csv.writer(stream)
            columns = ("step", "train_last_batch_loss" if main_run else "train_scaled_mse",
                       "val_clean_mse", "bad_checks", "elapsed_seconds")
            history.writerow((*columns, "epoch", "learning_rate") if main_run else columns)
            while optimizer_steps < args.steps and (fixed_time_budget or bad_checks < plateau_patience):
                order = rng.permutation(len(train))
                for start in range(0, len(order), BATCH_SIZE):
                    selection = order[start:start + BATCH_SIZE]
                    if len(selection) < BATCH_SIZE:
                        continue
                    batch = jnp.asarray(train[selection])
                    tick = time.perf_counter()
                    loss, grad_norm = train_step(model, optimizer, batch)
                    optimizer_steps += 1
                    jax.block_until_ready(loss)
                    elapsed = time.perf_counter() - tick
                    if first_update_seconds is None:
                        first_update_seconds = elapsed
                    if not finite(loss, grad_norm):
                        raise FloatingPointError(
                            f"Nonfinite SPIN update at step {optimizer_steps}; "
                            f"partial results: {output}"
                        )
                    should_validate = (
                        start + BATCH_SIZE >= len(order)
                        or optimizer_steps == args.steps
                        or (main_run and reached_time_limit(args, train_start))
                    )
                    if should_validate:
                        prediction = forecast(model, val, times)
                        val_mse = float(
                            np.mean((prediction[:, warmup:] - val_clean[:, warmup:]) ** 2)
                        )
                        if not np.isfinite(val_mse):
                            raise FloatingPointError(
                                f"Nonfinite SPIN validation at step {optimizer_steps}"
                            )
                        if val_mse < best_val:
                            best_val = val_mse
                            best_step = optimizer_steps
                            best_model = nnx.clone(model)
                            save_weights(output / "best_params.npz", parameters(best_model))
                        plateau_reference, bad_checks = update_plateau(
                            optimizer_steps, val_mse, plateau_reference, bad_checks
                        )
                        if bad_checks >= plateau_patience and not fixed_time_budget:
                            stop_reason = "validation_plateau"
                        elif main_run and reached_time_limit(args, train_start):
                            stop_reason = "time_limit"
                        ended = optimizer_steps == args.steps or stop_reason != "max_updates"
                        lr = 1e-3 * float(optimizer.opt_state[-1].scale[...]) if patience else 1e-3
                        elapsed = time.perf_counter() - train_start
                        row = (optimizer_steps, float(loss), val_mse, bad_checks, elapsed)
                        history.writerow((*row, optimizer_steps / STEPS_PER_EPOCH, lr) if main_run else row)
                        stream.flush()
                        if checkpoints:
                            checkpoints.record(optimizer_steps, elapsed, val_mse, lr, parameters(model), final=ended)
                        print(
                            f"SPIN Stage 1 step {optimizer_steps}/{args.steps} | "
                            f"val clean MSE {val_mse:.6g} | "
                            f"plateau {bad_checks}/{plateau_patience} | next LR {lr:.6g}",
                            flush=True,
                        )
                        if ended:
                            break
                if ended:
                    break
        train_seconds = time.perf_counter() - train_start
        training_gpu_memory = device_memory(device)
        arrays = evaluate_test(best_model)
        if not fixed_time_budget and (
            not finite(arrays["windows_pred"], arrays["jacobian_pred"]) or
            (not main_run and not finite(arrays["rollout_pred"]))
        ):
            raise FloatingPointError(f"Nonfinite SPIN test prediction; partial results: {output}")
        result = dict(
            **metrics(arrays, w=warmup),
            best_step=best_step,
            best_validation_clean_mse=best_val,
            optimizer_updates=optimizer_steps,
            stop_reason=stop_reason,
            plateau_patience=plateau_patience,
            plateau_reached=(bad_checks >= plateau_patience),
            fixed_time_budget=fixed_time_budget,
            train_seconds=train_seconds,
            first_update_seconds=first_update_seconds,
            steady_updates_per_second=(optimizer_steps - 1) / max(
                train_seconds - (first_update_seconds or 0), 1e-9
            ),
            training_gpu_memory_bytes=training_gpu_memory,
            gpu=gpu_metadata(),
        )
        np.savez_compressed(output / "predictions.npz", **arrays)
        write(output / "metrics.json", result)
        print(f"SPIN Stage 1 result: {output}", flush=True)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Show pilot settings without importing GPU packages.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check forward and gradients with zero updates.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Use CPU for preflight only; training requires GPU.",
    )
    parser.add_argument("--arm", choices=("jacobianode", "spin_stage1", "both"), default="both")
    parser.add_argument("--noise-percent", type=int, choices=(0, 1, 5, 10), default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Maximum updates per model (default: 1,000 epochs); plateau stopping can end training earlier.",
    )
    args = parser.parse_args()
    if args.steps < 1 or not 0 <= args.seed < 2**32:
        parser.error("steps must be positive; seed must fit uint32")
    if args.plan:
        plan = {
            "models": ["JacobianODE", "SPIN-ODE Stage 1"] if args.arm == "both" else [args.arm],
            "data": f"fhn_noise_{args.noise_percent:02d}.npz",
            "seed": args.seed,
            "hidden_dims": list(WIDTHS),
            "batch_size": BATCH_SIZE,
            "max_updates_per_model": args.steps,
            "max_epochs": MAX_EPOCHS,
            "validation_frequency": "end_of_epoch",
            **PLATEAU_CONFIG,
            "solver": {"jacobianode": "RK4 3/8 x8", "spin_stage1": "Kvaerno3"},
            "test_metrics": "clean held-out trajectories",
            "measure": ["first-update/JIT time", "steady update rate", "peak GPU memory"],
        }
        print(json.dumps(plan, indent=2))
        return
    run(args)


def run(args):
    try:
        import jax
        import jax.numpy as jnp
        import numpy as np
        import optax
        from flax import nnx
    except ImportError as exc:
        raise SystemExit(f"Missing dependency ({exc.name}); run SETUP_FHN_GPU_PILOT.sh.") from exc
    jax.config.update("jax_enable_x64", True)
    if args.cpu:
        jax.config.update("jax_platforms", "cpu")
        device = jax.devices("cpu")[0]
    else:
        if jax.default_backend() != "gpu":
            raise SystemExit(
                "JAX GPU backend is unavailable; verify the NVIDIA driver "
                "and CUDA JAX installation."
            )
        device = jax.devices("gpu")[0]
    jax.config.update("jax_default_device", device)
    dataset = getattr(args, "dataset", None)
    if dataset is None and args.cpu and not (args.check or getattr(args, "replay", None)):
        raise SystemExit("CPU mode is for --check only; omit --cpu for the GPU resource pilot.")
    if dataset is None:
        data, manifest, data_hash = load_data(args.noise_percent)
    elif getattr(args, "benchmark", None) == "lorenz96":
        from experiments.exp_lorenz96.system import load
        data, manifest, data_hash = load(dataset, noise_percent=args.noise_percent)
    else:
        from experiments.exp_lanmm.system import load
        data, manifest, data_hash = load(dataset, noise_percent=args.noise_percent)
    if getattr(args, "data_sha256", data_hash) != data_hash:
        raise SystemExit("Dataset does not match the run's recorded SHA-256.")
    if args.arm in ("spin_stage1", "both"):
        load_spin()  # Fail before training either arm if the pinned reference source is missing.
    if args.arm in ("jacobianode", "scaled_jacobianode", "scaled_jacobianode_green",
                    *GREEN_ARMS, GREEN_LINE_RESET_ARM, "both"):
        jacobian_arm(args, data, manifest, data_hash, device, jax, jnp, np, optax)
    if args.arm in ("spin_stage1", "both"):
        spin_arm(args, data, manifest, data_hash, device, jax, jnp, np, optax, nnx)


if __name__ == "__main__":
    main()
