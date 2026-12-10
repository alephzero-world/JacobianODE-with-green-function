"""Reproduce the archived FHN seed-42 training settings on a GPU."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time

from .data import benchmark_dir, fit_tau_rms_scaling, load_data, reference_functions, windows


SOURCE_DIR = Path(__file__).resolve().parent
SPIN_COMMIT = "3010e2b991df5ab92091855a2164af0f49b577fb"
WIDTHS = (512, 512)
BATCH_SIZE = 16
MODELS = {
    "JODE": ("jacobianode", "none"),
    "sJODE": ("scaled_jacobianode", "output_only"),
    "gJODE": ("green_jacobianode", "none"),
    "TS-JODE": ("scaled_jacobianode", "output_tau_rms"),
    "SPIN-Stage1": ("spin_stage1", None),
}
STEPS_PER_EPOCH = 78  # 1,248 training windows / batch size 16
MAX_EPOCHS = 1000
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
def load_spin():
    source = SOURCE_DIR / ".spin-ode-v1.0.0"
    if not source.is_dir():
        raise SystemExit(
            "Pinned SPIN-ODE v1.0.0 source is missing; "
            "run shared/fhn/setup_gpu.sh first."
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


def gaussian_arrays(points):
    import numpy as np

    nodes, weights = np.polynomial.legendre.leggauss(points)
    return (nodes + 1) / 2, weights / 2


def prepare_jacobian(windows_array, dt, warmup, nodes, weights, CubicSpline):
    import numpy as np

    knots = np.arange(warmup) * dt
    sample_times = (knots[:-1, None] + dt * nodes).reshape(-1)
    integral_weights = sample_times * np.tile(dt * weights, warmup - 1)
    batches = []
    for batch in windows_array:
        spline = CubicSpline(knots, batch[:warmup], axis=0, bc_type="natural")
        batches.append((
            batch,
            spline(sample_times),
            spline(sample_times, 1) * integral_weights[:, None],
        ))
    return tuple(map(np.asarray, zip(*batches)))


def jacobian_arm(args, data, manifest, data_hash, device, jax, jnp, np, optax):
    from scipy.interpolate import CubicSpline
    from .metrics import metrics
    from .progress import Checkpoints, reached_time_limit, save_weights, write

    scaling_mode = args.jacobian_scaling
    plateau_patience = args.plateau_patience
    fixed_time_budget = args.fixed_time_budget
    green_rollout = args.arm == "green_jacobianode"
    name = args.model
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
    tau_scaling = fit_tau_rms_scaling(data["train"], dt) if scaling_mode == "output_tau_rms" else None
    if tau_scaling is not None:
        output_row_scale = np.asarray(tau_scaling["output_row_scale"])
    elif scaling_mode == "output_only":
        output_row_scale = ranges
    else:
        output_row_scale = None
    jacobian_scale = None if output_row_scale is None else jnp.asarray(output_row_scale[:, None])

    nodes, weights = gaussian_arrays(16)
    line_nodes, line_weights = map(jnp.asarray, gaussian_arrays(24))
    train_prepared = prepare_jacobian(train, dt, warmup, nodes, weights, CubicSpline)
    val_prepared = prepare_jacobian(val, dt, warmup, nodes, weights, CubicSpline)
    test_prepared = prepare_jacobian(test, dt, warmup, nodes, weights, CubicSpline)
    rollout = data["test"]["observed"][:, :warmup + 100]
    rollout_prepared = prepare_jacobian(rollout, dt, warmup, nodes, weights, CubicSpline)
    dim_layers = list(zip([dim, *WIDTHS], [*WIDTHS, dim**2]))

    def initialize(seed):
        rng = np.random.default_rng(seed)
        parts = []
        for ins, outs in dim_layers:
            bound = 1 / math.sqrt(ins)
            parts.extend((rng.uniform(-bound, bound, (ins, outs)).reshape(-1),
                          rng.uniform(-bound, bound, outs)))
        if args.match_physical:
            row_scales = np.repeat(output_row_scale, dim)
            parts[-2] = (parts[-2].reshape(WIDTHS[-1], dim**2) / row_scales).reshape(-1)
            parts[-1] = parts[-1] / row_scales
        return np.concatenate(parts)

    def physical_jacobian(theta, state):
        value = state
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
        h = dt / 8

        def rk_step(_, current):
            k1 = rhs(current)
            k2 = rhs(current + h * k1 / 3)
            k3 = rhs(current + h * (k2 - k1 / 3))
            k4 = rhs(current + h * (k1 - k2 + k3))
            return current + h * (k1 + 3 * k2 + 3 * k3 + k4) / 8

        return jax.lax.fori_loop(0, 8, rk_step, state)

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
            if teacher_forcing:
                corrected = (1 - alpha) * position + alpha * target
                reconstructed = field(theta, anchor, initial_velocity, corrected)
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

    def objective(theta, prepared, loop_indices, alpha, teacher_forcing):
        batch = prepared[0]
        prediction = predict(theta, prepared, alpha, teacher_forcing)
        error = (prediction[:, warmup:] - batch[:, warmup:]) / jnp.asarray(ranges)
        scaled_loss = jnp.mean(jnp.square(error))
        vertices = batch.reshape(-1, dim)[loop_indices]
        residual = line_increment(theta, vertices, jnp.roll(vertices, -1, axis=1)).sum(axis=1)
        loop_loss = jnp.mean(jnp.square(residual))
        return scaled_loss + 0.01 * loop_loss

    @jax.jit
    def forecast(theta, prepared):
        return predict(theta, prepared)

    def forecast_batches(theta, prepared):
        return np.concatenate([
            np.asarray(forecast(theta, tuple(x[start:start + BATCH_SIZE] for x in prepared)))
            for start in range(0, len(prepared[0]), BATCH_SIZE)
        ])

    jacobian_at = jax.jit(physical_jacobian)

    def evaluate_test(theta):
        points = data["test"]["clean"].reshape(-1, dim)
        anchors = test[:, warmup - 1]
        arrays = dict(
            windows_true=test_clean,
            windows_pred=forecast_batches(theta, test_prepared),
            rollout_true=data["test"]["clean"][:, :warmup + 100],
            rollout_pred=forecast_batches(theta, rollout_prepared),
            jacobian_states=points,
            jacobian_true=true_jacobian(points),
            jacobian_pred=np.asarray(jacobian_at(theta, jnp.asarray(points))),
            vector_field_true=rhs(anchors),
            vector_field_pred=np.asarray(anchor_velocity(theta, *test_prepared)),
        )
        return arrays

    loss_grad = jax.jit(jax.value_and_grad(objective), static_argnums=4)
    theta = jnp.asarray(initialize(args.seed), dtype=jnp.float64)
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(1e-3, weight_decay=1e-4),
    )
    state = optimizer.init(theta)

    @jax.jit
    def update(theta, state, grads):
        changes, state = optimizer.update(grads, state, theta)
        return optax.apply_updates(theta, changes), state

    if args.check:
        small = tuple(jnp.asarray(x[:BATCH_SIZE]) for x in train_prepared)
        indices = jnp.tile(jnp.arange(20), (BATCH_SIZE, 1))
        loss, grads = loss_grad(theta, small, indices, 1., True)
        prediction = forecast(theta, tuple(jnp.asarray(x[:2]) for x in val_prepared))
        if prediction.shape != (2, 25, dim) or not finite(loss, grads, prediction):
            raise FloatingPointError("JacobianODE preflight produced invalid values")
        if green_rollout:
            free_loss, free_grads = loss_grad(theta, small, indices, 0., False)
            if not finite(free_loss, free_grads):
                raise FloatingPointError("Green rollout preflight produced invalid free-rollout gradients")
        print(
            f"JacobianODE preflight passed: output={prediction.shape}, "
            f"parameters={theta.size}",
            flush=True,
        )
        return None

    reset_device_memory(device)
    output = args.output
    scaling = {"minimum": minimum.tolist(), "range": ranges.tolist()}
    if tau_scaling is not None:
        scaling.update({
            key: value for key, value in tau_scaling.items()
            if key not in {"dt", "training_range", "trajectories"}
        })
        write(output / "scaling.json", dict(data_sha256=data_hash, **tau_scaling))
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
        learning_rate=1e-3,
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
    config.update(
        arm=args.arm, jacobian_scaling=scaling_mode, coordinate_scaled=False,
        jacobian_initialization="match-physical" if args.match_physical else "legacy",
        max_minutes=args.max_minutes, checkpoint_every_epochs=args.checkpoint_every,
        plateau_patience=plateau_patience, fixed_time_budget=fixed_time_budget,
        plateau_stops_training=not fixed_time_budget,
    )
    if fixed_time_budget:
        config["max_epochs"] = math.ceil(args.steps / STEPS_PER_EPOCH)
        config["benchmark"] = "fhn"
        noise_metadata = {**manifest, **manifest.get("files", {}).get(config["data_file"], {})}
        config["observation_noise"] = {key: noise_metadata[key] for key in (
            "noise_policy", "noise_seed", "noise_signal_power_train", "noise_std_per_coordinate",
            "clean_rms_train_by_channel", "noise_rms_train_by_channel", "clean_data_sha256",
            "observed_sha256",
        ) if key in noise_metadata}
    if green_rollout:
        config.update(trajectory_solver="green_velocity",
                      teacher_forcing_velocity="blend propagated and reconstructed velocity at corrected state")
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
    checkpoints = Checkpoints(output, args.checkpoint_every, STEPS_PER_EPOCH)
    checkpoints.record(0, 0., None, 1e-3, {"theta": np.asarray(theta)})
    train_start = time.perf_counter()
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        history = csv.writer(stream)
        history.writerow((
            "step", "train_last_batch_loss", "val_clean_mse", "bad_checks",
            "elapsed_seconds", "epoch", "learning_rate",
        ))
        step, ended = 0, False
        while step < args.steps and (fixed_time_budget or bad_checks < plateau_patience):
            order = rng.permutation(len(train))
            for offset in range(0, len(order), BATCH_SIZE):
                if step >= args.steps:
                    break
                indices = order[offset:offset + BATCH_SIZE]
                if len(indices) < BATCH_SIZE:
                    continue
                batch = tuple(jnp.asarray(value[indices]) for value in train_prepared)
                alpha = max(0., 1 - step / 720)
                loop_indices = loop_rng.choice(len(indices) * 25, (len(indices), 20))
                start = time.perf_counter()
                loss, grads = loss_grad(theta, batch, jnp.asarray(loop_indices), alpha, alpha > 0)
                theta, state = update(theta, state, grads)
                jax.block_until_ready(theta)
                elapsed = time.perf_counter() - start
                step += 1
                if first_update_seconds is None:
                    first_update_seconds = elapsed
                if not finite(loss, grads, theta):
                    raise FloatingPointError(
                        f"Nonfinite JacobianODE update at step {step}; "
                        f"partial results: {output}"
                    )
                time_limit = reached_time_limit(args, train_start)
                if offset + BATCH_SIZE < len(order) and step != args.steps and not time_limit:
                    continue
                prediction = forecast_batches(theta, val_prepared)
                val_mse = float(np.mean((prediction[:, warmup:] - val_clean[:, warmup:]) ** 2))
                if not np.isfinite(val_mse):
                    raise FloatingPointError(f"Nonfinite JacobianODE validation at step {step}")
                if val_mse < best_val:
                    best_val, best_step, best_theta = val_mse, step, theta
                    save_weights(output / "best_params.npz", {"theta": np.asarray(best_theta)})
                plateau_reference, bad_checks = update_plateau(
                    step, val_mse, plateau_reference, bad_checks
                )
                if bad_checks >= plateau_patience and not fixed_time_budget:
                    stop_reason = "validation_plateau"
                elif reached_time_limit(args, train_start):
                    stop_reason = "time_limit"
                ended = step == args.steps or stop_reason != "max_updates"
                elapsed = time.perf_counter() - train_start
                history.writerow((step, float(loss), val_mse, bad_checks, elapsed, step / STEPS_PER_EPOCH, 1e-3))
                stream.flush()
                checkpoints.record(step, elapsed, val_mse, 1e-3, {"theta": np.asarray(theta)}, final=ended)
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
    from .metrics import metrics
    from .progress import Checkpoints, reached_time_limit, save_weights, write

    plateau_patience = args.plateau_patience
    fixed_time_budget = args.fixed_time_budget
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

        optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
        output = args.output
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
                arm=args.arm,
                max_minutes=args.max_minutes,
                checkpoint_every_epochs=args.checkpoint_every,
                fixed_time_budget=fixed_time_budget,
                plateau_stops_training=not fixed_time_budget,
                scheduler={"name": "none"},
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
        checkpoints = Checkpoints(output, args.checkpoint_every, STEPS_PER_EPOCH)
        checkpoints.record(0, 0., None, 1e-3, parameters(model))
        train_start = time.perf_counter()
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            history = csv.writer(stream)
            history.writerow((
                "step", "train_last_batch_loss", "val_clean_mse", "bad_checks",
                "elapsed_seconds", "epoch", "learning_rate",
            ))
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
                        or reached_time_limit(args, train_start)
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
                        elif reached_time_limit(args, train_start):
                            stop_reason = "time_limit"
                        ended = optimizer_steps == args.steps or stop_reason != "max_updates"
                        lr = 1e-3
                        elapsed = time.perf_counter() - train_start
                        row = (optimizer_steps, float(loss), val_mse, bad_checks, elapsed)
                        history.writerow((*row, optimizer_steps / STEPS_PER_EPOCH, lr))
                        stream.flush()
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
        if not finite(arrays["windows_pred"], arrays["jacobian_pred"]):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--noise", type=int, choices=(0, 5), required=True)
    parser.add_argument("--output", type=Path, help="New directory for training results")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Print the archived run config")
    mode.add_argument("--check", action="store_true", help="Check forward pass and gradients without training")
    args = parser.parse_args(argv)
    if not (args.plan or args.check) and (args.output is None or args.output.exists()):
        parser.error("training requires --output pointing to a new directory")

    archived = benchmark_dir(args.noise) / args.model / "config.json"
    config = json.loads(archived.read_text(encoding="utf-8"))
    if args.plan:
        print(json.dumps(config, indent=2))
        return
    args.arm, args.jacobian_scaling = MODELS[args.model]
    args.seed = config["seed"]
    args.match_physical = config.get("jacobian_initialization") == "match-physical"
    args.noise_percent = args.noise
    args.steps = config["max_updates"]
    args.max_minutes = config["max_minutes"]
    args.plateau_patience = config["plateau_patience"]
    args.fixed_time_budget = config.get("fixed_time_budget", False)
    args.checkpoint_every = config["checkpoint_every_epochs"]
    args.data_sha256 = config["data_sha256"]
    run(args)


def run(args):
    try:
        import jax
        import jax.numpy as jnp
        import numpy as np
        import optax
        from flax import nnx
    except ImportError as exc:
        raise SystemExit(f"Missing dependency ({exc.name}); run shared/fhn/setup_gpu.sh.") from exc
    jax.config.update("jax_enable_x64", True)
    if jax.default_backend() != "gpu":
        raise SystemExit(
            "JAX GPU backend is unavailable; verify the NVIDIA driver and CUDA JAX installation."
        )
    device = jax.devices("gpu")[0]
    jax.config.update("jax_default_device", device)
    data, manifest, data_hash = load_data(args.noise_percent)
    if args.data_sha256 != data_hash:
        raise SystemExit("Dataset does not match the run's recorded SHA-256.")
    if not args.check:
        args.output.mkdir(parents=True, exist_ok=False)
    if args.arm == "spin_stage1":
        spin_arm(args, data, manifest, data_hash, device, jax, jnp, np, optax, nnx)
    else:
        jacobian_arm(args, data, manifest, data_hash, device, jax, jnp, np, optax)



if __name__ == "__main__":
    main()
