"""Single-layer AdaRound simulation (NumPy, explicit gradients).

Source: https://proceedings.mlr.press/v119/nagel20a/nagel20a.pdf
Equations 21–24. Weight-only quantization; fixed scale and floating-point bias.
Run from the repository root: .venv/bin/python experiments/adaround_demo.py
"""
from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def simulate(bits=4, steps=4000, seed=42):
    rng = np.random.default_rng(seed)
    features, channels = 24, 8
    # Shared latent factors produce correlated features. Both datasets use
    # the same distribution, but independent samples; no test data is fitted.
    mixing = rng.normal(size=(5, features)) / np.sqrt(5)
    def sample(n):
        return rng.normal(size=(n, 5)) @ mixing + 0.15 * rng.normal(size=(n, features))

    x_cal, x_test = sample(512), sample(4096)
    w = rng.normal(size=(channels, features)) / np.sqrt(features)
    b = rng.normal(size=channels)
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(w).max() / qmax
    base = np.floor(w / scale)
    fraction = w / scale - base
    # Invert the stretched sigmoid so soft weights initially equal FP weights.
    p = (fraction + 0.1) / 1.2
    v = np.log(p / (1 - p))
    gram = x_cal.T @ x_cal / len(x_cal)
    nearest = np.clip(np.round(w / scale), -qmax, qmax) * scale
    m, second = np.zeros_like(v), np.zeros_like(v)
    history = []
    warmup = int(0.2 * steps)
    strength = 0.01  # Multiplies the SUM regularizer in equation 24.

    def soft(v):
        sigmoid = 1 / (1 + np.exp(-np.clip(v, -60, 60)))
        stretched = 1.2 * sigmoid - 0.1
        h = np.clip(stretched, 0, 1)
        derivative = 1.2 * sigmoid * (1 - sigmoid) * ((stretched > 0) & (stretched < 1))
        return h, derivative

    def weights(h):
        return scale * np.clip(base + h, -qmax, qmax)

    def mse(candidate, x):
        # Bias is identical in both branches and cancels in the error.
        return np.mean(((x @ candidate.T + b) - (x @ w.T + b)) ** 2)

    for step in range(steps):
        h, dh = soft(v)
        ws = weights(h)
        difference = ws - w
        # Gradient of mean squared linear-output reconstruction error.
        grad_w = 2 * difference @ gram / channels
        in_range = ((base + h) >= -qmax) & ((base + h) <= qmax)
        grad_h = grad_w * scale * in_range
        progress = np.clip((step - warmup) / max(steps - warmup - 1, 1), 0, 1)
        beta = 2 + 9 * (1 + np.cos(np.pi * progress))  # 20 -> 2
        if step >= warmup:
            t = 2 * h - 1
            grad_h += strength * (-2 * beta * np.sign(t) * np.abs(t) ** (beta - 1))
        grad = grad_h * dh
        m = 0.9 * m + 0.1 * grad
        second = 0.999 * second + 0.001 * grad ** 2
        v -= 0.03 * (m / (1 - 0.9 ** (step + 1))) / (np.sqrt(second / (1 - 0.999 ** (step + 1))) + 1e-8)
        if step % 20 == 0 or step == steps - 1:
            h, _ = soft(v)
            history.append([step + 1, mse(weights(h), x_cal), mse(weights(h >= 0.5), x_cal)])

    h, _ = soft(v)
    learned = weights(h >= 0.5)
    # Verify legal quantized grid and the initial soft-weight reconstruction.
    np.testing.assert_allclose(weights(fraction), w, atol=1e-14)
    np.testing.assert_allclose(learned / scale, np.round(learned / scale), atol=1e-12)
    assert np.abs(learned / scale).max() <= qmax + 1e-12
    results = {
        "bits": bits, "seed": seed, "steps": steps,
        "calibration_samples": len(x_cal), "test_samples": len(x_test),
        "nearest_calibration_mse": float(mse(nearest, x_cal)),
        "adaround_calibration_mse": float(mse(learned, x_cal)),
        "nearest_test_mse": float(mse(nearest, x_test)),
        "adaround_test_mse": float(mse(learned, x_test)),
        "nearest_weight_mse": float(np.mean((nearest - w) ** 2)),
        "adaround_weight_mse": float(np.mean((learned - w) ** 2)),
        "changed_rounding_decisions": int(np.count_nonzero(np.abs(learned - nearest) > scale / 2)),
        "total_weights": int(w.size),
        "fraction_near_binary": float(np.mean((h < 0.01) | (h > 0.99))),
    }
    results["test_mse_reduction_percent"] = 100 * (1 - results["adaround_test_mse"] / results["nearest_test_mse"])

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    trace = np.array(history)
    axes[0, 0].plot(trace[:, 0], trace[:, 1], label="Soft weights")
    axes[0, 0].plot(trace[:, 0], trace[:, 2], label="Hard-rounded weights")
    axes[0, 0].axhline(results["nearest_calibration_mse"], color="gray", ls="--", label="Nearest rounding")
    axes[0, 0].set(title="Calibration output error", xlabel="Optimization step", ylabel="MSE")
    axes[0, 0].legend()
    axes[0, 1].bar(["Nearest", "AdaRound"], [results["nearest_test_mse"], results["adaround_test_mse"]], color=["gray", "teal"])
    axes[0, 1].set(title="Held-out output error (hard weights)", ylabel="MSE")
    axes[1, 0].scatter(fraction.ravel(), h.ravel(), s=14, alpha=0.6)
    axes[1, 0].axvline(0.5, color="gray", ls="--")
    axes[1, 0].set(title="Learned rounding choices", xlabel="Original fractional part", ylabel="Final h(v)")
    axes[1, 1].bar(["Nearest", "AdaRound"], [results["nearest_weight_mse"], results["adaround_weight_mse"]], color=["gray", "teal"])
    axes[1, 1].set(title="Weight error can increase", ylabel="Weight MSE")
    fig.suptitle(f"AdaRound: {bits}-bit weights, one linear layer, synthetic correlated inputs")
    return results, fig


if __name__ == "__main__":
    results, fig = simulate()
    destination = Path("experiments/adaround_results")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    fig.savefig(destination / "simulation.png", dpi=160)
    plt.close(fig)
    print(json.dumps(results, indent=2))
