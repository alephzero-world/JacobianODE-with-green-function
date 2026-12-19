import argparse
from pathlib import Path
import numpy as np
parser = argparse.ArgumentParser()
parser.add_argument("predictions", type=Path)
args = parser.parse_args()
with np.load(args.predictions, allow_pickle=False) as a:
    e = a["windows_pred"][:, 15:, :] - a["windows_true"][:, 15:, :]
    clean_input_error = a["windows_pred_clean_input"][:, 15:, :] - a["windows_true"][:, 15:, :]
    j = a["jacobian_pred"] - a["jacobian_true"]
    if clean_input_error.shape != (384, 10, 12) or e.shape != (384, 10, 12) or j.shape != (9600, 12, 12):
        raise ValueError("Unexpected test array shapes")
    scores = (np.mean(e**2), np.mean(j**2), np.mean(np.linalg.norm(j, axis=(-2, -1))))
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    print("                          forecast MSE  Jacobian MSE  mean Frobenius")
    print("Existing clean JODE       .00173359     .00468856     .780838")
    print("New 5% JODE, noisy input ", *(f"{v:.8g}" for v in scores))
    print("New 5% JODE, clean input ", f"{np.mean(clean_input_error**2):.8g}", *(f"{v:.8g}" for v in scores[1:]))
    print("Eisen 5% mean +/- SD      .014 +/- .001  .053 +/- .006  2.7 +/- .2")
    print("Published and local test protocols may differ.")
