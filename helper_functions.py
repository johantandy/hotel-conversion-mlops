"""DS-authored helpers. Wire these into your own pipeline."""
from sklearn.metrics import log_loss as _sklearn_log_loss


def compute_loss(y_true, y_pred_proba):
    """Binary cross-entropy (log loss). Lower is better; matches train.py's objective."""
    return _sklearn_log_loss(y_true, y_pred_proba, labels=[0, 1])


def check_drift(daily_loss_history, baseline_loss, window=7,
                 threshold_ratio=1.15, min_consecutive=3):
    """
    True if the model looks like it's drifting: the rolling `window`-day
    average of daily_loss_history exceeds baseline_loss * threshold_ratio
    for `min_consecutive` consecutive checks.
    """
    if len(daily_loss_history) < window:
        return False

    over_threshold = []
    for i in range(window - 1, len(daily_loss_history)):
        recent = daily_loss_history[i - window + 1: i + 1]
        rolling_avg = sum(recent) / len(recent)
        over_threshold.append(rolling_avg > baseline_loss * threshold_ratio)

    if len(over_threshold) < min_consecutive:
        return False
    return all(over_threshold[-min_consecutive:])
