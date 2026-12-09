"""Validate the frozen two-architecture development plan."""
from .data_loader import load_json

EXPECTED_MODELS = ["baseline", "compact"]
EXPECTED_PARAMETERS = {"baseline": 28442, "compact": 312474}


def validate_plan(plan):
    cfg = plan["training_config"]
    if (plan["protocol"] != "B" or plan["models"] != EXPECTED_MODELS
            or set(plan["model_configs"]) != set(EXPECTED_MODELS)
            or plan["batch_sizes"] != {name: 32 for name in EXPECTED_MODELS}
            or plan["max_epochs"] != 50
            or cfg["max_epochs"] != 50 or cfg["selected_protocol"] != "B"
            or cfg["selected_models"] != EXPECTED_MODELS
            or cfg["candidate_models"] != EXPECTED_MODELS
            or cfg["batch_sizes"] != plan["batch_sizes"]):
        raise ValueError("Expected the frozen Protocol B plan: two CNNs, batch 32, cap 50.")
    if (plan["independent_test_used_for_development"]
            or plan["checkpoint_monitor"] != "val_loss"
            or plan["selection_metric"] != "mean_recording_macro_f1"):
        raise ValueError("Invalid model selection or independent test policy.")
    for name in EXPECTED_MODELS:
        c = plan["model_configs"][name]
        if len(c["filters"]) != len(c["block_dropout_rates"]):
            raise ValueError(f"Inconsistent architecture: {name}")
    return plan


def load_plan(path):
    return validate_plan(load_json(path))
