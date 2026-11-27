import csv
import copy
import torch
import random
import argparse
from pathlib import Path
from types import SimpleNamespace
from utils import get_dataset, get_model, get_optimizer, softmax_cross_entropy
from sc_experiment.interventions import apply_fp64m, detect_zero_gradients_fp32
from sc_experiment.diagnostics import compute_diagnostics


# 1. Experiment Setup
def make_config(seed):
    return SimpleNamespace(
        seed=seed,
        dataset="add_mod",
        binary_operation="add_mod",
        modulo=113,
        input_size=113,
        train_fraction=0.6,
        batch_size=128,
        hidden_sizes=[200, 200],
        activation_function="ReLU",
        use_transformer=False,
        use_embedding=False,
        optimizer="AdamW",
        lr=0.0005,
        beta2=0.99,
        adam_epsilon=1e-25,
        weight_decay=0.0,
        orthogonal_gradients=False,
        alpha=1.0,
    )


# 2. Set up data and model
def setup(seed, device):
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    args = make_config(seed)
    train_dataset, test_dataset = get_dataset(args)

    data = train_dataset.dataset.data
    targets = train_dataset.dataset.targets

    X_train = data[train_dataset.indices].to(device=device, dtype=torch.float32)
    y_train = targets[train_dataset.indices].to(device)

    X_test = data[test_dataset.indices].to(device=device, dtype=torch.float32)
    y_test = targets[test_dataset.indices].to(device)

    model = get_model(args).to(device=device, dtype=torch.float32)
    optimizer = get_optimizer(model, args)
    return model, optimizer, X_train, y_train, X_test, y_test


# 3. One training update
def train_step(model, optimizer, X, y, mode):
    model.train()
    optimizer.zero_grad()

    permutation = torch.randperm(X.shape[0], device=X.device)
    X_batch = X[permutation]
    y_batch = y[permutation]

    logits = model(X_batch)

    if mode == "fp64m":
        logits, _ = apply_fp64m(logits, y_batch)

    loss_dtype = (torch.float32 if mode == "fp32" else torch.float64)
    loss = softmax_cross_entropy(logits, y_batch, dtype=loss_dtype)
    loss.backward()
    optimizer.step()
    return loss.item()


# 4. Evaluate model accuracy
@torch.no_grad()
def evaluate(model, X_train, y_train, X_test, y_test):
    model.eval()
    train_predictions = model(X_train).argmax(dim=1)
    test_predictions = model(X_test).argmax(dim=1)
    train_acc = ((train_predictions == y_train).float().mean().item())
    test_acc = ((test_predictions == y_test).float().mean().item())
    return train_acc, test_acc


# 5. Training loop and logging
def measure_diagnostics(model, X, y):
    model.eval()
    with torch.no_grad():
        logits = model(X)
    return compute_diagnostics(logits, y)

def train(model, optimizer,X_train, y_train, X_test, y_test,
    mode, seed, start_update, end_update,log_every=100):
    history = []

    # Record the initial state before further training.
    train_acc, test_acc = evaluate(model, X_train, y_train, X_test, y_test)
    initial_diagnostics = measure_diagnostics(model, X_train, y_train)

    history.append({"seed": seed, "mode": mode, "update": start_update,
        "loss": None, "train_accuracy": train_acc, "test_accuracy": test_acc, **initial_diagnostics})

    for update in range(start_update + 1, end_update + 1):
        loss = train_step(model, optimizer, X_train, y_train, mode)

        if update % log_every == 0 or update == end_update:
            train_acc, test_acc = evaluate(model, X_train, y_train, X_test, y_test)
            diagnostics = measure_diagnostics(model, X_train, y_train)

            row = {"seed": seed, "mode": mode, "update": update, "loss": loss,
                "train_accuracy": train_acc, "test_accuracy": test_acc, **diagnostics}
            history.append(row)

            print(
                f"{mode:5s} | update {update:5d} | "
                f"train={train_acc:.3f} | "
                f"test={test_acc:.3f} | "
                f"mask={diagnostics['mask_rate']:.3f} | "
                f"effective={diagnostics['effective_mask_rate']:.3f}"
            )

    return history


# 6. Save model and optimizer checkpoint
def save_checkpoint(path, model, optimizer, update):
    checkpoint = {
        "model": copy.deepcopy(model.state_dict()),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "update": update,
        "torch_rng": torch.get_rng_state().clone(),
    }

    if torch.cuda.is_available():
        checkpoint["cuda_rng"] = torch.cuda.get_rng_state_all()

    torch.save(checkpoint, path)


def restore_checkpoint(path, model, optimizer):
    checkpoint = torch.load(path, weights_only=True)

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    torch.set_rng_state(checkpoint["torch_rng"])

    if "cuda_rng" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

    return checkpoint["update"]


# 7. Run all three experimental conditions
def run_experiment(seed=1, warmup=2000, total=20000, log_every=100):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    results_dir = Path("sc_experiment/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    model, optimizer, X_train, y_train, X_test, y_test = (setup(seed, device))
    print("Training shared FP64 checkpoint...")
    warmup_history = train(model, optimizer, X_train, y_train, X_test, y_test,
        mode="fp64", seed=seed, start_update=0, end_update=warmup, log_every=log_every)
    checkpoint_path = results_dir / f"seed_{seed}_checkpoint.pt"

    save_checkpoint(checkpoint_path, model, optimizer, warmup)

    all_results = []

    for mode in ["fp32", "fp64", "fp64m"]:
        print(f"\nStarting {mode} from update {warmup}")
        restore_checkpoint(checkpoint_path, model, optimizer)
        branch_history = train(model, optimizer, X_train, y_train, X_test, y_test,
            mode=mode, seed=seed, start_update=warmup, end_update=total, log_every=log_every)
        all_results.extend(branch_history)

    # Save all branch results as a CSV.
    output_path = results_dir / f"seed_{seed}_results.csv"

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nResults saved to {output_path}")

    return warmup_history, all_results


# 8. Command-line entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--total", type=int, default=20000)
    parser.add_argument("--log-every", type=int, default=100)

    args = parser.parse_args()

    if not (0 < args.warmup < args.total):
        parser.error("--warmup must be between 0 and --total")

    run_experiment(seed=args.seed, warmup=args.warmup, total=args.total, log_every=args.log_every
)