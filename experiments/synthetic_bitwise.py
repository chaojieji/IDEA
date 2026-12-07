"""
Validate the distribution estimator on bitwise data with known PID atoms (App. D.3). Runs on the CPU in a few minutes.

x1, x2 ~ Bernoulli(0.5) and y = f(x1, x2) for f in {OR, AND, XOR}. x1 and x2 are given to the estimator as one-hot
vectors instead of CLIP embeddings, and p(y|x1), p(y|x2), p(y|x1, x2) are the empirical conditionals of the samples.

Example:
    python -m experiments.synthetic_bitwise --tasks OR AND XOR
"""
import argparse
import math

import torch
import torch.nn.functional as F

from idea.estimator import JointDistributionEstimator, pid_from_joint

LOGIC = {
    'OR': lambda a, b: a | b,
    'AND': lambda a, b: a & b,
    'XOR': lambda a, b: a ^ b,
}
# exact BROJA PID atoms in bits for i.i.d. uniform inputs
GROUND_TRUTH_BITS = {
    'OR': {'R': 0.311, 'U_x1': 0.0, 'U_x2': 0.0, 'S': 0.5},
    'AND': {'R': 0.311, 'U_x1': 0.0, 'U_x2': 0.0, 'S': 0.5},
    'XOR': {'R': 0.0, 'U_x1': 0.0, 'U_x2': 0.0, 'S': 1.0},
}
ATOMS = ('R', 'U_x1', 'U_x2', 'S')


def empirical_conditional(x, y, num_labels=2):
    """p(y | x_i) for every sample i from the counts of the samples"""
    p = torch.zeros(len(x), num_labels)
    for v in x.unique():
        idx = x == v
        p[idx] = torch.bincount(y[idx], minlength=num_labels).float() / idx.sum()
    return p


def sample_inputs(num_samples, balanced, generator):
    """x1, x2 ~ Bernoulli(0.5); if balanced, each of the 4 input combinations appears equally often"""
    if balanced:
        combos = torch.arange(4).repeat_interleave(num_samples // 4)
        combos = combos[torch.randperm(len(combos), generator=generator)]
        return combos // 2, combos % 2
    return (torch.randint(0, 2, (num_samples,), generator=generator),
            torch.randint(0, 2, (num_samples,), generator=generator))


def run_task(task, args):
    """atoms (nats) at the lowest-loss step, and that step"""
    x1, x2 = sample_inputs(args.num_samples, not args.unbalanced, torch.Generator().manual_seed(args.seed))
    y = LOGIC[task](x1, x2)
    p_y = torch.bincount(y, minlength=2).float() / len(y)
    p_y_given_x1, p_y_given_x2 = empirical_conditional(x1, y), empirical_conditional(x2, y)
    p_y_given_x1x2 = empirical_conditional(2 * x1 + x2, y)

    torch.manual_seed(args.seed)
    estimator = JointDistributionEstimator(feature_dim=2)
    optimizer = torch.optim.Adam(estimator.parameters(), lr=args.lr)
    best = None
    for step in range(args.steps):
        optimizer.zero_grad()
        q_xzy, _ = estimator(F.one_hot(x1, 2).float(), F.one_hot(x2, 2).float(), p_y_given_x1, p_y_given_x2)
        loss, atoms = pid_from_joint(q_xzy, p_y_given_x1, p_y_given_x2, p_y_given_x1x2, p_y)
        loss.backward()
        optimizer.step()
        if best is None or loss.item() < best[0]:
            best = (loss.item(), step, atoms)
        if step % args.log_every == 0:
            print(f"  [{task}] step {step:5d}  loss {loss.item():.5f}", flush=True)
    atoms = best[2]
    return {'R': atoms['redundancy'].item(), 'U_x1': atoms['unique_x'].item(), 'U_x2': atoms['unique_z'].item(),
            'S': atoms['synergy'].item()}, best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tasks', nargs='+', default=list(LOGIC), choices=list(LOGIC))
    parser.add_argument('--num_samples', type=int, default=500)
    parser.add_argument('--unbalanced', action='store_true',
                        help='draw x1, x2 i.i.d. instead of using every input combination equally often')
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--log_every', type=int, default=100)
    args = parser.parse_args()

    results = {task: run_task(task, args) for task in args.tasks}
    print("\nPID atoms at the lowest-loss step (ground truth from BROJA PID, in bits):")
    print(f"{'task':<5} {'unit':<5} " + " ".join(f"{a:>7}" for a in ATOMS) + "   best step")
    for task, (nats, best_step) in results.items():
        print(f"{task:<5} {'GT':<5} " + " ".join(f"{GROUND_TRUTH_BITS[task][a]:>7.3f}" for a in ATOMS))
        print(f"{'':<5} {'bits':<5} " + " ".join(f"{nats[a] / math.log(2):>7.3f}" for a in ATOMS) + f"   {best_step}")
        print(f"{'':<5} {'nats':<5} " + " ".join(f"{nats[a]:>7.3f}" for a in ATOMS))


if __name__ == '__main__':
    main()
