"""
Projection of a positive matrix onto given row and column marginals (paper App. A).

The row and column targets are rescaled to a common total and a damped log-domain Sinkhorn iteration matches them. The
marginals are matched only approximately when the totals differ (see README).
"""
import torch


def match_marginals(P, r, c, n_iter, damping, eps=1e-8):
    """
    damped log-domain Sinkhorn iteration: r and c are first rescaled to the common total (r.sum() + c.sum()) / 2, and
    the result is rescaled to that total

    :param P: positive matrix [m, n]
    :param r: target row sums [m]
    :param c: target column sums [n]
    :param n_iter: number of row + column updates
    :param damping: step size of each update in the log domain (1 = plain Sinkhorn)
    """
    total = (r.sum() + c.sum()) / 2
    log_r = torch.log(r * total / r.sum() + eps)
    log_c = torch.log(c * total / c.sum() + eps)

    log_P = torch.log(P)
    for _ in range(n_iter):
        log_P = log_P + damping * (log_r - torch.log(log_P.exp().sum(dim=1) + eps))[:, None]
        log_P = log_P + damping * (log_c - torch.log(log_P.exp().sum(dim=0) + eps))[None, :]
    P = log_P.exp()
    return P * (total / P.sum())
