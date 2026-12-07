"""
Distribution estimator of IDEA (paper Sec. 3.2.4, App. A).

x and z are the two sources (concept V and context B, in the order set by config.data.concept_as_x). The estimator
learns q(x, z, y) in Delta_p, i.e. with q(x, y) = p(x, y) and q(z, y) = p(z, y), that minimizes I_q(X, Z; Y). The PID
atoms then follow from the classifier's conditionals p(y|x), p(y|z), p(y|x, z) and the learned q (paper Eqs. 3, 4).
"""
import math

import torch
import torch.nn as nn

from idea.sinkhorn import match_marginals

EPS = 1e-8


class JointDistributionEstimator(nn.Module):
    """
    q(x_i, z_j, y) for all pairs (i, j) of a batch: per class y, A = exp(<g_x(x_i), g_z(z_j)> / sqrt(d)) on standardized
    d-dimensional embeddings, projected onto the marginals p(y|x_i) and p(y|z_j) by a damped Sinkhorn iteration
    """

    def __init__(self, feature_dim, num_labels=2, embed_dim=32, sinkhorn_iters=100, sinkhorn_damping=0.1):
        super().__init__()
        self.num_labels = num_labels
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_damping = sinkhorn_damping

        def head():
            return nn.Sequential(nn.Linear(feature_dim, feature_dim), nn.LeakyReLU(0.1),
                                 nn.Linear(feature_dim, num_labels * embed_dim))
        self.head_x = head()
        self.head_z = head()

    @staticmethod
    def standardize(e):
        return (e - e.mean(dim=2, keepdim=True)) / torch.sqrt(e.var(dim=2, keepdim=True) + EPS)

    def forward(self, feat_x, feat_z, p_y_given_x, p_y_given_z):
        """
        :param feat_x: features of x, [N, feature_dim]
        :param feat_z: features of z, [N, feature_dim]
        :param p_y_given_x: [N, num_labels]
        :param p_y_given_z: [N, num_labels]
        :return: q(x, z, y) [N, N, num_labels]; mean squared error of q's marginals (diagnostic)
        """
        g_x = self.standardize(self.head_x(feat_x).unflatten(1, (self.num_labels, -1)))
        g_z = self.standardize(self.head_z(feat_z).unflatten(1, (self.num_labels, -1)))
        A = torch.exp(torch.einsum('ahd, bhd -> abh', g_x, g_z) / math.sqrt(g_x.size(-1)))

        q, marginal_error = [], 0.
        for y in range(self.num_labels):
            r, c = p_y_given_x[:, y], p_y_given_z[:, y]
            P = match_marginals(A[..., y], r, c, self.sinkhorn_iters, self.sinkhorn_damping, EPS)
            marginal_error += (nn.functional.mse_loss(P.sum(dim=1), r)
                               + nn.functional.mse_loss(P.sum(dim=0), c)).item()
            q.append(P)
        return torch.stack(q, dim=-1), marginal_error / self.num_labels


def pid_from_joint(q_xzy, p_y_given_x, p_y_given_z, p_y_given_xz, p_y):
    """
    training loss and PID atoms (nats) from the estimated q(x, z, y) and the classifier conditionals

    :param q_xzy: [N, N, num_labels]
    :param p_y_given_x: [N, num_labels]
    :param p_y_given_z: [N, num_labels]
    :param p_y_given_xz: p(y|x, z) on the original (x, z) pairs, [N, num_labels]
    :param p_y: [num_labels]
    :return: loss = I_q(X, Z; Y) - I_p(X; Y) (same gradient as I_q(X, Z; Y)),
             dict of the atoms unique_x, unique_z, redundancy, synergy
    """
    q_z_given_xy = q_xzy / (q_xzy.sum(dim=1, keepdim=True) + EPS)
    log_ratio = (torch.log(q_z_given_xy + EPS)
                 - torch.log(torch.einsum('aby, ay -> ab', q_z_given_xy, p_y_given_x) + EPS)[:, :, None])
    loss = torch.mean(torch.sum(torch.sum(p_y_given_x[:, None, :] * q_z_given_xy * log_ratio, dim=-1), dim=-1))

    def mutual_information(p_y_given_s):
        return torch.mean(torch.sum(p_y_given_s * (torch.log(p_y_given_s + EPS) - torch.log(p_y)[None]), dim=-1))

    mi_x, mi_z, mi_xz = (mutual_information(p) for p in (p_y_given_x, p_y_given_z, p_y_given_xz))
    log_p_y_given_x_over_p_y = torch.log(p_y_given_x + EPS)[:, None, :] - torch.log(p_y)[None, None, :]
    mi_q = torch.mean(torch.sum(torch.sum(
        p_y_given_x[:, None, :] * q_z_given_xy * (log_ratio + log_p_y_given_x_over_p_y), dim=-1), dim=-1))

    atoms = {'unique_x': mi_q - mi_z, 'unique_z': mi_q - mi_x,
             'redundancy': mi_x + mi_z - mi_q, 'synergy': mi_xz - mi_q}
    return loss, atoms
