# Copied from IBM/EvolveGCN (Pareja et al., AAAI 2020; https://github.com/IBM/EvolveGCN, commit 9086906).
# Copyright the EvolveGCN authors; licensed under the Apache License 2.0 (see original/LICENSE and NOTICE).
# Modified by Madeeha Kanwal, 2026: models.Classifier only, with the experiment_type branch removed (in_features is always given).
"""models.Classifier from the original repository (identical two-layer MLP)."""
import torch


class Classifier(torch.nn.Module):
    def __init__(self, args, out_features=2, in_features=None):
        super().__init__()
        activation = torch.nn.ReLU()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(in_features=in_features,
                                                       out_features=args.gcn_parameters['cls_feats']),
                                       activation,
                                       torch.nn.Linear(in_features=args.gcn_parameters['cls_feats'],
                                                       out_features=out_features))

    def forward(self, x):
        return self.mlp(x)
