from __future__ import annotations

from typing import Iterable, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Linear, ReLU, Sequential
from torch_geometric.nn import HeteroConv, SAGEConv


class DynamicHGCN_Encounter_GRU_Classifier(nn.Module):

    def __init__(
        self,
        metadata: Tuple[Iterable[str], Iterable[Tuple[str, str, str]]],
        node_types: Iterable[str],
        node_in_channels: int = 50,
        hgcn_hidden_channels: int = 64,
        out_channels: int = 2,
        num_layers: int = 2,
        obs_input_dim: int = 32,
        obs_embedding_dim: int = 32,
        gru_hidden_channels: int = 128,
        context_dimensions: int = 0,
        max_encounters: int = 5,
        time_dim: int = 1,
        pooling: str = "mean",
        dropout: float = 0.5,
        conv_aggr: str = "sum",
        use_mlp_map: bool = True,
    ):
        super().__init__()
        if pooling not in {"mean", "add"}:
            raise ValueError("pooling must be 'mean' or 'add'")
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.metadata = (list(metadata[0]), list(metadata[1]))
        self.node_types = list(node_types)
        self.edge_types = list(self.metadata[1])
        self.node_in_channels = int(node_in_channels)
        self.hgcn_hidden_channels = int(hgcn_hidden_channels)
        self.out_channels = int(out_channels)
        self.num_layers = int(num_layers)
        self.obs_input_dim = int(obs_input_dim)
        self.obs_embedding_dim = int(obs_embedding_dim)
        self.gru_hidden_channels = int(gru_hidden_channels)
        self.context_dimensions = int(context_dimensions)
        self.max_encounters = int(max_encounters)
        self.time_dim = int(time_dim)
        self.pooling = pooling
        self.dropout = float(dropout)
        self.conv_aggr = conv_aggr
        self.use_mlp_map = bool(use_mlp_map)

        self.convs = nn.ModuleList()
        for layer_idx in range(self.num_layers):
            in_dim = self.node_in_channels if layer_idx == 0 else self.hgcn_hidden_channels
            convs = {}
            for edge_type in self.edge_types:
                convs[edge_type] = SAGEConv(
                    (in_dim, in_dim),
                    self.hgcn_hidden_channels,
                )
            self.convs.append(HeteroConv(convs, aggr=self.conv_aggr))

        self.mlp_map = Sequential(
            Linear(self.hgcn_hidden_channels, self.hgcn_hidden_channels),
            ReLU(),
            Linear(self.hgcn_hidden_channels, self.hgcn_hidden_channels),
        )

        self.obs_encoder = Sequential(
            Linear(self.obs_input_dim, self.obs_embedding_dim),
            nn.LayerNorm(self.obs_embedding_dim),
            ReLU(),
            Linear(self.obs_embedding_dim, self.obs_embedding_dim),
            ReLU(),
        )

        self.gru_input_dim = self.hgcn_hidden_channels + self.obs_embedding_dim + self.time_dim
        self.gru = nn.GRU(
            input_size=self.gru_input_dim,
            hidden_size=self.gru_hidden_channels,
            num_layers=1,
            batch_first=True,
        )

        classifier_in = self.gru_hidden_channels + self.context_dimensions
        self.lin1 = Linear(classifier_in, self.gru_hidden_channels)
        self.norm1 = nn.LayerNorm(self.gru_hidden_channels)
        self.lin2 = Linear(self.gru_hidden_channels, self.out_channels)

    def _ensure_all_node_types(self, x_dict: Mapping[str, torch.Tensor], device: torch.device):
        out = {}
        for node_type in self.node_types:
            x = x_dict.get(node_type)
            if x is None:
                x = torch.zeros(0, self.node_in_channels, dtype=torch.float32, device=device)
            else:
                x = x.to(device)
                if x.numel() == 0 and x.dim() == 1:
                    x = x.view(0, self.node_in_channels)
            out[node_type] = x
        return out

    def _encode_hgcn(self, x_dict: Mapping[str, torch.Tensor], edge_index_dict: Mapping[Tuple[str, str, str], torch.Tensor], device):
        z_dict = self._ensure_all_node_types(x_dict, device=device)
        edge_index_dict = {
            edge_type: edge_index.to(device)
            for edge_type, edge_index in edge_index_dict.items()
            if edge_type in self.edge_types
        }

        for conv in self.convs:
            previous = z_dict
            out_dict = conv(previous, edge_index_dict)
            z_next = {}
            for node_type in self.node_types:
                z = out_dict.get(node_type)
                if z is None:
                    n = previous[node_type].size(0)
                    z = torch.zeros(n, self.hgcn_hidden_channels, dtype=torch.float32, device=device)
                else:
                    z = z.relu()
                z_next[node_type] = z
            z_dict = z_next
        return z_dict

    def _pool_nodes_to_encounter_tokens(
        self,
        z_dict: Mapping[str, torch.Tensor],
        node_to_token_dict: Mapping[str, torch.Tensor],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        n_tokens = batch_size * self.max_encounters
        encounter_z = torch.zeros(
            n_tokens,
            self.hgcn_hidden_channels,
            dtype=torch.float32,
            device=device,
        )
        counts = torch.zeros(n_tokens, 1, dtype=torch.float32, device=device)

        for node_type, z in z_dict.items():
            if z is None or z.numel() == 0:
                continue
            token_idx = node_to_token_dict.get(node_type)
            if token_idx is None or token_idx.numel() == 0:
                continue
            token_idx = token_idx.to(device=device, dtype=torch.long)
            valid = (token_idx >= 0) & (token_idx < n_tokens)
            if valid.sum() == 0:
                continue

            valid_tokens = token_idx[valid]
            valid_z = z[valid]
            encounter_z.index_add_(0, valid_tokens, valid_z)
            counts.index_add_(
                0,
                valid_tokens,
                torch.ones(valid_tokens.numel(), 1, dtype=torch.float32, device=device),
            )

        if self.pooling == "mean":
            encounter_z = encounter_z / counts.clamp(min=1.0)
        if self.use_mlp_map:
            encounter_z = self.mlp_map(encounter_z)
        return encounter_z

    def forward(
        self,
        x_dict: Mapping[str, torch.Tensor],
        edge_index_dict: Mapping[Tuple[str, str, str], torch.Tensor],
        node_to_token_dict: Mapping[str, torch.Tensor],
        obs_sequence: torch.Tensor,
        delta_time_sequence: torch.Tensor,
        sequence_mask: torch.Tensor,
        context_features: Optional[torch.Tensor] = None,
        return_embeddings: bool = False,
    ):
        device = obs_sequence.device
        batch_size = obs_sequence.size(0)
        max_encounters = obs_sequence.size(1)
        if max_encounters != self.max_encounters:
            raise ValueError(
                f"Model was initialized with max_encounters={self.max_encounters}, "
                f"but obs_sequence has T={max_encounters}."
            )

        z_dict = self._encode_hgcn(x_dict=x_dict, edge_index_dict=edge_index_dict, device=device)

        graph_seq = self._pool_nodes_to_encounter_tokens(
            z_dict=z_dict,
            node_to_token_dict=node_to_token_dict,
            batch_size=batch_size,
            device=device,
        ).view(batch_size, self.max_encounters, self.hgcn_hidden_channels)

        obs_flat = obs_sequence.reshape(batch_size * self.max_encounters, self.obs_input_dim)
        obs_emb = self.obs_encoder(obs_flat).view(batch_size, self.max_encounters, self.obs_embedding_dim)

        seq_x = torch.cat([graph_seq, obs_emb, delta_time_sequence], dim=-1)
        seq_mask = sequence_mask.to(device=device).bool()
        seq_x = seq_x * seq_mask.unsqueeze(-1).to(seq_x.dtype)

        gru_out, _ = self.gru(seq_x)

        lengths = seq_mask.long().sum(dim=1).clamp(min=1)
        last_idx = lengths - 1
        batch_idx = torch.arange(batch_size, device=device)
        patient_z = gru_out[batch_idx, last_idx]

        if context_features is not None and self.context_dimensions > 0:
            context_features = context_features.to(device=device, dtype=patient_z.dtype)
            patient_z = torch.cat([patient_z, context_features], dim=1)

        x = F.relu(self.norm1(self.lin1(patient_z)))
        x = F.dropout(x, p=self.dropout, training=self.training)

        if return_embeddings:
            return x

        x = self.lin2(x)
        return F.log_softmax(x, dim=-1)
