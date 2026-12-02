from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Linear, ReLU, Sequential
from torch_geometric.nn import RGCNConv


class RGCNEncoder(nn.Module):

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_relations: int,
        num_layers: int = 2,
        num_bases: int | None = None,
        activation: str = "relu",
        dropout: float = 0.0,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if num_relations < 1:
            raise ValueError("num_relations must be >= 1")
        if activation not in {"relu", "tanh"}:
            raise ValueError("activation must be 'relu' or 'tanh'")

        self.activation = activation
        self.dropout = dropout
        if num_bases is None:
            num_bases = min(10, num_relations)
        num_bases = max(1, min(int(num_bases), int(num_relations)))

        self.convs = nn.ModuleList()
        current_in = in_channels
        for _ in range(num_layers):
            self.convs.append(
                RGCNConv(
                    in_channels=current_in,
                    out_channels=hidden_channels,
                    num_relations=num_relations,
                    num_bases=num_bases,
                )
            )
            current_in = hidden_channels

    def _activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "tanh":
            return torch.tanh(x)
        return F.relu(x)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        h = x
        if edge_type is None:
            edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)
        for conv in self.convs:
            h = conv(h, edge_index, edge_type)
            h = self._activate(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h


class RGCN_Encounter_GRU_Classifier(nn.Module):

    def __init__(
        self,
        node_in_channels: int = 50,
        rgcn_hidden_channels: int = 64,
        out_channels: int = 2,
        num_relations: int = 1,
        num_layers: int = 2,
        num_bases: int | None = None,
        obs_input_dim: int = 32,
        obs_embedding_dim: int = 32,
        gru_hidden_channels: int = 128,
        context_dimensions: int = 0,
        max_encounters: int = 5,
        time_dim: int = 1,
        pooling: str = "mean",
        dropout: float = 0.5,
        activation: str = "relu",
        rgcn_dropout: float = 0.0,
    ):
        super().__init__()
        if pooling not in {"mean", "add", "max"}:
            raise ValueError("pooling must be 'mean', 'add', or 'max'")

        self.node_in_channels = node_in_channels
        self.rgcn_hidden_channels = rgcn_hidden_channels
        self.out_channels = out_channels
        self.num_relations = max(1, int(num_relations))
        self.obs_input_dim = obs_input_dim
        self.obs_embedding_dim = obs_embedding_dim
        self.gru_hidden_channels = gru_hidden_channels
        self.context_dimensions = context_dimensions
        self.max_encounters = max_encounters
        self.time_dim = time_dim
        self.pooling = pooling
        self.dropout = dropout

        self.rgcn = RGCNEncoder(
            in_channels=node_in_channels,
            hidden_channels=rgcn_hidden_channels,
            num_relations=self.num_relations,
            num_layers=num_layers,
            num_bases=num_bases,
            activation=activation,
            dropout=rgcn_dropout,
        )

        self.obs_encoder = Sequential(
            Linear(obs_input_dim, obs_embedding_dim),
            nn.LayerNorm(obs_embedding_dim),
            ReLU(),
            Linear(obs_embedding_dim, obs_embedding_dim),
            ReLU(),
        )

        self.gru_input_dim = rgcn_hidden_channels + obs_embedding_dim + time_dim
        self.gru = nn.GRU(
            input_size=self.gru_input_dim,
            hidden_size=gru_hidden_channels,
            num_layers=1,
            batch_first=True,
        )

        classifier_in = gru_hidden_channels + context_dimensions
        self.lin1 = Linear(classifier_in, gru_hidden_channels)
        self.norm1 = nn.LayerNorm(gru_hidden_channels)
        self.lin2 = Linear(gru_hidden_channels, out_channels)

    def _pool_nodes_to_encounter_tokens(
        self,
        node_z: torch.Tensor,
        semantic_node_to_token: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        n_tokens = batch_size * self.max_encounters
        encounter_z = torch.zeros(
            n_tokens,
            self.rgcn_hidden_channels,
            dtype=node_z.dtype,
            device=device,
        )

        if node_z.numel() == 0 or semantic_node_to_token.numel() == 0:
            return encounter_z

        token_idx = semantic_node_to_token.to(device=device, dtype=torch.long)
        valid = (token_idx >= 0) & (token_idx < n_tokens)
        if valid.sum() == 0:
            return encounter_z

        token_idx = token_idx[valid]
        node_z = node_z[valid]

        if self.pooling == "max":
            for token in token_idx.unique(sorted=False):
                mask = token_idx == token
                encounter_z[int(token)] = node_z[mask].max(dim=0).values
            return encounter_z

        encounter_z.index_add_(0, token_idx, node_z)
        if self.pooling == "mean":
            counts = torch.zeros(n_tokens, 1, dtype=node_z.dtype, device=device)
            counts.index_add_(0, token_idx, torch.ones(token_idx.numel(), 1, dtype=node_z.dtype, device=device))
            encounter_z = encounter_z / counts.clamp(min=1.0)

        return encounter_z

    def forward(
        self,
        semantic_x: torch.Tensor,
        semantic_edge_index: torch.Tensor,
        semantic_edge_type: torch.Tensor,
        semantic_node_to_token: torch.Tensor,
        obs_sequence: torch.Tensor,
        delta_time_sequence: torch.Tensor,
        sequence_mask: torch.Tensor,
        context_features: torch.Tensor | None = None,
        return_embeddings: bool = False,
    ) -> torch.Tensor:
        device = obs_sequence.device
        batch_size = obs_sequence.size(0)
        max_encounters = obs_sequence.size(1)
        if max_encounters != self.max_encounters:
            raise ValueError(
                f"Model was initialized with max_encounters={self.max_encounters}, "
                f"but obs_sequence has T={max_encounters}."
            )

        if semantic_x is not None and semantic_x.numel() > 0:
            if semantic_edge_index is None or semantic_edge_index.numel() == 0:
                semantic_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
                semantic_edge_type = torch.empty((0,), dtype=torch.long, device=device)
            else:
                semantic_edge_type = semantic_edge_type.to(device=device, dtype=torch.long)
                semantic_edge_type = semantic_edge_type.clamp(min=0, max=self.num_relations - 1)
            node_z = self.rgcn(semantic_x, semantic_edge_index, semantic_edge_type)
        else:
            node_z = torch.zeros(0, self.rgcn_hidden_channels, device=device)

        graph_seq = self._pool_nodes_to_encounter_tokens(
            node_z=node_z,
            semantic_node_to_token=semantic_node_to_token,
            batch_size=batch_size,
            device=device,
        ).view(batch_size, self.max_encounters, self.rgcn_hidden_channels)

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
            patient_z = torch.cat([patient_z, context_features], dim=1)

        x = F.relu(self.norm1(self.lin1(patient_z)))
        x = F.dropout(x, p=self.dropout, training=self.training)

        if return_embeddings:
            return x

        x = self.lin2(x)
        return F.log_softmax(x, dim=-1)
