import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import BatchNorm1d as BatchNorm
from torch.nn import Linear, ReLU, Sequential
from torch_geometric.nn import GINConv


class GIN(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels=None, num_layers=3, context_dimensions=0):
        super().__init__()
        self.context_vector = context_dimensions != 0
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()

        current_in = in_channels
        for _ in range(num_layers):
            mlp = Sequential(
                Linear(current_in, 2 * hidden_channels),
                BatchNorm(2 * hidden_channels),
                ReLU(),
                Linear(2 * hidden_channels, hidden_channels),
            )
            self.convs.append(GINConv(mlp, train_eps=True))
            self.batch_norms.append(BatchNorm(hidden_channels))
            current_in = hidden_channels

    def forward(self, x, edge_index):
        for conv, batch_norm in zip(self.convs, self.batch_norms):
            x = F.relu(batch_norm(conv(x, edge_index)))
        return x


class GIN_Encounter_GRU_Classifier(nn.Module):

    def __init__(
        self,
        node_in_channels=50,
        gin_hidden_channels=64,
        out_channels=2,
        num_layers=3,
        obs_input_dim=32,
        obs_embedding_dim=32,
        gru_hidden_channels=128,
        context_dimensions=0,
        max_encounters=5,
        time_dim=1,
        pooling="mean",
        dropout=0.5,
    ):
        super().__init__()
        if pooling not in {"mean", "add"}:
            raise ValueError("pooling must be 'mean' or 'add'")

        self.node_in_channels = node_in_channels
        self.gin_hidden_channels = gin_hidden_channels
        self.out_channels = out_channels
        self.obs_input_dim = obs_input_dim
        self.obs_embedding_dim = obs_embedding_dim
        self.gru_hidden_channels = gru_hidden_channels
        self.context_dimensions = context_dimensions
        self.max_encounters = max_encounters
        self.time_dim = time_dim
        self.pooling = pooling
        self.dropout = dropout

        self.gin = GIN(
            in_channels=node_in_channels,
            hidden_channels=gin_hidden_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            context_dimensions=0,
        )

        self.obs_encoder = Sequential(
            Linear(obs_input_dim, obs_embedding_dim),
            nn.LayerNorm(obs_embedding_dim),
            ReLU(),
            Linear(obs_embedding_dim, obs_embedding_dim),
            ReLU(),
        )

        self.gru_input_dim = gin_hidden_channels + obs_embedding_dim + time_dim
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

    def _pool_nodes_to_encounter_tokens(self, node_z, semantic_node_to_token, batch_size, device):
        n_tokens = batch_size * self.max_encounters
        encounter_z = torch.zeros(
            n_tokens,
            self.gin_hidden_channels,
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
        encounter_z.index_add_(0, token_idx, node_z)

        if self.pooling == "mean":
            counts = torch.zeros(n_tokens, 1, dtype=node_z.dtype, device=device)
            counts.index_add_(0, token_idx, torch.ones(token_idx.numel(), 1, dtype=node_z.dtype, device=device))
            encounter_z = encounter_z / counts.clamp(min=1.0)

        return encounter_z

    def forward(
        self,
        semantic_x,
        semantic_edge_index,
        semantic_node_to_token,
        obs_sequence,
        delta_time_sequence,
        sequence_mask,
        context_features=None,
        return_embeddings=False,
    ):
        device = obs_sequence.device
        batch_size = obs_sequence.size(0)
        max_encounters = obs_sequence.size(1)
        if max_encounters != self.max_encounters:
            raise ValueError(
                f"Model was initialized with max_encounters={self.max_encounters}, "
                f"but obs_sequence has T={max_encounters}."
            )

        if semantic_x is not None and semantic_x.numel() > 0:
            node_z = self.gin(semantic_x, semantic_edge_index)
        else:
            node_z = torch.zeros(0, self.gin_hidden_channels, device=device)

        graph_seq = self._pool_nodes_to_encounter_tokens(
            node_z=node_z,
            semantic_node_to_token=semantic_node_to_token,
            batch_size=batch_size,
            device=device,
        ).view(batch_size, self.max_encounters, self.gin_hidden_channels)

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
