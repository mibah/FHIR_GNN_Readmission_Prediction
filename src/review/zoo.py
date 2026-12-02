from __future__ import annotations

import copy
import importlib
import pickle
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import gin_core as G
from .common import P, abspath, batch_pids, out_path, split_keys

PKL = {
    ("homo", "old"): "data/temporal_primary_case_control/homo/tmp/batches_temporal_gru_obs.pkl",
    ("homo", "fixedloader"): "data/temporal_primary_case_control/homo/tmp/batches_temporal_gru_obs_fixedloader.pkl",
    ("homo", "late_removed"): "data/review_late_codes_removed/homo/tmp/batches_late_removed.pkl",
    ("hetero", "old"): "data/temporal_primary_case_control/hetero/tmp/batches_hgt_temporal_gru_obs.pkl",
}
BASE = dict(node_in_channels=50, out_channels=2, obs_input_dim=32, obs_embedding_dim=32, gru_hidden_channels=128,
            context_dimensions=17, max_encounters=5, time_dim=1, pooling="mean", dropout=0.5)

SPECS = {
    "gin": dict(fam="homo", runner="sup_graph_gin_temporal_runner_v5_real_split_eval", mod="nn_models.GIN_temporal_eval", cls="GIN_Encounter_GRU_Classifier",
                lr=0.01, kw=dict(gin_hidden_channels=64, num_layers=3)),
    "gcn": dict(fam="homo", runner="sup_graph_gcn_temporal_runner_eval", mod="nn_models.GCN_temporal_eval", cls="GCN_Encounter_GRU_Classifier",
                lr=0.001, kw=dict(gcn_hidden_channels=64, num_layers=3)),
    "gat": dict(fam="homo", runner="sup_graph_gat_temporal_runner_eval", mod="nn_models.GAT_temporal_eval", cls="GAT_Encounter_GRU_Classifier",
                lr=0.01, kw=dict(gat_hidden_channels=64, heads=2)),
    "sage": dict(fam="homo", runner="sup_graph_sage_temporal_runner_eval", mod="nn_models.SAGE_temporal_eval", cls="SAGE_Encounter_GRU_Classifier",
                 lr=0.01, kw=dict(sage_hidden_channels=64, num_layers=3)),
    "mlp": dict(fam="homo", runner="sup_graph_mlp_temporal_runner_eval", mod="nn_models.MLP_temporal_eval", cls="MLP_Encounter_GRU_Classifier",
                lr=0.01, kw=dict(mlp_hidden_channels=64, num_layers=3)),
    "rgcn": dict(fam="homo", runner="sup_graph_rgcn_temporal_runner_eval", mod="nn_models.RGCN_temporal_eval", cls="RGCN_Encounter_GRU_Classifier",
                 lr=0.001, kw=dict(rgcn_hidden_channels=64, num_layers=2, num_bases=None), edge_type=True),
    "hgt": dict(fam="hetero", runner="sup_graph_hgt_temporal_runner_eval", mod="nn_models.HGT_temporal_eval", cls="HGT_Encounter_GRU_Classifier",
                lr=0.001, kw=dict(hgt_hidden_channels=64, num_heads=2, num_layers=1)),
    "hgcn": dict(fam="hetero", runner="sup_graph_hgcn_temporal_runner_eval", mod="nn_models.DynamicHGCN_temporal_eval", cls="DynamicHGCN_Encounter_GRU_Classifier",
                 lr=0.001, kw=dict(hgcn_hidden_channels=64, num_layers=2)),
}

_B, _T, _M = {}, {}, {}

CONTEXT_MASK = torch.zeros(17)
CONTEXT_MASK[[0, 1, 2, 3, 12]] = 1.0


def batches(fam, graph):
    k = (fam, graph)
    if k not in _B:
        _B[k] = pickle.load(open(abspath(PKL[k]), "rb"))
    return _B[k]


def runner_mod(name):
    G.runner()
    return importlib.import_module(SPECS[name]["runner"])


def tcache(name, graph, order_variant=None, k=5):
    spec = SPECS[name]
    key = (name, graph, k)
    if key in _T:
        return _T[key]
    f = out_path("cache", f"zoo_{name}_{graph}.pt" if k == 5 else f"zoo_{name}_{graph}_k{k}.pt")
    if f.exists():
        _T[key] = torch.load(f, weights_only=False)
        return _T[key]
    R = runner_mod(name)
    B = batches(spec["fam"], graph)
    out = {}
    for i, (kk, b) in enumerate(sorted(B.items())):
        if spec["fam"] == "homo":
            out[kk] = R.build_temporal_batch(b, G.graph_utils(), max_encounters=k, device=None)
        else:
            out[kk] = R.build_temporal_hetero_batch(b, max_encounters=k, device=None, node_in_channels=50, standardize_context=True)
    torch.save(out, f)
    _T[key] = out
    return out


def make(name, graph, kw_over=None):
    spec = SPECS[name]
    mod = importlib.import_module(spec["mod"]) if True else None
    cls = getattr(mod, spec["cls"])
    kw = {**BASE, **spec["kw"], **(kw_over or {})}
    if name == "rgcn":
        R = runner_mod("rgcn")
        kw["num_relations"] = R.infer_num_relations_from_batches(batches("homo", graph))
    if spec["fam"] == "hetero":
        R = runner_mod(name)
        kw["metadata"] = R.build_semantic_metadata(batches("hetero", graph))
        kw["node_types"] = R.SEMANTIC_NODE_TYPES
        kw.pop("node_in_channels")
        kw["node_in_channels"] = 50
    return cls(**kw)


def forward(model, t, name):
    spec = SPECS[name]
    common = dict(obs_sequence=t["obs_sequence"], delta_time_sequence=t["delta_time_sequence"], sequence_mask=t["sequence_mask"],
                  context_features=t["context_features"] * CONTEXT_MASK)
    if spec["fam"] == "hetero":
        return model(x_dict=t["x_dict"], edge_index_dict=t["edge_index_dict"], node_to_token_dict=t["node_to_token_dict"], **common)
    kw = dict(semantic_x=t["semantic_x"], semantic_edge_index=t["semantic_edge_index"], semantic_node_to_token=t["semantic_node_to_token"], **common)
    if spec.get("edge_type"):
        kw["semantic_edge_type"] = t["semantic_edge_type"]
    return model(**kw)


def _pred(model, cache, keys, name, B):
    model.eval()
    rows = []
    with torch.no_grad():
        for k in keys:
            p = forward(model, cache[k], name).exp()[:, 1].numpy()
            pids, labels = batch_pids(B[k])
            rows += [dict(pid=a, label=int(b), prob=float(c)) for a, b, c in zip(pids, labels, p)]
    return pd.DataFrame(rows)


def _vloss(model, cache, keys, name):
    model.eval()
    tot = n = 0
    with torch.no_grad():
        for k in keys:
            y = cache[k]["labels"].long()
            tot += float(F.nll_loss(forward(model, cache[k], name), y, reduction="sum"))
            n += len(y)
    return tot / max(n, 1)


def train(name, graph="old", seed=42, split_seed=None, epochs=None, tf=None, kw_over=None, lr=None, k=5):
    spec = SPECS[name]
    split_seed = seed if split_seed is None else split_seed
    epochs = epochs or P("gin")["num_epochs"]
    B = batches(spec["fam"], graph)
    keys = split_keys(B, split_seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cache = tcache(name, graph, k=k)
    if tf is not None:
        rng = np.random.default_rng(10_000 + seed)
        cache = {k: tf(t, rng) for k, t in sorted(cache.items())}
    model = make(name, graph, dict(kw_over or {}, max_encounters=k))
    opt = torch.optim.Adam(model.parameters(), lr=lr or spec["lr"])
    rng = random.Random(seed)
    best, state, bep = float("inf"), None, -1
    for ep in range(epochs):
        model.train()
        order = list(keys["train"])
        rng.shuffle(order)
        for k in order:
            opt.zero_grad()
            F.nll_loss(forward(model, cache[k], name), cache[k]["labels"].long()).backward()
            opt.step()
        vl = _vloss(model, cache, keys["val"], name)
        if vl < best:
            best, state, bep = vl, copy.deepcopy(model.state_dict()), ep
    model.load_state_dict(state)
    return dict(test=_pred(model, cache, keys["test"], name, B), val=_pred(model, cache, keys["val"], name, B), best_epoch=bep, best_val_loss=best)


def tf_edges_removed(t, rng, k=5):
    t = dict(t)
    t["semantic_edge_index"] = torch.empty((2, 0), dtype=torch.long)
    if "semantic_edge_type" in t:
        t["semantic_edge_type"] = torch.empty((0,), dtype=torch.long)
    return t


def tf_edges_shuffled(t, rng, k=5):
    t = dict(t)
    ei = t["semantic_edge_index"].numpy()
    tok = t["semantic_node_to_token"].numpy()
    if ei.shape[1] == 0:
        return t
    pat = tok[ei[0]] // k
    dst = ei[1].copy()
    for g in np.unique(pat):
        pos = np.where(pat == g)[0]
        dst[pos] = ei[1][rng.permutation(pos)]
    t["semantic_edge_index"] = torch.as_tensor(np.stack([ei[0], dst]), dtype=torch.long)
    return t


def tf_edges_random(t, rng, k=5):
    t = dict(t)
    ei = t["semantic_edge_index"].numpy()
    tok = t["semantic_node_to_token"].numpy()
    if ei.shape[1] == 0:
        return t
    pat_e = tok[ei[0]] // k
    pat_n = tok // k
    src, dst = ei[0].copy(), ei[1].copy()
    for g in np.unique(pat_e):
        pos = np.where(pat_e == g)[0]
        nodes = np.where(pat_n == g)[0]
        src[pos] = rng.choice(nodes, len(pos))
        dst[pos] = rng.choice(nodes, len(pos))
    t["semantic_edge_index"] = torch.as_tensor(np.stack([src, dst]), dtype=torch.long)
    return t


def tf_order_shuffled(t, rng, k=5):
    t = dict(t)
    mask = t["sequence_mask"]
    obs, dt = t["obs_sequence"].clone(), t["delta_time_sequence"].clone()
    tok = t["semantic_node_to_token"].clone()
    for g in range(mask.size(0)):
        m = int(mask[g].sum())
        if m < 2:
            continue
        perm = rng.permutation(m)
        obs[g, :m] = t["obs_sequence"][g, perm]
        dt[g, :m] = t["delta_time_sequence"][g, perm]
        inv = np.argsort(perm)
        sel = ((tok // k) == g) & (tok >= 0)
        old = (tok[sel] % k).numpy()
        tok[sel] = g * k + torch.as_tensor(inv[old], dtype=torch.long)
    t["obs_sequence"], t["delta_time_sequence"], t["semantic_node_to_token"] = obs, dt, tok
    return t


def tf_order_and_edges(t, rng, k=5):
    return tf_order_shuffled(tf_edges_random(t, rng, k), rng, k)


TF = {"main": None, "edges_removed": tf_edges_removed, "edges_shuffled": tf_edges_shuffled, "edges_random": tf_edges_random,
      "order_shuffled": tf_order_shuffled, "order_and_edges_random": tf_order_and_edges}


def tf_cross_encounter(t, rng, k=5):
    t = dict(t)
    ei = t["semantic_edge_index"].numpy()
    tok = t["semantic_node_to_token"].numpy()
    if ei.shape[1] == 0:
        return t
    pat_e = tok[ei[0]] // k
    pat_n = tok // k
    add_s, add_d = [], []
    for g in np.unique(pat_e):
        n_add = int((pat_e == g).sum())
        nodes = np.where(pat_n == g)[0]
        if len(np.unique(tok[nodes])) < 2:
            continue
        s = rng.choice(nodes, n_add)
        d = np.empty(n_add, dtype=nodes.dtype)
        for i, a in enumerate(s):
            other = nodes[tok[nodes] != tok[a]]
            d[i] = rng.choice(other)
        add_s.append(s)
        add_d.append(d)
    if add_s:
        new = np.stack([np.concatenate(add_s), np.concatenate(add_d)])
        t["semantic_edge_index"] = torch.as_tensor(np.concatenate([ei, new], axis=1), dtype=torch.long)
    return t


def tf_cross_and_order(t, rng, k=5):
    return tf_order_shuffled(tf_cross_encounter(t, rng, k), rng, k)


TF["cross_encounter_edges"] = tf_cross_encounter
TF["cross_encounter_and_order"] = tf_cross_and_order
