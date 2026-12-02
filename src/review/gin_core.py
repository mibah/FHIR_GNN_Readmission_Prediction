from __future__ import annotations

import pandas as pd
import torch
import torch.nn.functional as F

from .common import batch_pids, load_batches, out_path

_RUNNER = None
_GU = None


def runner():
    global _RUNNER
    if _RUNNER is None:
        import importlib
        import sys
        import types
        import pandas as _pd
        import pandas.core.common as _pcc
        if not hasattr(_pcc, "SettingWithCopyWarning"):
            _pcc.SettingWithCopyWarning = _pd.errors.SettingWithCopyWarning
        for name, attrs in (("neo4j", {"GraphDatabase": None}),
                            ("comorbidipy", {"comorbidity": None})):
            try:
                __import__(name)
            except ImportError:
                m = types.ModuleType(name)
                for k_, v_ in attrs.items():
                    setattr(m, k_, v_)
                sys.modules[name] = m
        _RUNNER = importlib.import_module("sup_graph_gin_temporal_runner_v5_real_split_eval")
    return _RUNNER


def graph_utils():
    global _GU
    if _GU is None:
        from utils.graph_utils import Supervised_utils
        _GU = Supervised_utils()
    return _GU


_BATCHES = None
_TCACHE = {}


def batches():
    global _BATCHES
    if _BATCHES is None:
        _BATCHES = load_batches()
    return _BATCHES


def _build_fixed(batch, base, k):
    from datetime import datetime

    R = runner()
    data = batch["data"]
    n = data.x.size(0)
    node_keys, attr_by_key = R._get_node_keys_in_x_order(batch, n)
    graph_of_row = torch.as_tensor(graph_utils().get_readout_mapping(batch), dtype=torch.long).tolist()
    pids, _ = batch_pids(batch)
    pat_by_pid = _patients_by_pid()
    enc_rows = {}
    for i, key in enumerate(node_keys):
        if R._is_encounter_key(key):
            enc_rows.setdefault(graph_of_row[i], []).append(i)
    key_row = {key: i for i, key in enumerate(node_keys)}
    node_to_token = torch.full((n,), -1, dtype=torch.long)
    is_code = torch.zeros(n, dtype=torch.bool)
    pairs = []
    for g in range(len(pids)):
        recs = []
        for i in enc_rows.get(g, []):
            at = attr_by_key.get(node_keys[i], {})
            ts = R._parse_timestamp(at.get("encounter_start") or at.get("start") or at.get("period_start"))
            recs.append((ts is None, ts if ts is not None else datetime.min, node_keys[i], i))
        recs.sort(key=lambda r: (r[0], r[1], r[2]))
        recs = recs[-k:]
        tok = {}
        for pos, r in enumerate(recs):
            node_to_token[r[3]] = g * k + pos
            tok[r[2]] = (g * k + pos, r[3])
        for code_key, enc_key in pat_by_pid[pids[g]]["code_enc"].items():
            if enc_key in tok and code_key in key_row:
                ci = key_row[code_key]
                node_to_token[ci] = tok[enc_key][0]
                is_code[ci] = True
                pairs.append((ci, tok[enc_key][1]))
    mask = node_to_token >= 0
    new_idx = torch.full((n,), -1, dtype=torch.long)
    new_idx[mask] = torch.arange(int(mask.sum()))
    pr = torch.as_tensor(pairs, dtype=torch.long).t() if pairs else torch.empty((2, 0), dtype=torch.long)
    pr = new_idx[pr] if pr.numel() else pr
    t = dict(base)
    t["semantic_x"] = data.x[mask]
    t["semantic_node_to_token"] = node_to_token[mask]
    t["code_pairs"] = pr
    t["is_code"] = is_code[mask]
    t["semantic_edge_index"] = torch.cat([pr, pr.flip(0)], dim=1)
    return t


_PBP = None


def _patients_by_pid():
    global _PBP
    if _PBP is None:
        from .common import load_patients
        _PBP = {p["pid"]: p for p in load_patients()}
    return _PBP


def temporal_cache(k, graph="loader"):
    if graph == "fixed":
        key_ = ("fixed", k)
        if key_ in _TCACHE:
            return _TCACHE[key_]
        f = out_path("cache", f"temporal_fixed_k{k}.pt")
        if f.exists():
            _TCACHE[key_] = torch.load(f, weights_only=False)
            return _TCACHE[key_]
        base = temporal_cache(k)
        out = {}
        for i, (key, b) in enumerate(sorted(batches().items())):
            out[key] = _build_fixed(b, base[key], k)
            if i % 10 == 0:
                print(f"  [cache fixed k={k}] {i + 1}/{len(batches())}")
        torch.save(out, f)
        _TCACHE[key_] = out
        return out
    if k in _TCACHE:
        return _TCACHE[k]
    f = out_path("cache", f"temporal_k{k}.pt")
    if f.exists():
        _TCACHE[k] = torch.load(f, weights_only=False)
        return _TCACHE[k]
    R, gu = runner(), graph_utils()
    out = {}
    for i, (key, b) in enumerate(sorted(batches().items())):
        out[key] = R.build_temporal_batch(b, gu, max_encounters=k, device=None)
        if i % 10 == 0:
            print(f"  [cache k={k}] {i + 1}/{len(batches())}")
    torch.save(out, f)
    _TCACHE[k] = out
    return out


def _forward(model, t):
    return model(semantic_x=t["semantic_x"], semantic_edge_index=t["semantic_edge_index"],
                 semantic_node_to_token=t["semantic_node_to_token"], obs_sequence=t["obs_sequence"],
                 delta_time_sequence=t["delta_time_sequence"], sequence_mask=t["sequence_mask"],
                 context_features=t["context_features"])


def predict(model, cache, keys):
    model.eval()
    rows = []
    with torch.no_grad():
        for key in keys:
            t = cache[key]
            out = _forward(model, t)
            p = out.exp()[:, 1].numpy()
            pids, labels = batch_pids(batches()[key])
            rows += [dict(pid=a, label=int(b), prob=float(c)) for a, b, c in zip(pids, labels, p)]
    return pd.DataFrame(rows)


def val_loss(model, cache, keys):
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for key in keys:
            t = cache[key]
            out = _forward(model, t)
            y = t["labels"].long()
            tot += float(F.nll_loss(out, y, reduction="sum"))
            n += len(y)
    return tot / max(n, 1)
