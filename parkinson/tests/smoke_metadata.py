"""Smoke tests for the metadata-aware (E3) pipeline and E0 preservation.

Plain python (pytest isn't installed in the venv). From parkinson/:
    .venv/bin/python tests/smoke_metadata.py            # fast checks only
    .venv/bin/python tests/smoke_metadata.py --backbone # + real XLS-R/Whisper forward on a few clips

No training run is launched; every check uses synthetic tensors, the real
metadata/split code, or a handful of real clips.
"""

import glob
import math
import os
import sys
import traceback

import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flwr.app import ArrayRecord, MetricRecord, RecordDict  # noqa: E402
from flwr.serverapp.strategy.strategy_utils import aggregate_arrayrecords  # noqa: E402

from parkinson import task  # noqa: E402
from parkinson.evaluation import (  # noqa: E402
    binary_metrics,
    count_metrics,
    evaluate_loader,
    metrics_from_counts,
    speaker_level,
)
from parkinson.metadata import (  # noqa: E402
    METADATA_INPUT_DIM,
    attach_metadata,
    encode_metadata,
)
from parkinson.server_app import aggregate_evaluate_metrics, build_strategy, STRATEGIES  # noqa: E402

from parkinson.paths import DATA_ROOT as REPO
DIMS = {"facebook/wav2vec2-xls-r-300m": (1024, 25), "openai/whisper-small": (768, 13)}
RESULTS = []


def check(name):
    def deco(fn):
        def run():
            try:
                fn()
                RESULTS.append((name, "PASS", ""))
            except Exception as exc:  # report every failure, keep going
                RESULTS.append((name, "FAIL", f"{type(exc).__name__}: {exc}"))
                traceback.print_exc()
        run.__name__ = fn.__name__
        return run
    return deco


def synthetic_batch(hidden, layers, batch=4, seq=7, meta=True):
    x = torch.randn(batch, layers, seq, hidden)
    mask = torch.ones(batch, seq, dtype=torch.bool)
    mask[0, 5:] = False
    m = encode_metadata([65.0, None, 40.0, 80.0][:batch], ["F", "M", None, "M"][:batch]) if meta else None
    return x, mask, torch.tensor([0, 1, 0, 1][:batch]), m


# ---------------------------------------------------------------------------


@check("1. NeuroVoz metadata loads and matches every recording")
def t_neurovoz_load():
    ds = task.get_dataset("spanish", use_metadata=True)
    _, rep = attach_metadata(task.get_dataset("spanish"), "spanish")
    pc = rep["per_class"]
    assert pc["HC"]["recordings_unmatched"] == 0 and pc["PD"]["recordings_unmatched"] == 0, pc
    assert rep["ambiguous_speakers"] == [], rep["ambiguous_speakers"]
    assert pc["PD"]["speaker_demographics"]["age_missing"] == 0
    assert pc["PD"]["speaker_demographics"]["sex_missing"] == 0
    assert pc["HC"]["speaker_demographics"]["sex_missing"] == 1, pc["HC"]["speaker_demographics"]
    assert len(ds) == len(task.get_dataset("spanish"))
    print("   HC:", pc["HC"]["speaker_demographics"], "\n   PD:", pc["PD"]["speaker_demographics"])


@check("2. Recording -> speaker -> metadata mapping matches the raw CSV rows")
def t_mapping_against_csv():
    import pandas as pd

    ds = task.get_dataset("spanish", use_metadata=True)
    meta_dir = os.path.join(REPO, "neurovoz_v3", "data", "metadata")
    raw = pd.concat([pd.read_csv(os.path.join(meta_dir, f)) for f in ("metadata_hc.csv", "metadata_pd.csv")])
    raw["path"] = raw["Audio"].apply(lambda a: os.path.join(REPO, "neurovoz_v3", a))
    by_path = raw.set_index("path")
    paths = [a["path"] for a in ds.cast_column("audio", ds.features["audio"].__class__(decode=False))["audio"]]
    for i in range(0, len(ds), 97):
        row = by_path.loc[paths[i]]
        exp_sex = None if math.isnan(row["Sex"]) else ("M" if int(row["Sex"]) == 1 else "F")
        exp_age = row["Age"]
        assert ds[i]["speaker_id"] == f"{row['Group']}_{row['ID']}"
        assert ds[i]["sex"] == exp_sex, (paths[i], ds[i]["sex"], exp_sex)
        assert (math.isnan(ds[i]["age"]) and math.isnan(exp_age)) or ds[i]["age"] == exp_age


@check("3. Age/sex encoding is consistent; missing never becomes F or M")
def t_encoding():
    enc = encode_metadata([60.0, 75.0, None, float("nan"), 15.0], ["F", "M", None, "F", "M"])
    assert enc.shape == (5, METADATA_INPUT_DIM)
    assert enc[0].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    assert enc[1].tolist() == [1.0, 0.0, 0.0, 1.0, 0.0]
    assert enc[2].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0]
    assert enc[3].tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]
    assert enc[4, 0].item() == -3.0  # (15-60)/15 = -3 (clip boundary)
    try:
        encode_metadata([60.0], ["male"])
        raise AssertionError("non-canonical sex accepted")
    except ValueError:
        pass


@check("4. Unmatched / missing metadata is flagged, kept, and reported - never assigned")
def t_unmatched():
    base = task.get_dataset("spanish")
    fake = Dataset.from_dict({"speaker_id": ["HC_999999", base[0]["speaker_id"]], "label": [0, base[0]["label"]]})
    out, rep = attach_metadata(fake, "spanish")
    assert math.isnan(out[0]["age"]) and out[0]["sex"] is None
    assert rep["unmatched_speakers"] == ["HC_999999"]
    assert encode_metadata([out[0]["age"]], [out[0]["sex"]])[0].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0]


@check("5. Italian metadata: 46/48 speakers matched uniquely, known cases resolved, nothing guessed")
def t_italian_matching():
    _, rep = attach_metadata(task.get_dataset("italian"), "italian")
    log = rep["speaker_matches"]
    matched = {k: v["person"] for k, v in log.items() if v["status"] == "matched"}
    assert len(matched) == 46, len(matched)
    assert len(rep["unmatched_speakers"]) == 2
    assert rep["ambiguous_speakers"] == []
    for spk, p in matched.items():  # filename birth year must agree exactly with the table age
        assert p["age"] == 2017 - (1900 + int(spk[8:10])), (spk, p)


@check("5b. Italian speaker aliases merged (one id per person)")
def t_aliases():
    ids = set(task.get_dataset("italian")["speaker_id"])
    for alias, canonical in task._ITALIAN_SPEAKER_ALIASES.items():
        assert alias not in ids and canonical in ids, (alias, canonical)
    assert not any(i.endswith(".wav") for i in ids)
    assert len(ids) == 48, len(ids)


def _speaker_sets(splits):
    return {k: set(v["speaker_id"]) for k, v in splits.items() if v is not None}


@check("6. Splits: E0 and E3 identical (same cohort), speaker-disjoint, centralized = union of the client splits")
def t_splits():
    for name in ("spanish", "italian"):
        full = task.get_dataset(name)
        cohort_e0 = task.get_dataset(name, use_metadata=False, complete_metadata_only=True)
        cohort_e3 = task.get_dataset(name, use_metadata=True, complete_metadata_only=True)
        assert "age" not in cohort_e0.column_names and "age" in cohort_e3.column_names
        assert list(cohort_e0["speaker_id"]) == list(cohort_e3["speaker_id"])
        assert len(cohort_e0) < len(full)  # incomplete-metadata speakers excluded from both
        assert all(not math.isnan(a) for a in cohort_e3["age"]) and all(x is not None for x in cohort_e3["sex"])
        # centralized: the union of the 2 federated clients' splits
        e0 = task.pooled_client_splits(cohort_e0, 2, val_size=0.125)
        e3 = task.pooled_client_splits(cohort_e3, 2, val_size=0.125)
        for k in ("train", "val", "test"):
            assert list(e0[k]["speaker_id"]) == list(e3[k]["speaker_id"])
            assert list(e0[k]["label"]) == list(e3[k]["label"])
        s = _speaker_sets(e0)
        assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
        for lbl in (0, 1):
            assert any(l == lbl for l in e0["val"]["label"]), f"{name}: val lacks class {lbl}"
        # federated: E0 and E3 clients identical; clients speaker-disjoint
        client_spk, union_spk = [], {k: set() for k in ("train", "val", "test")}
        for pid in range(2):
            c0 = task.load_client_splits(name, pid, 2, use_metadata=False, val_size=0.125)
            c3 = task.load_client_splits(name, pid, 2, use_metadata=True, val_size=0.125)
            for k in ("train", "val", "test"):
                assert list(c0[k]["speaker_id"]) == list(c3[k]["speaker_id"])
            cs = _speaker_sets(c0)
            assert not (cs["train"] & cs["val"]) and not (cs["train"] & cs["test"]) and not (cs["val"] & cs["test"])
            client_spk.append(set().union(*cs.values()))
            # each client's test split is still its original 20% (legacy) test speakers
            _, legacy_test = task.group_train_test_split(
                task.get_client_partition(cohort_e0, pid, 2), test_size=0.2, seed=42
            )
            assert list(c0["test"]["speaker_id"]) == list(legacy_test["speaker_id"])
            for k in ("train", "val", "test"):
                union_spk[k] |= cs[k]
        assert not (client_spk[0] & client_spk[1])
        # centralized and federated use exactly the same speakers in every split
        assert _speaker_sets(e0) == union_spk, f"{name}: centralized splits != union of client splits"
        # legacy protocol (no metadata, no val) still uses the full dataset
        legacy = task.load_client_splits(name, 0, 2, use_metadata=False, val_size=0.0)
        assert legacy["val"] is None and set(legacy["test"]["speaker_id"]) <= set(full["speaker_id"])
        print(f"   {name}: cohort {len(cohort_e0)}/{len(full)} recordings; central sizes",
              {k: len(v) for k, v in e0.items()})


@check("6b. Cross-site: client i = whole dataset i, with exactly its single-dataset splits")
def t_cross_site_splits():
    sites = task.parse_sites("italian,spanish")
    assert sites == ["italian", "spanish"] and task.parse_sites("spanish") == ["spanish"]
    site_speakers = []
    for pid, site in enumerate(sites):
        xs = task.load_client_splits("italian,spanish", pid, 2, use_metadata=False, val_size=0.125)
        single = task.pooled_client_splits(
            task.get_dataset(site, use_metadata=False, complete_metadata_only=True), 2, val_size=0.125
        )
        for k in ("train", "val", "test"):
            assert list(xs[k]["speaker_id"]) == list(single[k]["speaker_id"]), f"{site} {k} differs"
        site_speakers.append(set().union(*_speaker_sets(xs).values()))
    assert not (site_speakers[0] & site_speakers[1])
    for bad in ((3, 0.125), (2, 0.0)):
        try:
            task.load_client_splits("italian,spanish", 0, bad[0], val_size=bad[1])
        except ValueError:
            continue
        raise AssertionError(f"cross-site accepted num_partitions/val_size {bad}")


@check("6c. 4 / 6 clients: same train/val/test speakers as centralized, regrouped; 2 clients unchanged")
def t_four_client_splits():
    for n in (4, 6):
        for name in ("italian", "spanish"):
            for meta in (False, True):
                cohort = task.get_dataset(name, use_metadata=meta, complete_metadata_only=True)
                central = _speaker_sets(task.pooled_client_splits(cohort, 2, val_size=0.125))
                clients = [_speaker_sets(task.load_client_splits(name, pid, n, use_metadata=meta, val_size=0.125))
                           for pid in range(n)]
                for k in ("train", "val", "test"):
                    assert set().union(*(c[k] for c in clients)) == central[k], f"{name} {k}: union != centralized"
                    assert sum(len(c[k]) for c in clients) == len(central[k]), f"{name} {k}: speaker on 2 clients"
                    # every client gets a speaker whenever the split has enough (Italian val: 4 speakers, so
                    # with 6 clients two clients have no validation speaker and report 0 examples)
                    assert sum(bool(c[k]) for c in clients) == min(n, len(central[k])), f"{name} {k}: empty client"
                for a in range(n):
                    for b in range(a + 1, n):
                        assert not (set().union(*clients[a].values()) & set().union(*clients[b].values()))
            print(f"   {n} clients, {name}: speakers per client (train/val/test)",
                  [tuple(len(c[k]) for k in ("train", "val", "test")) for c in clients])
    # the 2-client E0/E3 split and the legacy 4-client protocol keep their old code path
    cohort = task.get_dataset("italian", use_metadata=False, complete_metadata_only=True)
    two = task.load_client_splits("italian", 1, 2, use_metadata=False, val_size=0.125)
    assert list(two["test"]["speaker_id"]) == list(task.client_splits(cohort, 1, 2, 0.125)["test"]["speaker_id"])
    legacy = task.load_client_splits("italian", 3, 4, use_metadata=False, val_size=0.0)
    assert list(legacy["test"]["speaker_id"]) == list(
        task.client_splits(task.get_dataset("italian"), 3, 4, 0.0)["test"]["speaker_id"])


@check("7. Net shapes (both backbones, both modes) + E3 inherits E0 init")
def t_shapes():
    for model_name, (h, l) in DIMS.items():
        task.set_seed(42)
        e0 = task.Net(h, l)
        task.set_seed(42)
        e3 = task.Net(h, l, use_metadata=True)
        x, mask, _, m = synthetic_batch(h, l)
        assert e0(x, mask=mask).shape == (4, 2)
        assert e3(x, mask=mask, metadata=m).shape == (4, 2)
        assert e3.fc1.in_features == 3 * h + 16 and e0.fc1.in_features == 3 * h
        sd0, sd3 = e0.state_dict(), e3.state_dict()
        for k, v in sd0.items():
            if k == "fc1.weight":
                assert torch.equal(sd3[k][:, : 3 * h], v)
            else:
                assert torch.equal(sd3[k], v), k
        extra = sorted(set(sd3) - set(sd0))
        assert extra == ["metadata_encoder.0.bias", "metadata_encoder.0.weight"], extra
        for bad in ((e0, m), (e3, None)):
            try:
                bad[0](x, mask=mask, metadata=bad[1])
                raise AssertionError("metadata mismatch not rejected")
            except ValueError:
                pass


@check("8. Training step: loss, backward; metadata params receive gradients")
def t_grads():
    h, l = DIMS["openai/whisper-small"]
    net = task.Net(h, l, use_metadata=True)
    net.train()
    x, mask, y, m = synthetic_batch(h, l)
    loss = torch.nn.CrossEntropyLoss(label_smoothing=0.1)(net(x, mask=mask, metadata=m), y)
    loss.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None, f"no grad: {name}"
    assert net.metadata_encoder[0].weight.grad.abs().sum() > 0
    assert net.fc1.weight.grad[:, 3 * h :].abs().sum() > 0
    # task.train() on a tiny loader runs end to end
    ds = task.EmbeddingDataset([torch.randn(l, 5, h).half() for _ in range(6)], [0, 1] * 3,
                               metadata=list(encode_metadata([60.0] * 6, ["F", "M", None] * 2)))
    loader = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=task.embedding_collate_fn)
    before = net.metadata_encoder[0].weight.detach().clone()
    task.train(net, loader, epochs=1, lr=1e-3, device="cpu")
    assert not torch.equal(before, net.metadata_encoder[0].weight)


@check("9. Shuffled batching keeps each embedding aligned with its own metadata")
def t_alignment():
    n, h, l = 12, 4, 2
    embs = [torch.full((l, 3, h), float(i)).half() for i in range(n)]
    ages = [60.0 + 15.0 * (i / 10) for i in range(n)]  # age_z = i/10
    ds = task.EmbeddingDataset(embs, list(range(n)), metadata=list(encode_metadata(ages, ["F"] * n)))
    for x, mask, y, m in DataLoader(ds, batch_size=5, shuffle=True, collate_fn=task.embedding_collate_fn):
        assert torch.allclose(x[:, 0, 0, 0], y.float())
        assert torch.allclose(m[:, 0] * 10, y.float(), atol=1e-4)


@check("10. Legacy baseline checkpoints load into Net(use_metadata=False)")
def t_legacy_ckpts():
    paths = glob.glob(os.path.join(REPO, "legacy_results", "federated", "best_model_*.pt")) + glob.glob(
        os.path.join(REPO, "legacy_results", "centralized", "best_model_*.pt")
    )
    assert paths, "no legacy checkpoints found"
    for p in paths:
        h, l = DIMS["openai/whisper-small"] if "whisper" in p else DIMS["facebook/wav2vec2-xls-r-300m"]
        # Legacy checkpoints predate audio_norm (added 2026-10-22); every
        # other weight must still fit exactly.
        res = task.Net(h, l).load_state_dict(torch.load(p, map_location="cpu"), strict=False)
        assert not res.unexpected_keys, res.unexpected_keys
        assert sorted(res.missing_keys) == ["audio_norm.bias", "audio_norm.weight"], res.missing_keys
    print(f"   loaded {len(paths)} checkpoints")


@check("11. FL: ArrayRecord round-trip + FedAvg aggregation include metadata encoder")
def t_fl_params():
    h, l = DIMS["facebook/wav2vec2-xls-r-300m"]
    a, b = task.Net(h, l, use_metadata=True), task.Net(h, l, use_metadata=True)
    rec_a, rec_b = ArrayRecord.from_torch_state_dict(a.state_dict()), ArrayRecord.from_torch_state_dict(b.state_dict())
    back = rec_a.to_torch_state_dict()
    assert set(back) == set(a.state_dict()) and all(torch.equal(back[k], a.state_dict()[k]) for k in back)
    replies = [
        RecordDict({"arrays": rec_a, "metrics": MetricRecord({"num-examples": 30})}),
        RecordDict({"arrays": rec_b, "metrics": MetricRecord({"num-examples": 10})}),
    ]
    agg = aggregate_arrayrecords(replies, "num-examples").to_torch_state_dict()
    key = "metadata_encoder.0.weight"
    expected = 0.75 * a.state_dict()[key] + 0.25 * b.state_dict()[key]
    assert torch.allclose(agg[key], expected, atol=1e-6)
    c = task.Net(h, l, use_metadata=True)
    c.load_state_dict(agg)
    # backbone is never part of the exchanged state
    assert not any(k.startswith(("wav2vec2", "encoder", "feature")) for k in agg)


@check("12. FL: evaluation counts are summed, loss/acc weighted as before; all strategies build")
def t_fl_metrics():
    def rec(n, acc, loss, tp, tn, fp, fn):
        m = {"num-examples": n, "eval_acc": acc, "eval_loss": loss}
        for p in ("rec", "spk"):
            m.update({f"{p}_tp": tp, f"{p}_tn": tn, f"{p}_fp": fp, f"{p}_fn": fn})
        return RecordDict({"metrics": MetricRecord(m)})

    agg = aggregate_evaluate_metrics([rec(30, 0.9, 0.3, 10, 17, 1, 2), rec(10, 0.5, 0.7, 2, 3, 3, 2)], "num-examples")
    assert abs(agg["eval_acc"] - 0.8) < 1e-9 and abs(agg["eval_loss"] - 0.4) < 1e-9
    assert (agg["rec_tp"], agg["rec_tn"], agg["rec_fp"], agg["rec_fn"]) == (12, 20, 4, 4)
    for name in STRATEGIES:
        build_strategy({"strategy": name, "fraction-train": 1.0, "lr": 0.0007})


@check("13. Metric definitions (counts, balanced acc, specificity, AUC, speaker aggregation)")
def t_metrics():
    m = metrics_from_counts(tp=8, tn=6, fp=4, fn=2)
    assert abs(m["recall"] - 0.8) < 1e-9 and abs(m["specificity"] - 0.6) < 1e-9
    assert abs(m["balanced_accuracy"] - 0.7) < 1e-9 and m["confusion_matrix"] == [[6, 4], [2, 8]]
    assert binary_metrics([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])["roc_auc"] == 0.75
    y, p, s = speaker_level([0, 0, 1, 1, 1], [0.2, 0.6, 0.9, 0.1, 0.5], ["a", "a", "b", "b", "b"])
    assert list(y) == [0, 1] and np.allclose(p, [0.4, 0.5])


@check("14. evaluate_loader / count_metrics end to end on synthetic embeddings")
def t_eval_loader():
    h, l = DIMS["openai/whisper-small"]
    ds = task.EmbeddingDataset([torch.randn(l, 4, h).half() for _ in range(6)], [0, 0, 1, 1, 0, 1],
                               metadata=list(encode_metadata([50.0] * 6, ["F"] * 6)),
                               speaker_ids=["a", "a", "b", "b", "c", "d"])
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=task.embedding_collate_fn)
    res = evaluate_loader(task.Net(h, l, use_metadata=True), loader, "cpu")
    assert res["recording"]["n"] == 6 and res["speaker"]["n"] == 4
    c = count_metrics(res)
    assert sum(c[f"rec_{k}"] for k in ("tp", "tn", "fp", "fn")) == 6
    loss, acc = task.test(task.Net(h, l, use_metadata=True), loader, "cpu")
    assert 0 <= acc <= 1


@check("15. Real backbones: frozen XLS-R / Whisper embeddings -> E0 and E3 heads, real metadata")
def t_backbones():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ds = task.get_dataset("spanish", use_metadata=True)
    # a few clips from 2 HC + 2 PD speakers
    idx = [0, 1] + [i for i, l in enumerate(ds["label"]) if l == 1][:2]
    sub = ds.select(idx)
    for model_name, (h, l) in DIMS.items():
        assert task.get_model_dims(model_name) == (h, l)
        loader = task.build_loader(sub, model_name, device, ("smoke", model_name), True, 2, shuffle=False)
        base = task.get_base_model(model_name)
        assert not any(p.requires_grad for p in base.parameters())
        x, mask, y, m = next(iter(loader))
        assert x.shape[1] == l and x.shape[3] == h and m.shape == (2, METADATA_INPUT_DIM)
        e3 = task.Net(h, l, use_metadata=True).to(device)
        res = evaluate_loader(e3, loader, device)
        assert res["recording"]["n"] == 4
        e0_loader = task.build_loader(sub, model_name, device, ("smoke", model_name), False, 2, shuffle=False)
        assert task.Net(h, l)(next(iter(e0_loader))[0], mask=next(iter(e0_loader))[1]).shape == (2, 2)
        print(f"   {model_name}: emb {tuple(x.shape)} on {device}; E3 eval ok")


if __name__ == "__main__":
    tests = [t_neurovoz_load, t_mapping_against_csv, t_encoding, t_unmatched, t_italian_matching, t_aliases, t_splits, t_cross_site_splits, t_four_client_splits,
             t_shapes, t_grads, t_alignment, t_legacy_ckpts, t_fl_params, t_fl_metrics, t_metrics, t_eval_loader]
    if "--backbone" in sys.argv:
        tests.append(t_backbones)
    for t in tests:
        t()
    print("\n" + "=" * 70)
    for name, status, msg in RESULTS:
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""))
    failed = sum(s == "FAIL" for _, s, _ in RESULTS)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} passed")
    sys.exit(1 if failed else 0)
