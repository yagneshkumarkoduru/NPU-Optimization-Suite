"""Warm (pretrained) XGB cost model for MetaSchedule, trained on finished tuning databases.

This is the fairer MetaSchedule baseline asked for by the novelty audit: instead of starting every task
with an empty XGB model (TVM's default), the model is first trained on the measured trials of other
workloads tuned on the same instance type (here: task sets 1 and 2, 22 tasks x 3 seeds x 2000 trials,
c7a.4xlarge), in the spirit of TenSet-style pretraining (Zheng et al., NeurIPS 2021 Datasets and Benchmarks).
The held-out tasks (set 3) never contribute training data.

  model_path = pretrain(db_root, target, out_path, max_per_db=400, seed=0)
  model = load(model_path)   # a fresh XGBModel with the pretrained data and booster
"""
from __future__ import annotations

import glob
import json
import os
import pathlib
import random
import time

from tvm.s_tir import meta_schedule as ms


def _new_model():
    return ms.cost_model.XGBModel(extractor=ms.feature_extractor.PerStoreFeature(), adaptive_training=True)


def pretrain(db_root: str, target, out_path: str, max_per_db: int = 400, seed: int = 0, log=print) -> dict:
    """Train an XGB cost model on every database_tuning_record.json found under db_root."""
    rng = random.Random(seed)
    model = _new_model()
    t0 = time.perf_counter()
    n_db = n_rec = 0
    for rec_path in sorted(glob.glob(os.path.join(db_root, "**", "database_tuning_record.json"), recursive=True)):
        wl_path = os.path.join(os.path.dirname(rec_path), "database_workload.json")
        if not os.path.exists(wl_path):
            continue
        db = ms.database.JSONDatabase(wl_path, rec_path, allow_missing=False)
        recs = [r for r in db.get_all_tuning_records() if r.run_secs is not None and len(r.run_secs) > 0]
        if not recs:
            continue
        # keep the 25% fastest of the sample budget plus a uniform sample of the rest, so that the model
        # sees both good and bad schedules of every workload
        recs.sort(key=lambda r: sum(float(x.value if hasattr(x, "value") else x) for x in r.run_secs) / len(r.run_secs))
        k_top = max_per_db // 4
        rest = recs[k_top:]
        pick = recs[:k_top] + rng.sample(rest, min(len(rest), max_per_db - k_top))
        # one database = one tuned task = one workload
        ctx = ms.TuneContext(mod=pick[0].workload.mod, target=target)
        cands, res = [], []
        for r in pick:
            try:
                cands.append(r.as_measure_candidate())
                res.append(ms.runner.RunnerResult(run_secs=r.run_secs, error_msg=None))
            except Exception as e:  # a trace that no longer applies: skip it
                log(f"skip record: {repr(e)[:120]}")
        if cands:
            model.update(ctx, cands, res)
            n_rec += len(cands)
        n_db += 1
        log(f"pretrain: {n_db} databases, {n_rec} records, {time.perf_counter() - t0:.0f}s")
    model.save(out_path)
    info = {"databases": n_db, "records": n_rec, "seconds": time.perf_counter() - t0, "max_per_db": max_per_db,
            "path": out_path}
    pathlib.Path(out_path + ".json").write_text(json.dumps(info, indent=1))
    return info


def load(path: str):
    model = _new_model()
    model.load(path)
    return model
