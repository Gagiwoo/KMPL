""": table 8 pooled rows and per-cell differences, episode-level (current method) vs seed-level bootstrap.
Reads stored contact-check jsons only (no policy run). Run: python -I r9_equal_margin_seedboot.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path((__import__("pathlib").Path(__file__).resolve().parents[2].as_posix() + ""))
sys.path.insert(0, str(ROOT / "11_validation"))
import r16_equal_margin_summary as S
import r10_revision_tables as rt

R, R16, C = S.R, S.R16, S.R / "confirm"
OUT = Path(__file__).resolve().parent
NB = 10000
BASE_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20261122


def seed_boot(d, seeds, rng):
    """cluster bootstrap: resample unique seeds, keep all episodes of a seed; mean over all included episodes"""
    d = np.asarray(d, float)
    seeds = np.asarray(seeds)
    us = np.unique(seeds)
    sums = np.array([d[seeds == s].sum() for s in us])
    cnt = np.array([(seeds == s).sum() for s in us], float)
    idx = rng.integers(0, len(us), size=(NB, len(us)))
    m = sums[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))], len(us)


def ep_boot(d, rng):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), size=(NB, len(d)))
    m = d[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def sets():
    out = {}
    base = S.load_contact(C / "diag_contact_check.json")
    delta = {}
    delta.update(S.load_contact(R16 / "r16c_kmplH_contact.json"))
    delta.update(S.load_contact(R16 / "r16a_in_contact.json"))
    out["A_in"] = (base, delta)
    base = S.load_contact(C / "diag_contact_check_outside.json")
    delta = S.load_contact(R16 / "r16a_out_contact.json")
    out["A_out"] = (base, delta)
    X = R / "r12" / "r12_x1_contact.json"
    base = S.load_contact(X, base_only=True)
    delta = S.load_contact(X, delta_only=True)
    delta.update(S.load_contact(R16 / "r16b_x1_contact.json"))
    out["B_x1"] = (base, delta)
    return out


def main():
    SETS = sets()
    res = dict(note="seed-level = resample 30 seeds with replacement, keep all densities/models of a seed together",
               nboot=NB, rng_base=BASE_SEED, pooled=[], percell=[], kmpl_delta_effect=[], sanity=[])
    for tag, (base, delta) in SETS.items():
        kk = {k[1:]: v for k, v in delta.items() if k[0] == "kmpl"}
        vv = {k[1:]: v for k, v in delta.items() if k[0] == "vfh3d"}
        aa = {k[1:]: v for k, v in delta.items() if k[0] == "surface_apf"}
        kb = {k[1:]: v for k, v in base.items() if k[0] == "kmpl"}
        vb = {k[1:]: v for k, v in base.items() if k[0] == "vfh3d"}
        for contrast, A, B in (("kmpl_d-vfh_d", kk, vv), ("kmpl_0-vfh_0", kb, vb), ("kmpl_d-apf_d", kk, aa)):
            keys = sorted(set(A) & set(B))
            if not keys:
                continue
            for ri, rule in enumerate(("point", "segment")):
                d = np.array([A[k][ri] - B[k][ri] for k in keys])
                sd = np.array([k[2] for k in keys])
                dyn = np.array([k[0] for k in keys])
                gam = np.array([k[1] for k in keys])
                groups = [(dy, dyn == dy) for dy in S.DYNS if (dyn == dy).any()]
                groups.append(("ALL", np.ones(len(keys), bool)))
                for gi, (name, msk) in enumerate(groups):
                    rng1 = np.random.default_rng([BASE_SEED, 1, hash_tag(tag), hash_tag(contrast), ri, gi])
                    rng2 = np.random.default_rng([BASE_SEED, 2, hash_tag(tag), hash_tag(contrast), ri, gi])
                    c_ep = ep_boot(d[msk], rng1)
                    c_sd, ns = seed_boot(d[msk], sd[msk], rng2)
                    res["pooled"].append(dict(set=tag, contrast=contrast, rule=rule, group=name, n_pairs=int(msk.sum()),
                                              n_seeds=ns, mean=float(d[msk].mean()), ci_episode=c_ep, ci_seed=c_sd))
                if contrast == "kmpl_d-vfh_d" or contrast == "kmpl_0-vfh_0" or contrast == "kmpl_d-apf_d":
                    cells = sorted({(k[0], k[1]) for k in keys}, key=lambda c: (S.DYNS.index(c[0]), c[1]))
                    for ci_, (dy, g) in enumerate(cells):
                        msk = (dyn == dy) & (gam == g)
                        rng2 = np.random.default_rng([BASE_SEED, 3, hash_tag(tag), hash_tag(contrast), ri, ci_])
                        c_sd, ns = seed_boot(d[msk], sd[msk], rng2)
                        res["percell"].append(dict(set=tag, contrast=contrast, rule=rule, dyn=dy, gamma=g, n=int(msk.sum()),
                                                   mean=float(d[msk].mean()), ci_seed=c_sd,
                                                   zero_diff_seeds=int((d[msk] == 0).sum())))
        keys = sorted(set(kk) & set(kb))
        for ri, rule in enumerate(("point", "segment")):
            d = np.array([kk[k][ri] - kb[k][ri] for k in keys])
            sd = np.array([k[2] for k in keys])
            dyn = np.array([k[0] for k in keys])
            groups = [(dy, dyn == dy) for dy in S.DYNS if (dyn == dy).any()] + [("ALL", np.ones(len(keys), bool))]
            for gi, (name, msk) in enumerate(groups):
                rng1 = np.random.default_rng([BASE_SEED, 4, hash_tag(tag), ri, gi])
                rng2 = np.random.default_rng([BASE_SEED, 5, hash_tag(tag), ri, gi])
                c_sd, ns = seed_boot(d[msk], sd[msk], rng2)
                res["kmpl_delta_effect"].append(dict(set=tag, rule=rule, group=name, n=int(msk.sum()), mean=float(d[msk].mean()),
                                                     ci_episode=ep_boot(d[msk], rng1), ci_seed=c_sd))
    J = json.loads((ROOT / "11_validation/r16_equal_margin_summary_2026-11-21.json").read_text())
    res["manuscript_json_between_A_in_delta"] = [r for r in J["between"] if r["set"] == "A_in" and r["footing"] == "delta"]
    (OUT / ("r9_equal_margin_seedboot.json" if BASE_SEED == 20261122 else f"r9_equal_margin_seedboot_alt{BASE_SEED}.json")).write_text(json.dumps(res, indent=1), encoding="ascii")
    print("ok", len(res["pooled"]), len(res["percell"]))


def hash_tag(s):
    return sum(ord(c) * (i + 1) for i, c in enumerate(s)) % 100000


if __name__ == "__main__":
    main()
