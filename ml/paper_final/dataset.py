"""§1: sample, label distributions and source identity (Table 1, its supplement, Figure 1, groups).

Everything here reads archived labels (manifests) and recorded source metadata; nothing is fitted.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from ml import multitask as mt

SPLITS = ("train", "val", "test")
PARTS = ("v2", "ext62", "small28")
EXPECTED = dict(train=(154, 13090), val=(33, 2805), test=(33, 2805))
CASES_PER_TEMPLATE = 1 + 12 * 7          # one control + 12 recipes x 7 nonempty masks
TINY = 1e-6                              # negatives in (-1e-6, 0) are reported separately as "tiny"
ROW = re.compile(r"^(?P<tag>[^/]+)/(?P<sid>.+):(?:r(?P<r>\d+):m(?P<m>\d+)|control):slot(?P<slot>\d+)$")
MASK_LABELS = mt.MASK_LABELS


def parse_row(row_id):
    """(tag, source, recipe or None, mask, slot) of a part-qualified row ID."""
    m = ROW.match(str(row_id))
    if not m:
        raise ValueError(f"unexpected row ID {row_id!r}")
    recipe = None if m["r"] is None else int(m["r"])
    return m["tag"], m["sid"], recipe, 0 if recipe is None else int(m["m"]), int(m["slot"])


def join(data, ids):
    """Indices of `ids` in data's part-qualified row IDs; raises on duplicate or missing rows (any order)."""
    rows = np.asarray(data["row_ids"]).astype(str)
    if len(set(rows)) != len(rows):
        dup = [r for r, c in Counter(rows).items() if c > 1]
        raise ValueError(f"{len(dup)} duplicate row IDs, e.g. {dup[:3]}")
    index = {r: i for i, r in enumerate(rows)}
    missing = [r for r in map(str, ids) if r not in index]
    if missing:
        raise ValueError(f"{len(missing)} row IDs not found, e.g. {missing[:3]}")
    out = np.asarray([index[r] for r in map(str, ids)], int)
    if len(set(out)) != len(out):
        raise ValueError("the requested row IDs repeat")
    return out


def check_split(data, split, expected=EXPECTED):
    """Structure and label checks of one split; returns a JSON-ready record and raises on any failure."""
    problems = []
    rows = np.asarray(data["row_ids"]).astype(str)
    parsed = [parse_row(r) for r in rows]
    tags = np.asarray(data["part"]).astype(str)
    if any(p[0] != t for p, t in zip(parsed, tags)):
        problems.append("row-ID part prefix differs from the part column")
    unknown = sorted(set(tags) - set(PARTS))
    if unknown:
        problems.append(f"unknown parts {unknown}")
    if len(set(rows)) != len(rows):
        problems.append("duplicate row IDs")
    mask = np.asarray(data["mask"]).astype(int)
    b = np.asarray(data["b"]).astype(int)
    if any(p[3] != m for p, m in zip(parsed, mask)):
        problems.append("row-ID mask differs from the mask column")
    if not np.array_equal(b, (mask[:, None] >> np.arange(3)) & 1):
        problems.append("presence labels b differ from the mask bits")
    templates = Counter((p[0], p[1], p[4]) for p in parsed)
    bad = {k: v for k, v in templates.items() if v != CASES_PER_TEMPLATE}
    if bad:
        problems.append(f"{len(bad)} templates without {CASES_PER_TEMPLATE} cases, e.g. {list(bad.items())[:3]}")
    combos = Counter((p[0], p[1], p[4], p[2], p[3]) for p in parsed)
    if any(v != 1 for v in combos.values()):
        problems.append("a (template, recipe, mask) combination repeats")
    links = removal_links(data, parsed)
    problems += links.pop("problems")
    finite = {k: int((~np.isfinite(np.asarray(data[k], float))).sum()) for k in ("eC", "eD", "d", "p")}
    n_templates, n_cases = len(templates), len(rows)
    if expected and expected.get(split) and (n_templates, n_cases) != tuple(expected[split]):
        problems.append(f"expected {expected[split]} templates/cases, found {(n_templates, n_cases)}")
    if problems:
        raise ValueError(f"{split}: " + "; ".join(problems))
    return dict(split=split, templates=n_templates, cases=n_cases, nonfinite=finite, **links)


def removal_links(data, parsed=None):
    """Verify d_k = eC(case) − eC(removal of k) for every active k (removal = same template, slot and recipe with
    mask m & ~(1<<k), or the shared control when that is 0), and d_k = p_k = 0 for absent k."""
    rows = np.asarray(data["row_ids"]).astype(str)
    parsed = parsed or [parse_row(r) for r in rows]
    eC, d, p = np.asarray(data["eC"], float), np.asarray(data["d"], float), np.asarray(data["p"], float)
    b = np.asarray(data["b"]).astype(bool)
    index = {(t, s, slot, r, m): i for i, (t, s, r, m, slot) in enumerate(parsed)}
    problems, checked, worst = [], 0, 0.
    for i, (t, s, r, m, slot) in enumerate(parsed):
        for k in range(3):
            if not b[i, k]:
                if d[i, k] != 0 or p[i, k] != 0:
                    problems.append(f"{rows[i]}: absent type {k} has d={d[i, k]}, p={p[i, k]}")
                continue
            rest = m & ~(1 << k)
            j = index.get((t, s, slot, None if rest == 0 else r, rest))
            if j is None:
                problems.append(f"{rows[i]}: removal of type {k} is missing")
                continue
            err = abs(d[i, k] - (eC[i] - eC[j]))
            worst = max(worst, err)
            checked += 1
            if not err <= 1e-9 * max(1., abs(eC[i])):
                problems.append(f"{rows[i]}: d_{k} {d[i, k]} != eC − eC(removal) {eC[i] - eC[j]}")
    return dict(problems=problems[:20] + ([f"... {len(problems) - 20} more"] if len(problems) > 20 else []),
                removal_links=checked, max_link_error=worst)


# ---------------------------------------------------------------- Table 1 and supplement

def table1(data_by_split):
    """Rows (split, collection, templates, cases, controls, cases per mask 1..7, cases per recipe-mask combination)."""
    out = []
    for split, data in data_by_split.items():
        tags = np.asarray(data["part"]).astype(str)
        for tag in [*PARTS, "all"]:
            sel = np.ones(len(tags), bool) if tag == "all" else tags == tag
            if not sel.any():
                continue
            parsed = [parse_row(r) for r in np.asarray(data["row_ids"]).astype(str)[sel]]
            masks = Counter(p[3] for p in parsed)
            combos = Counter((p[2], p[3]) for p in parsed if p[2] is not None)
            out.append(dict(split=split, collection=tag, templates=len({(p[0], p[1], p[4]) for p in parsed}),
                            cases=int(sel.sum()), controls=masks.get(0, 0),
                            **{f"mask_{MASK_LABELS[m]}": masks.get(m, 0) for m in range(1, 8)},
                            recipes=len({p[2] for p in parsed if p[2] is not None}),
                            per_combination=sorted(set(combos.values())) if combos else []))
    return out


def _stats(x):
    x = np.asarray(x, float)
    ok = x[np.isfinite(x)]
    q = np.percentile(ok, [5, 25, 50, 75, 95]) if ok.size else [None] * 5
    return dict(n=int(x.size), nonfinite=int(x.size - ok.size), p05=_f(q[0]), q1=_f(q[1]), median=_f(q[2]),
                q3=_f(q[3]), p95=_f(q[4]))


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


def supplement(data_by_split):
    """Per split and mask: rows, sources, quantiles of eC, eD and active signed damages, negative counts."""
    out = []
    for split, data in data_by_split.items():
        mask = np.asarray(data["mask"]).astype(int)
        b = np.asarray(data["b"]).astype(bool)
        for m in [*range(8), "all"]:
            sel = np.ones(len(mask), bool) if m == "all" else mask == m
            if not sel.any():
                continue
            row = dict(split=split, mask=m if m == "all" else MASK_LABELS[m], rows=int(sel.sum()),
                       sources=len(set(np.asarray(data["source_ids"]).astype(str)[sel])))
            for key in ("eC", "eD"):
                row.update({f"{key}_{k}": v for k, v in _stats(np.asarray(data[key])[sel]).items()})
            for k, kind in enumerate(mt.KINDS):
                act = sel & b[:, k]
                d = np.asarray(data["d"], float)[act, k]
                row.update({f"d_{kind}_{s}": v for s, v in _stats(d).items()})
                row[f"d_{kind}_negative"] = int((d <= -TINY).sum())
                row[f"d_{kind}_tiny_negative"] = int(((d > -TINY) & (d < 0)).sum())
                row[f"d_{kind}_active"] = int(act.sum())
            out.append(row)
    return out


def figure1(data_by_split, path_stem):
    """eC, eD and active signed damages by mask, one colour per split, zero line on the damage panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(train="#2a78d6", val="#eb6834", test="#1baf7a")
    panels = [("eC", None), ("eD", None)] + [("d", k) for k in range(3)]
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.4 * len(panels)), sharex=True)
    splits = list(data_by_split)
    width = .8 / len(splits)
    for ax, (key, k) in zip(axes, panels):
        for i, split in enumerate(splits):
            data = data_by_split[split]
            mask = np.asarray(data["mask"]).astype(int)
            values, pos = [], []
            for m in range(8):
                sel = mask == m
                if k is not None:
                    sel &= np.asarray(data["b"])[:, k].astype(bool)
                v = np.asarray(data[key], float)[sel] if k is None else np.asarray(data[key], float)[sel, k]
                v = v[np.isfinite(v)]
                if v.size:
                    values.append(v)
                    pos.append(m + (i - (len(splits) - 1) / 2) * width)
            if values:
                bp = ax.boxplot(values, positions=pos, widths=width * .9, whis=(5, 95), showfliers=False,
                                patch_artist=True, manage_ticks=False)
                for patch in bp["boxes"]:
                    patch.set(facecolor=colors.get(split, "#888"), alpha=.55)
                ax.plot([], [], color=colors.get(split, "#888"), lw=6, alpha=.55, label=split)
        if k is not None:
            ax.axhline(0, color="#24323a", lw=.8)
            ax.set_yscale("symlog", linthresh=1e-3)
        else:
            ax.set_yscale("log")
        ax.set_ylabel(f"ΔC {mt.KINDS[k]} (active)" if k is not None else key)
        ax.grid(color="#d9dee1", lw=.5, alpha=.7)
    axes[0].legend(frameon=False, ncol=len(splits))
    axes[-1].set_xticks(range(8), MASK_LABELS, rotation=20)
    axes[-1].set_xlabel("injected error combination (mask); boxes 25–75%, whiskers 5–95%")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- source identity and groups

def _norm(name):
    s = re.sub(r"[^0-9a-z+\-]", "", str(name).lower())
    return s[1:] if s.startswith("j") else s


def _sep_arcsec(a, b):
    ra1, de1, ra2, de2 = map(math.radians, (a["ra_deg"], a["dec_deg"], b["ra_deg"], b["dec_deg"]))
    c = math.sin(de1) * math.sin(de2) + math.cos(de1) * math.cos(de2) * math.cos(ra1 - ra2)
    return math.degrees(math.acos(max(-1., min(1., c)))) * 3600


def identity_groups(records, radius_arcsec=10.):
    """Union of sources sharing a field (normalized name or phase centre within radius), a parent execution ID, or
    an overlapping OBSERVATION time range of the same project. Returns (groups {id: label}, links [reasons])."""
    ids = [r["id"] for r in records]
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    links = []
    for x in range(len(records)):
        for y in range(x + 1, len(records)):
            a, b = records[x], records[y]
            why = []
            fa, fb = a.get("fields") or [], b.get("fields") or []
            if {_norm(f["name"]) for f in fa} & {_norm(f["name"]) for f in fb}:
                why.append("field name")
            close = [(f, g) for f in fa for g in fb if _sep_arcsec(f, g) <= radius_arcsec]
            if close:
                why.append(f"phase centre within {radius_arcsec:g}\" ({_sep_arcsec(*close[0]):.2f}\")")
            if a.get("execution_id") and a.get("execution_id") == b.get("execution_id"):
                why.append(f"execution {a['execution_id']}")
            for o in a.get("observations") or []:
                for q in b.get("observations") or []:
                    if (o["project"] and o["project"] == q["project"] and o["time_range_s"][0] <= q["time_range_s"][1]
                            and q["time_range_s"][0] <= o["time_range_s"][1]):
                        why.append(f"overlapping observation {o['project']}")
                        break
            if why:
                parent[find(a["id"])] = find(b["id"])
                links.append(dict(a=a["id"], b=b["id"], split_a=a["split"], split_b=b["split"],
                                  reasons=list(dict.fromkeys(why))))
    roots = {}
    groups = {i: roots.setdefault(find(i), f"G{len(roots):03d}") for i in ids}
    return groups, links


def audit(records, groups, links):
    """Measured repeats: cross-split links, repeated training objects (training groups of >1 source), unreadable."""
    split = {r["id"]: r["split"] for r in records}
    members = {}
    for i, g in groups.items():
        members.setdefault(g, []).append(i)
    cross = [l for l in links if l["split_a"] != l["split_b"]]
    repeated = {s: [sorted(m) for m in members.values() if len(m) > 1 and all(split[i] == s for i in m)]
                for s in SPLITS}
    return dict(sources=len(records), groups=len(members), cross_split_links=cross,
                repeated_groups=repeated,
                repeated_training_objects=len(repeated["train"]),
                repeated_training_sources=sum(len(m) for m in repeated["train"]),
                unreadable=[r["id"] for r in records if r.get("error")],
                without_execution_id=[r["id"] for r in records if not r.get("execution_id")])


def fold_difference(sources, groups, n_splits=3):
    """Folds of GroupKFold on source IDs (historical) vs verified groups: rows whose fold changes and repeated groups
    that the historical folds split."""
    from sklearn.model_selection import GroupKFold
    sources = np.asarray(sources).astype(str)
    g = np.asarray([groups.get(s, s) for s in sources])
    x = np.zeros((len(sources), 1))
    old = np.empty(len(sources), int)
    new = np.empty(len(sources), int)
    for f, (_, b) in enumerate(GroupKFold(n_splits).split(x, groups=sources)):
        old[b] = f
    for f, (_, b) in enumerate(GroupKFold(n_splits).split(x, groups=g)):
        new[b] = f
    split_groups = sorted({gg for gg in set(g) if len(set(old[g == gg])) > 1})
    if any(len(set(new[g == gg])) > 1 for gg in set(g)):
        raise AssertionError("a verified group is split across new folds")
    same = np.array_equal(sources_partition(sources), sources_partition(g))
    return dict(identical_partition=bool(same), historical_split_groups=split_groups, rows=len(sources),
                folds_identical=bool(np.array_equal(sources_partition(old), sources_partition(new))))


def sources_partition(labels):
    """Canonical partition (first-occurrence relabeling) for equality of groupings."""
    seen = {}
    return np.asarray([seen.setdefault(x, len(seen)) for x in labels])
