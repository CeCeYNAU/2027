"""Build a relocatable, leakage-checked data subset without writing into the original tree."""

from __future__ import annotations

import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fungi.data.assignment import verify_holds, write_review
from fungi.data.grouping import (
    FOREST,
    PILOT_IDS,
    binomial,
    eligible,
    make_split,
    sources,
    summarize,
    validate,
)
from fungi.data.inspect_images import inspect
from fungi.data.near import scan
from fungi.io import ROOT, check, digest, file_index, lines, read, save, savecsv, sha256, under


def _source_quality(spec, groups, excluded, overrides):
    names, sides, cautions = defaultdict(set), defaultdict(set), set()
    confirmed = overrides.get("confirmed", {})
    for key, reason in confirmed.items():
        check(
            int(key) in spec and isinstance(reason, str) and len(reason.strip()) >= 4,
            "复核说明需给出标本号和依据",
        )
    for sid, row in spec.items():
        g = groups[sid]
        name = row["scientific"].strip()
        if name:
            names[g].add(name)
            sides[g].add(row["split"])
        if row["dna"].get("consistent") is False and str(sid) not in confirmed:
            cautions.add(g)
    ambiguous = {g for g in set(groups.values()) if len(names[g]) > 1 or len(sides[g]) > 1}
    return ambiguous | {groups[x] for x in excluded}, cautions


def _source_entry(sid, spec, groups, quarantine, concern):
    r = spec[sid]
    g = groups[sid]
    name = r["scientific"].strip()
    if g in quarantine:
        rule = "conflict_or_excluded"
    elif not binomial(name) or r["split"] == "excluded":
        rule = "not_verified_binomial"
    elif not r["photos"]:
        rule = "no_real_photo"
    elif g in concern:
        rule = "review_label"
    else:
        rule = "candidate"
    return dict(
        specimen=sid,
        group=g,
        scientific=name,
        name_cn=r["name_cn"],
        split=r["split"],
        habitat=r["habitat"],
        n_photos=len(r["photos"]),
        name_consistent=r["dna"].get("consistent"),
        old_match_name=r["dna"].get("top_species"),
        reason=rule,
    )


def _row(im, sp, group, side):
    return dict(
        id=im["unit_id"],
        path=f"media/{im['sha256'][:2]}/{im['sha256']}{Path(im['path']).suffix.lower()}",
        specimen=sp["specimen_id"],
        group=group,
        kind=im["kind"],
        label=sp["scientific"],
        side=side,
        sha256=im["sha256"],
        pixels=im["pixels"],
        width=im["width"],
        height=im["height"],
    )


def _class_info(rows, spec, groups, concern):
    info = []
    for label in sorted(set(r["label"] for r in rows)):
        chosen = [r for r in rows if r["label"] == label]
        ids = sorted(set(r["specimen"] for r in chosen))
        records = [spec[k] for k in ids]
        zh = sorted({r["name_cn"] for r in records if r["name_cn"]})
        n = len({groups[x] for x in ids})
        info.append(
            dict(
                scientific=label,
                name_cn=" / ".join(zh),
                groups=n,
                specimens=len(ids),
                photos=len(chosen),
                flagged=sum(r["dna"].get("consistent") is False for r in records),
                missing_match=sum(r["dna"].get("consistent") is None for r in records),
                needs_review=any(groups[x] in concern for x in ids),
                to_two=max(0, 2 - n),
                to_three=max(0, 3 - n),
                to_five=max(0, 5 - n),
                specimen_ids=" ".join(map(str, ids)),
            )
        )
    return info


def prepare(data_root, out, audit, seed=20261227, fresh=False, review=None):
    root, out, audit = map(lambda p: Path(p).resolve(), (data_root, out, audit))
    check(not out.is_relative_to(root) and not audit.is_relative_to(root), "输出目录需与原数据隔离")
    check(not audit.is_relative_to(out) and not out.is_relative_to(audit), "训练包与审计目录不能嵌套")
    overrides = read(review) if review else {}
    images, summary = inspect(root, audit, fresh=fresh)
    records = lines(root / "splits/specimens_split.jsonl")
    spec = {r["specimen_id"]: r for r in records}
    raw = lines(root / "raw/photos/index.jsonl")
    photos = [r for r in images if r["kind"] == "photo"]
    renders = [r for r in images if r["kind"] == "render"]
    units = lines(root / "processed/index/image_units.jsonl")
    dataset = lines(root / "processed/specimens.jsonl")
    check(
        {r["specimen_id"]: r for r in dataset}
        == {k: {a: b for a, b in v.items() if a != "split"} for k, v in spec.items()},
        "旧标本划分与清洗表不一致，拒绝混用版本",
    )
    listed = {pid: s["specimen_id"] for s in records for pid in s["photos"]}
    check(
        listed == {p["unit_id"].removeprefix("photo_"): p["specimen_id"] for p in photos},
        "照片与标本关联不一致",
    )
    groups, evidence = sources(records, raw, images, overrides.get("links", ()))
    quarantine, concern = _source_quality(spec, groups, overrides.get("exclude", []), overrides)
    catalog = [_source_entry(sid, spec, groups, quarantine, concern) for sid in sorted(spec)]
    savecsv(audit / "specimens.csv", catalog)
    savecsv(audit / "group_links.csv", evidence)
    savecsv(audit / "quarantine.csv", [r for r in catalog if r["group"] in quarantine])
    savecsv(
        audit / "label_review.csv",
        [r for r in catalog if r["n_photos"] and r["reason"] not in ("candidate", "no_real_photo")],
    )
    features = np.load(root / "processed/index/image_emb.npy", allow_pickle=False)
    pairs, sim = scan(photos, groups, spec, units, features, audit)
    decisions = overrides.get("photo_holds", read(ROOT / "assets/photo_holds.json"))
    holds = verify_holds(photos, decisions)
    assignment_flags = write_review(root, audit, photos, sim, groups, spec, holds)
    vec_pos = {r["unit_id"]: i for i, r in enumerate(units)}
    photo_pos = {r["unit_id"]: i for i, r in enumerate(photos)}
    render_counts = Counter(r["pixels"] for r in renders)
    render_risk = [
        dict(
            specimen=r["specimen_id"],
            path=r["path"],
            contrast=r["contrast"],
            identical_pixels=render_counts[r["pixels"]],
        )
        for r in renders
        if render_counts[r["pixels"]] > 1 or r["contrast"] < 5
    ]
    savecsv(audit / "render_review.csv", render_risk)
    usable = {r["specimen"] for r in catalog if r["reason"] in ("candidate", "review_label")}
    real = [
        _row(u, spec[u["specimen_id"]], groups[u["specimen_id"]], spec[u["specimen_id"]]["split"])
        for u in photos
        if u["specimen_id"] in usable
    ]
    train = [r for r in real if r["side"] == "train" and r["id"] not in holds]
    forest = [r for r in train if spec[r["specimen"]]["habitat"] == FOREST]
    savecsv(audit / "forest_inventory.csv", _class_info(forest, spec, groups, concern))
    blocked = {groups[k] for k in PILOT_IDS}
    pilot = []
    for sid in PILOT_IDS:
        choices = sorted(
            [r for r in train if r["specimen"] == sid], key=lambda r: digest([seed, r["id"]])
        )
        check(len(choices) >= 6 and groups[sid] not in concern, f"调试标本 {sid} 不可用")
        pilot.extend(
            dict(r, side="smoke", use="fit" if j < 4 else "check") for j, r in enumerate(choices[:6])
        )
    pilot_labels = sorted(set(r["label"] for r in pilot))
    check(len(pilot_labels) == len(PILOT_IDS), "调试类别重复")
    stats, copy = {}, {}
    path_lookup = {r["unit_id"]: r["path"] for r in images}
    save(
        out / "smoke.json",
        dict(
            rows=pilot,
            labels=pilot_labels,
            chinese={r["scientific"]: r["name_cn"] for r in _class_info(pilot, spec, groups, concern)},
        ),
    )
    for profile in ("strict", "forest", "mixed"):
        selected = [
            r
            for r in real
            if (profile == "mixed" or spec[r["specimen"]]["habitat"] == FOREST)
            and (profile != "strict" or r["group"] not in concern)
            and r["label"] not in pilot_labels
            and r["group"] not in blocked
        ]
        # Freeze the original side assignments before applying single-photo holds.
        # Full specimen exclusions and grouping changes are handled upstream.
        original_candidates = eligible([r for r in selected if r["side"] == "train"])
        split = make_split(original_candidates, seed)
        candidates = [r for r in original_candidates if r["id"] not in holds]
        check(
            {r["specimen"] for r in original_candidates} == {r["specimen"] for r in candidates},
            "单图隔离会使整个标本失去实拍，请改用标本级 exclude 并重新划分",
        )
        unknown = [
            dict(r, side="unknown_" + r["side"])
            for r in selected
            if r["side"] in ("val", "test") and r["id"] not in holds
        ]
        classes = _class_info(candidates, spec, groups, concern)
        labels = [r["scientific"] for r in classes]
        check(len(labels) >= 2, f"{profile} 没有足够类别")
        savecsv(audit / f"{profile}_classes.csv", classes)
        known = [dict(r, side=split[r["group"]]) for r in candidates]
        specimen_ids = {r["specimen"] for r in known}
        extra = [
            _row(u, spec[u["specimen_id"]], groups[u["specimen_id"]], split[groups[u["specimen_id"]]])
            for u in renders
            if u["specimen_id"] in specimen_ids
            and u["contrast"] >= 5
            and render_counts[u["pixels"]] == 1
        ]
        part = known + unknown + extra
        check(not any(r["id"] in holds for r in part + pilot), "隔离实拍进入了导出清单")
        integrity = validate(part + pilot, labels)
        use = [r for r in part if r["kind"] == "photo"]
        sp_by_path = {path_lookup[r["id"]]: r["side"] for r in use}
        screened = [
            r
            for r in pairs
            if r["file_a"] in sp_by_path
            and r["file_b"] in sp_by_path
            and sp_by_path[r["file_a"]] != sp_by_path[r["file_b"]]
        ]
        savecsv(
            audit / f"{profile}_cross_side_review.csv", screened, list(pairs[0]) if pairs else ["flag"]
        )
        photo_idx = [photo_pos[r["id"]] for r in known]
        matrix = sim[np.ix_(photo_idx, photo_idx)]
        kspec = np.array([r["specimen"] for r in known])
        kgrp = np.array([r["group"] for r in known])
        matrix[kspec[:, None] == kspec[None, :]] = -np.inf
        same = int(np.sum(kgrp[matrix.argmax(axis=1)] == kgrp))
        stats[profile] = dict(
            known=summarize(known),
            render=len(extra),
            same_source_neighbor=same,
            cross_side_review=len(screened),
            flagged_classes=sum(x["needs_review"] for x in classes),
            groupwise={
                side: summarize([r for r in use if r["side"] == side])
                for side in ("A", "B", "unknown_val", "unknown_test")
            },
            integrity=integrity,
        )
        meta = dict(
            profile=profile,
            labels=labels,
            classes=classes,
            seed=seed,
            chinese={r["scientific"]: r["name_cn"] for r in classes},
            stats=stats[profile],
            rows=part,
            manifest_id=digest(part),
        )
        save(out / f"{profile}.json", meta)
        savecsv(
            audit / f"{profile}_manifest.csv",
            [dict(row, original=path_lookup[row["id"]]) for row in part],
        )
        for r in part + pilot:
            copy[r["id"]] = r
    print(f"Export {len(copy)} checked files", flush=True)
    for key, r in copy.items():
        dst = under(out, r["path"])
        if not dst.is_file() or sha256(dst) != r["sha256"]:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(under(root, path_lookup[key]), dst)
        check(sha256(dst) == r["sha256"], f"导出校验失败 {key}")
    vector_ids = sorted(copy)
    save(out / "feature_ids.json", vector_ids)
    np.save(out / "bioclip.npy", features[[vec_pos[k] for k in vector_ids]], allow_pickle=False)
    source_files = [
        "processed/index/image_emb.npy",
        "processed/index/image_units.jsonl",
        "processed/photos.jsonl",
        "processed/species.jsonl",
        "processed/specimens.jsonl",
        "splits/specimens_split.jsonl",
        "raw/photos/index.jsonl",
    ]
    save(
        out / "sources.json",
        dict(
            source="本地真菌王国数据快照",
            hashes=file_index(root, source_files),
            model=read(root / "processed/index/image_index_meta.json")["model"],
            seed=seed,
            review=overrides,
            photo_holds=decisions,
        ),
    )
    hashes = {r["path"]: r["sha256"] for r in copy.values()}
    hashes.update(
        {
            p.name: sha256(p)
            for p in out.iterdir()
            if p.is_file()
            and p.name
            in {
                "sources.json",
                "bioclip.npy",
                "feature_ids.json",
                "strict.json",
                "forest.json",
                "mixed.json",
                "smoke.json",
            }
        }
    )
    save(out / "SHA256SUMS.json", hashes)
    old = lines(root / "processed/retrieval_topk.jsonl")
    split_of = {r["species_id"]: r["split"] for r in records}
    legacy = [r for r in old if r["split"] == "train"]
    leak = sum(
        any(split_of.get(u["species_id"]) in {"val", "test"} for u in r["retrieved"][:10])
        for r in legacy
    )
    corners = Counter(
        "dark" if r["corner_luma"] <= 35 else "light" if r["corner_luma"] >= 215 else "mid"
        for r in photos
    )
    report = dict(
        images=summary,
        raw_references=len(raw),
        raw_unique_sha1=len({r["sha1"] for r in raw}),
        specimens=len(spec),
        with_photos=sum(bool(r["photos"]) for r in records),
        species_records=len(lines(root / "processed/species.jsonl")),
        species_with_text=sum(
            bool(x.get("morphology")) for x in lines(root / "processed/species.jsonl")
        ),
        legacy_train=len(legacy),
        legacy_contaminated=leak,
        flagged_existing=sum(r["dna"].get("consistent") is False for r in records),
        flagged_with_photos=sum(
            bool(r["photos"]) and r["dna"].get("consistent") is False for r in records
        ),
        group_conflicts=len(quarantine),
        assignment_review=assignment_flags,
        isolated_photos=len(holds),
        filtered_reasons=Counter(r["reason"] for r in catalog),
        pairs=len(pairs),
        strong_pairs=sum(r["flag"] == "strong" for r in pairs),
        render_review=len(render_risk),
        corner_bins=corners,
        pilot=summarize(pilot),
        forest_inventory=summarize(forest),
        profiles=stats,
        package_files=len(hashes),
        snapshot=digest(hashes),
    )
    save(audit / "audit_summary.json", report)
    from fungi.data.catalog import catalog as make_catalog
    from fungi.data.review import make_page

    make_page(audit, out)
    make_page(audit, out, root)
    make_catalog(audit, out)
    print("Prepared", {k: v["known"] for k, v in stats.items()}, flush=True)
    return report
