"""Rehearse an offline move to a different Windows path before building the 8B delivery."""

from __future__ import annotations

import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from fungi.data.dataset import load_set
from fungi.io import ROOT, check, digest, lines, read, save, sha256, verify_index
from fungi.models.download import manifest
from fungi.ops.archives import (
    APP,
    BASE,
    DATA,
    WINDOWS,
    base_files,
    code_files,
    data_files,
    identity,
    verify_zip,
    windows_files,
    write_index,
    write_zip,
)


def checked_run(folder):
    folder = Path(folder)
    summary = read(folder / "smoke_report.json")
    check(
        summary["size"] == 2 and summary["passed"] and len(summary["devices"]) == 1,
        "需要通过笔记本 2B 单卡测试",
    )
    result = summary["devices"][0]
    check(
        result["passed"] and result["overfit"] and result["final_fit"] >= 15 / 16,
        "未达到 16 张拟合标准，不能导出",
    )
    check(result["final_loss"] < result["initial_loss"], "调试集交叉熵没有下降")
    check(
        result["resume"]["restored_step"] == 5
        and result["optimizer_steps"] >= 7
        and result["verify"]["restored_step"] == result["optimizer_steps"],
        "缺少第 5 步恢复或第 7 步续训证据",
    )
    check(result["resume"]["same_top1"] and result["verify"]["same_top1"], "重载不一致")
    run = folder / f"gpu_{result['gpu']}"
    meta = read(run / "experiment.json")
    spec = load_set(ROOT / "artifacts/data", "smoke")
    check(
        meta["fold"] == "smoke"
        and meta["manifest_id"] == spec["manifest_id"]
        and meta["revision"] == manifest(2)["sha"],
        "模型修订号或调试数据已改变",
    )
    lay = read(run / "layers.json")
    check(
        lay["nf4_layers"] == 196
        and lay["lora_layers"] == 112
        and lay["vision_dtype"] == "torch.bfloat16",
        "2B 量化或注入层数错误",
    )
    for stage in ("start", "continue"):
        s = read(run / (stage + ".json"))
        check(s["frozen_probe_unchanged"] and min(s["delta"].values()) > 0, "训练权重未更新或冻结层异常")
    for num in {5, 7, result["optimizer_steps"]}:
        c = run / "checkpoints" / f"step_{num:06d}"
        verify_index(c)
        check(read(c / "state.json")["step"] == num, "检查点步号不合")
    return run, result


def clean_env(root):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith(("FUNGI_", "PYTHON", "VIRTUAL_ENV", "CONDA_", "PIP_"))
    }
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=str(root),
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PIP_NO_INDEX="1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        TOKENIZERS_PARALLELISM="false",
    )
    return env


def fingerprint():
    return digest(
        dict(
            code=identity(code_files()),
            data=sha256(ROOT / "artifacts/data/SHA256SUMS.json"),
            audit=sha256(ROOT / "artifacts/audit/audit_summary.json"),
            revision=manifest(2)["sha"],
        )
    )


def run_from_another_directory(test, packages, project, proof, smoke_path):
    """Run only the fresh Python and wheels from the new location, with no original model paths."""
    ps = shutil.which("powershell.exe")
    check(ps is not None, "移植演练需要 Windows PowerShell")
    outside = test / "外部 工作目录"
    outside.mkdir()
    env = clean_env(project)
    exe = project / ".venv/Scripts/python.exe"

    def execute(*parts):
        print("Rehearsal:", *parts, flush=True)
        subprocess.run([str(p) for p in parts], check=True, cwd=outside, env=env)

    execute(
        ps,
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "RemoteSigned",
        "-File",
        packages / "deploy.ps1",
        "-Destination",
        project.parent,
        "-Mode",
        "Laptop",
    )
    runtime_check = (
        "from pathlib import Path; import sys, fungi, torch, transformers, peft, bitsandbytes; "
        "root=Path(sys.argv[1]).resolve(); "
        "assert all(Path(m.__file__).resolve().is_relative_to(root) for m in (fungi,torch,transformers,peft,bitsandbytes)); "
        "assert Path(sys.prefix).resolve().is_relative_to(root) and Path(sys.base_prefix).resolve().is_relative_to(root); "
        "assert Path.cwd()!=root; print('Isolated imports verified',sys.executable)"
    )
    execute(exe, "-c", runtime_check, project)

    def cli(*args):
        execute(exe, "-u", "-m", "fungi", *args)

    dest = project / "runs/relocated"
    cfg = project / "configs/laptop_2b.yaml"
    pixels = read(smoke_path / "experiment.json")["protocol"]["pixels"]
    cli(
        "smoke",
        "--run",
        dest,
        "--config",
        cfg,
        "--steps",
        5,
        "--pixels",
        pixels,
        "--verify-resume",
        "--quick",
    )
    report = read(dest / "smoke_report.json")
    check(report["passed"] and report["devices"][0]["optimizer_steps"] == 7, "新目录续训验证失败")
    cli(
        "baseline",
        "--data-dir",
        project / "artifacts/data",
        "--profile",
        "strict",
        "--run",
        project / "runs/b0",
    )
    base = read(project / "runs/b0/nearest/results.json")
    known = read(project / "artifacts/reference/strict/nearest/results.json")
    check(
        base["group"]["confusion"] == known["group"]["confusion"]
        and base["photo"]["confusion"] == known["photo"]["confusion"],
        "移动后视觉基线不一致",
    )
    test_run = dest / "gpu_0"
    bundle = project / "runs/standalone"
    cli("export", "--model", test_run, "--out", bundle)
    sample = next(r for r in read(project / "artifacts/data/smoke.json")["rows"] if r["use"] == "fit")
    records = []
    for src, folder, role in (
        (test_run, bundle, "relocated"),
        (smoke_path, project / "examples/debug-2b", "original"),
    ):
        expected = next(x for x in lines(src / "continue_fit.jsonl") if x["id"] == sample["id"])
        labels = read(src / "experiment.json")["labels"]
        path = project / "runs" / (role + ".json")
        cli(
            "predict",
            "--config",
            cfg,
            "--model",
            folder,
            "--image",
            project / "artifacts/data" / sample["path"],
            "--out",
            path,
        )
        actual = read(path)
        prob = expected["probs"]
        diff = abs(float(actual["max_score"]) - max(prob))
        check(
            actual["status"] == "仅供调试"
            and actual["prediction"] is None
            and actual["top3"][0]["scientific"] == labels[prob.index(max(prob))]
            and diff < 0.005,
            "跨目录适配器单图推理不一致",
        )
        records.append(dict(adapter=role, step=actual["step"], same_top1=True, max_score_diff=diff))
    result = dict(
        passed=True,
        fingerprint=proof,
        offline=True,
        new_python=True,
        new_venv=True,
        unicode_path=True,
        external_cwd=True,
        last_step=report["devices"][0]["optimizer_steps"],
        smoke=report,
        doctor=read(dest / "doctor.json"),
        reference_baseline_reproduced=True,
        predictions=records,
    )
    save(test / "relocation.json", result)
    return result


def rehearse(smoke_root, test):
    from fungi.models.predict import export

    run, stats = checked_run(smoke_root)
    test = Path(test).resolve()
    packages = test / "离线 文件"
    project = test / "验收 终端" / "fungi-vlm"
    check(not test.exists(), f"演练目录已存在 {test}")
    test.mkdir(parents=True)
    proof = fingerprint()
    export(run, test / "demo")
    sources = base_files(2)
    sources.update({"examples/debug-2b/" + p.name: p for p in (test / "demo").iterdir()})
    info = {}
    for pack, content in [
        (APP, code_files()),
        (DATA, data_files()),
        (WINDOWS, windows_files()),
        (BASE.format(2), sources),
    ]:
        info[pack] = write_zip(packages / pack, content)
    write_index(packages, info, "laptop")
    save(test / "source.json", dict(smoke=stats, fingerprint=proof))
    result = run_from_another_directory(test, packages, project, proof, run)
    check(proof == fingerprint(), "演练期间项目发生变化，需要重新验证")
    print("Offline relocation passed", test, result["predictions"], flush=True)
    return test


def package(smoke_run, out, verify_relocation=False, rehearsal=None, only_rehearse=False):
    run, status = checked_run(smoke_run)
    out = Path(out).resolve()
    if verify_relocation:
        work = (
            Path(rehearsal)
            if rehearsal
            else ROOT / ".local" / datetime.now().strftime("L5-%Y%m%d-%H%M%S")
        )
        test = rehearse(smoke_run, work)
    else:
        check(
            rehearsal is not None, "需要 --verify-relocation 或 --rehearsal 指向当前版本的移植验收目录"
        )
        test = Path(rehearsal).resolve()
    proof = read(test / "relocation.json")
    check(proof["passed"] and proof["fingerprint"] == fingerprint(), "验收与当前版本不一致")
    check(read(test / "source.json")["smoke"] == status, "演练所用调试记录与当前记录不一致")
    if only_rehearse:
        return
    check(not out.exists() or not any(out.iterdir()), "请使用全新的交付目录，避免混用或覆盖")
    out.mkdir(parents=True, exist_ok=True)
    packs = test / "离线 文件"
    source = read(packs / "packages.json")["files"]
    mapping = base_files(8)
    from fungi.io import load_config
    from fungi.models.inspect_architecture import inspect

    cfg = load_config("configs/workstation_8b.yaml")
    cfg["model_path"] = str(ROOT / "models" / manifest(8)["id"].split("/")[-1])
    architecture = inspect(cfg, require_all=False)
    check(architecture["weights_complete"], "8B 分片内容未全部验证")
    meta = {}
    for name in (APP, DATA, WINDOWS):
        verify_zip(packs / name, source[name])
        shutil.copyfile(packs / name, out / name)
        verify_zip(out / name, source[name], contents=True)
        meta[name] = source[name]
    model = BASE.format(8)
    meta[model] = write_zip(out / model, mapping)
    verify_zip(out / model, meta[model], contents=True)
    write_index(out, meta, "workstation")
    save(
        out / "validation.json",
        dict(
            laptop=status,
            relocation=proof,
            architecture=architecture,
            data_snapshot=read(ROOT / "artifacts/audit/audit_summary.json")["snapshot"],
            model_revision=manifest(8)["sha"],
            workstation_tested=False,
        ),
    )
    shutil.copyfile(ROOT / "docs/工作站部署.md", out / "先读我.md")
    print("Verified workstation delivery", out, sum(x["bytes"] for x in meta.values()), flush=True)
