import sys

from scripts import download_model


def test_model_downloader_excludes_onnx_exports(tmp_path, monkeypatch):
    download_args = {}
    monkeypatch.setattr(sys, "argv", ["download_model.py", "--local-dir", str(tmp_path)])
    monkeypatch.setattr(
        download_model,
        "snapshot_download",
        lambda **kwargs: download_args.update(kwargs),
    )

    download_model.main()

    assert download_args["local_dir"] == str(tmp_path)
    assert "model.safetensors" in download_args["allow_patterns"]
    assert not any(pattern.endswith(".onnx") for pattern in download_args["allow_patterns"])
