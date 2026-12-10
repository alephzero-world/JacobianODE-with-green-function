import importlib.util
from pathlib import Path


ROOT=Path(__file__).resolve().parents[4]
SPEC=importlib.util.spec_from_file_location("ecog_launcher",ROOT/"RUN_ECOG_JODE.py")
LAUNCHER=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAUNCHER)


def test_launcher_resolves_user_paths_before_changing_working_directory(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    args=LAUNCHER.resolve_path_arguments(["train","--config","settings.json","--output","results"])
    assert args[2]==str((tmp_path/"settings.json").resolve())
    assert args[4]==str((tmp_path/"results").resolve())
