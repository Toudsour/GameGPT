from pathlib import Path

import pytest

from gamegpt.cli import get_config
from gamegpt.envs import make
from gamegpt.envs.mario import STAGES, completed, stage_indices, start_cases
from gamegpt.transfer import aggregate


def test_destination_ids_and_extra_entrances():
    assert len(set(STAGES)) == 32
    assert stage_indices("1-2") == (0, 1, 1)
    assert stage_indices("1-3") == (0, 2, 3)
    assert stage_indices("3-3") == (2, 2, 2)
    assert stage_indices("7-4") == (6, 3, 4)
    with pytest.raises(ValueError):
        stage_indices("9-1")


def test_only_the_next_stage_or_final_ending_counts():
    for i, name in enumerate(STAGES):
        ram = bytearray(2048)
        start = stage_indices(name)[:2]
        ram[0x75F], ram[0x75C] = start
        assert not completed(start, ram)
        if i < 31:
            ram[0x75F], ram[0x75C] = stage_indices(STAGES[i + 1])[:2]
        else:
            ram[0x770] = 2
            assert not completed(start, ram)
            ram[0x772] = 4
        assert completed(start, ram)


def test_control_and_base_do_not_inflate_transfer_rate():
    control = dict(
        training_stage=True, attempts=128, wins=128, base_success=True, rate=1, failures={}
    )
    new = dict(
        training_stage=False,
        attempts=128,
        wins=1,
        base_success=True,
        rate=1 / 128,
        failures={"death": 127},
    )
    result = aggregate([control, new])
    assert result["attempts"] == 128 and result["wins"] == 1
    assert result["stages_cleared"] == 1 and result["stages_at_90"] == 0
    assert result["base_wins"] == 1 and result["failures"] == {"death": 127}
    assert aggregate([control])["rate"] is None


@pytest.mark.rom
def test_every_stage_starts_in_control_before_the_first_obstacle():
    config = get_config(Path("configs/mario.yaml"))["env"]
    if not Path(config["rom"]).is_file():
        pytest.skip("Requires the local NES ROM")
    for stage in STAGES:
        with make({**config, "stage": stage}) as game:
            for case in [*start_cases("base"), *start_cases("test")[-4:]]:
                obs, start = game.reset(options=case)
                assert game.observation_space.contains(obs)
                assert f"{start['world']}-{start['level']}" == stage
                assert start["progress"] < 150
                ram = game._ram()
                assert ram[14] == 8 and ram[0x75A] == 2
                _, _, ended, timeout, info = game.step(0)
                assert not (ended or timeout or info["success"])


def test_benchmark_tracks_base_separately_and_preserves_training_config(tmp_path, monkeypatch):
    import hashlib
    import json
    from types import SimpleNamespace

    from gamegpt import transfer

    path = tmp_path / "policy.pt"
    path.write_bytes(b"frozen")
    config = dict(name="other", stage="seen", max_steps=50, stall_steps=5)

    def load(_path, _device):
        return None, config.copy(), hashlib.sha256(path.read_bytes()).hexdigest()

    def cases(split):
        return [dict(profile=split)] * (2 if split == "test" else 1)

    def collect(model, env, starts, workers, device, *, sample_seed=None):
        assert env["stall_steps"] == 51
        assert workers == 2
        outcomes = []
        for i, start in enumerate(starts):
            win = env["stage"] == "seen" or start["profile"] == "base"
            outcomes.append(
                dict(
                    index=i,
                    start=start,
                    success=win,
                    progress=5,
                    initial_progress=0,
                    steps=1,
                    reason="success" if win else "timeout",
                )
            )
        return outcomes

    monkeypatch.setattr(transfer, "load_policy", load)
    monkeypatch.setattr(
        transfer,
        "adapter",
        lambda name: SimpleNamespace(STAGES=("seen", "new"), PROFILES=("test",), start_cases=cases),
    )
    monkeypatch.setattr(transfer, "run_trials", collect)
    transfer.benchmark(path, "cpu", 8, tmp_path / "out", no_stall=True)
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["finished"] and summary["stall_steps"] is None
    assert summary["unseen"]["attempts"] == 2 and summary["unseen"]["wins"] == 0
    assert summary["unseen"]["base_wins"] == 1 and config["stall_steps"] == 5
    with pytest.raises(FileExistsError):
        transfer.benchmark(path, "cpu", 8, tmp_path / "out")
