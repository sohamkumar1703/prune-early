"""Tests on small synthetic videos, so they run anywhere in a few seconds."""
import json

import cv2
import numpy as np
import pytest

import prune_early
from prune_early import cli, frozen_judge


def write_video(path, dx, frames=30, fps=24, size=(160, 90)):
    """A white square that moves dx pixels per frame on a gray background."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for t in range(frames):
        frame = np.full((size[1], size[0], 3), 90, np.uint8)
        x = 10 + int(dx * t)
        cv2.rectangle(frame, (x, 30), (x + 20, 50), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def candidates(tmp_path):
    folder = tmp_path / "candidates"
    folder.mkdir()
    for i, dx in enumerate([3, 3, 3, 0, 2]):          # seed3 does not move
        write_video(folder / f"seed{i}.mp4", dx)
    write_video(folder / "seed10.mp4", 3)
    return folder


def test_matches_the_frozen_judge(candidates):
    paths = prune_early.find_videos(candidates)
    choice = prune_early.judge(paths, keep=2)
    assert np.allclose(choice.scores, frozen_judge.score(paths))
    assert choice.kept == [int(i) for i in frozen_judge.keep(paths, 2)]


def test_folder_pattern_and_list_agree(candidates):
    by_folder = prune_early.judge(candidates)
    by_pattern = prune_early.judge(str(candidates / "*.mp4"))
    by_list = prune_early.judge(by_folder.videos)
    assert by_folder.scores == by_pattern.scores == by_list.scores
    assert [p.name for p in by_folder.videos][-1] == "seed10.mp4"   # natural order


def test_still_candidate_is_stopped(candidates):
    choice = prune_early.judge(candidates, keep=3)
    assert candidates / "seed3.mp4" in choice.stop
    assert len(choice.finish) == 3 and choice.best == choice.finish[0]


def test_shortcuts(candidates):
    paths = prune_early.find_videos(candidates)
    assert prune_early.keep(paths, 2) == prune_early.judge(paths, keep=2).kept
    assert len(prune_early.score(paths)) == len(paths)


@pytest.mark.parametrize("bad", [0, 7, 1.5, True])
def test_bad_keep(candidates, bad):
    with pytest.raises(prune_early.PruneEarlyError, match="keep"):
        prune_early.judge(candidates, keep=bad)


def test_bad_inputs(tmp_path, candidates):
    with pytest.raises(prune_early.VideoError, match="not found"):
        prune_early.judge([tmp_path / "missing.mp4", tmp_path / "also.mp4"])
    with pytest.raises(prune_early.PruneEarlyError, match="at least two"):
        prune_early.judge([candidates / "seed0.mp4"])
    (tmp_path / "broken.mp4").write_bytes(b"not a video")
    with pytest.raises(prune_early.VideoError, match="cannot read"):
        prune_early.judge([candidates / "seed0.mp4", tmp_path / "broken.mp4"])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(prune_early.VideoError, match="no video files"):
        prune_early.judge(empty)


def test_cli_table_json_quiet(candidates, capsys):
    cli.main([str(candidates), "--keep", "2"])
    out = capsys.readouterr().out
    assert "finish" in out and "Finish 2 of 6" in out
    cli.main([str(candidates), "--json"])
    data = json.loads(capsys.readouterr().out)
    assert len(data["finish"]) == 1 and len(data["candidates"]) == 6
    cli.main([str(candidates), "-k", "2", "-q"])
    assert len(capsys.readouterr().out.split()) == 2


def test_cli_error_is_friendly(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main([str(tmp_path / "nope.mp4"), str(tmp_path / "nope2.mp4")])
    assert stop.value.code == 2
    assert "video not found" in capsys.readouterr().err
