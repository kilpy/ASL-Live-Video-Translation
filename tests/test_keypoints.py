import numpy as np

from asl_translate.keypoints import cut, place


def clip(value: float, frames: int) -> np.ndarray:
    return np.full((frames, 67, 3), value, dtype=np.float16)


def test_clips_are_placed_on_the_video_timeline():
    grid, filled = place([(10.0, clip(1, 24)), (20.0, clip(2, 24))], fps=24)
    assert filled[240] and filled[263] and not filled[264]
    assert grid[240, 0, 0] == 1 and grid[480, 0, 0] == 2


def test_cut_uses_realigned_times_not_the_clip_start():
    grid, filled = place([(10.0, clip(1, 48)), (12.0, clip(2, 48))], fps=24)  # contiguous 10-14 s
    raw, coverage = cut(grid, filled, 11.5, 12.5, fps_in=24, fps_out=15)
    assert coverage == 1.0 and len(raw) == 15
    assert raw[0, 0, 0] == 1 and raw[-1, 0, 0] == 2  # spans both original clips


def test_gaps_lower_coverage_and_stay_nan():
    grid, filled = place([(10.0, clip(1, 24))], fps=24)  # 10-11 s only
    raw, coverage = cut(grid, filled, 10.5, 11.5, fps_in=24, fps_out=15)
    assert 0.4 < coverage < 0.6
    assert np.isnan(raw[-1]).all() and not np.isnan(raw[0]).any()
