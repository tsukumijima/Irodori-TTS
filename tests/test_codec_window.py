from itertools import pairwise

import pytest
import torch

from irodori_tts.codec import (
    DACVAE_WINDOW_MAX_FRAMES,
    DACVAE_WINDOW_MIN_FRAMES,
    DACVAE_WINDOW_OVERLAP_FRAMES,
    DacvaeWindow,
    decode_latent_windowed,
    plan_dacvae_windows,
    warm_up_latent_decoder,
)


HOP_LENGTH = 3


class _NeighborhoodDecoder:
    """
    前後 `radius` フレームの潜在表現を足し合わせて波形を作るテスト用の復号器。
    各フレームの出力が窓の外側にも依存するため、重複区間を除く位置のずれを検出できる。
    """

    def __init__(self, radius: int, *, min_frames: int = 1, max_frames: int | None = None) -> None:
        """
        受容野の半径と、受け付ける入力フレーム数の範囲を保持する。

        Args:
            radius (int): 和を取る前後のフレーム数
            min_frames (int): 受け付ける最小の入力フレーム数
            max_frames (int | None): 受け付ける最大の入力フレーム数 (None なら上限なし)
        """

        self.radius = radius
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.calls: list[tuple[int, ...]] = []

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """
        潜在の第1チャンネルを近傍で足し合わせ、1フレームを `HOP_LENGTH` サンプルへ広げる。

        Args:
            latent (torch.Tensor): 潜在 (B, T, D)

        Returns:
            torch.Tensor: 波形 (B, 1, T * HOP_LENGTH)
        """

        self.calls.append(tuple(latent.shape))
        frames = latent.shape[1]
        assert frames >= self.min_frames
        assert self.max_frames is None or frames <= self.max_frames
        values = latent[:, :, 0]
        padded = torch.nn.functional.pad(values, (self.radius, self.radius))
        summed = sum(padded[:, offset : offset + frames] for offset in range(2 * self.radius + 1))
        assert isinstance(summed, torch.Tensor)
        return summed.repeat_interleave(HOP_LENGTH, dim=1)[:, None]


@pytest.mark.parametrize("total_frames", [1, 31, 32, 320, 321, 600, 1000, 1337])
def test_windows_cover_every_frame_once_within_the_decoder_limits(total_frames: int) -> None:
    """
    各窓の入力が復号器の制約を満たし、全フレームが1回ずつ出力されることを検証する。
    t_max フレーム以下なら分割せず、分割するときは窓の前後に重複区間を設ける。

    Args:
        total_frames (int): 潜在のフレーム数
    """

    windows = plan_dacvae_windows(total_frames)
    assert windows[0].output_start == 0
    assert windows[-1].output_end == total_frames
    for previous, current in pairwise(windows):
        assert previous.output_end == current.output_start
    if total_frames <= DACVAE_WINDOW_MAX_FRAMES:
        assert windows == [DacvaeWindow(0, total_frames, 0, total_frames)]
        return
    for window in windows:
        assert DACVAE_WINDOW_MIN_FRAMES <= window.input_end - window.input_start
        assert window.input_end - window.input_start <= DACVAE_WINDOW_MAX_FRAMES
        assert window.input_start <= max(0, window.output_start - DACVAE_WINDOW_OVERLAP_FRAMES)
        assert window.input_end >= min(
            total_frames, window.output_end + DACVAE_WINDOW_OVERLAP_FRAMES
        )


def test_last_window_borrows_decoded_context_to_reach_the_minimum() -> None:
    """
    最後の窓が短い場合に、直前のフレームを含めて入力の下限を確保できることを検証する。
    """

    windows = plan_dacvae_windows(321, t_max=320, overlap=8, t_min=32)
    assert windows == [DacvaeWindow(0, 312, 0, 304), DacvaeWindow(289, 321, 304, 321)]
    with pytest.raises(ValueError, match="Invalid DACVAE window settings"):
        plan_dacvae_windows(100, t_max=16, overlap=8, t_min=4)
    with pytest.raises(ValueError, match="total_frames must be positive"):
        plan_dacvae_windows(0)


@pytest.mark.parametrize("total_frames", [33, 320, 321, 700, 1000])
def test_windowed_decoding_matches_decoding_the_whole_latent(total_frames: int) -> None:
    """
    重複区間が復号器の受容野を覆う場合に、一括復号と分割復号の出力が完全に一致することを検証する。

    Args:
        total_frames (int): 潜在のフレーム数
    """

    latent = torch.randn(total_frames, 4)
    decoder = _NeighborhoodDecoder(
        DACVAE_WINDOW_OVERLAP_FRAMES,
        min_frames=DACVAE_WINDOW_MIN_FRAMES,
        max_frames=DACVAE_WINDOW_MAX_FRAMES,
    )
    windowed = decode_latent_windowed(decoder, latent, hop_length=HOP_LENGTH)
    whole = _NeighborhoodDecoder(DACVAE_WINDOW_OVERLAP_FRAMES).decode_latent(latent[None])[0, 0]
    assert windowed.dtype.name == "float32"
    assert windowed.shape == (total_frames * HOP_LENGTH,)
    assert torch.equal(torch.from_numpy(windowed), whole)
    assert len(decoder.calls) == len(plan_dacvae_windows(total_frames))


def test_short_latent_is_decoded_directly_at_its_own_length() -> None:
    """
    下限に満たない潜在が窓へ分けられず、実際の長さのまま1回で復号されることを検証する。
    """

    latent = torch.randn(10, 4)
    decoder = _NeighborhoodDecoder(1)
    decoded = decode_latent_windowed(decoder, latent, hop_length=HOP_LENGTH)
    assert decoder.calls == [(1, 10, 4)]
    assert torch.equal(torch.from_numpy(decoded), decoder.decode_latent(latent[None])[0, 0])


def test_decoded_waveform_shorter_than_its_frames_is_rejected() -> None:
    """
    復号器が必要なサンプル数に満たない波形を返すと例外が発生することを検証する。
    """

    class _ShortDecoder:
        """1フレームあたり1サンプルしか返さない復号器。"""

        def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
            """
            フレーム数と同じサンプル数の波形を返す。

            Args:
                latent (torch.Tensor): 潜在 (B, T, D)

            Returns:
                torch.Tensor: 波形 (B, 1, T)
            """

            return latent[:, :, :1].transpose(1, 2)

    for frames in (10, 400):
        with pytest.raises(ValueError, match="shorter than"):
            decode_latent_windowed(_ShortDecoder(), torch.randn(frames, 4), hop_length=HOP_LENGTH)
    with pytest.raises(ValueError, match="one latent sequence"):
        decode_latent_windowed(_ShortDecoder(), torch.randn(1, 10, 4), hop_length=HOP_LENGTH)


def test_warm_up_decodes_one_window_of_the_maximum_length() -> None:
    """
    ウォームアップが窓の最大長の潜在を、指定のデバイスとデータ型で1回だけ復号することを検証する。
    """

    seen: list[torch.Tensor] = []

    class _RecordingDecoder(_NeighborhoodDecoder):
        """入力の潜在を記録する復号器。"""

        def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
            """
            入力を記録してから復号する。

            Args:
                latent (torch.Tensor): 潜在 (B, T, D)

            Returns:
                torch.Tensor: 波形 (B, 1, T * HOP_LENGTH)
            """

            seen.append(latent)
            return super().decode_latent(latent.float())

    warm_up_latent_decoder(
        _RecordingDecoder(1),
        latent_dim=6,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        hop_length=HOP_LENGTH,
    )
    assert len(seen) == 1
    assert seen[0].shape == (1, DACVAE_WINDOW_MAX_FRAMES, 6)
    assert seen[0].dtype == torch.bfloat16
    assert not bool(seen[0].any())


def test_plan_dacvae_windows_extends_right_when_fixed_length_hits_left_boundary() -> None:
    """
    固定長 (t_min == t_max) で先頭窓が左端 0 に張り付いた場合も、右へ広げて下限を満たすことを検証する。
    """

    windows = plan_dacvae_windows(321, t_max=320, overlap=8, t_min=320)
    assert len(windows) == 2
    assert windows[0] == DacvaeWindow(input_start=0, input_end=320, output_start=0, output_end=304)
    assert windows[1] == DacvaeWindow(
        input_start=1, input_end=321, output_start=304, output_end=321
    )
    for window in windows:
        assert window.input_end - window.input_start == 320


def test_decode_latent_windowed_rejects_non_positive_hop_length() -> None:
    """
    0 や負の hop_length を空配列や誤った長さの波形にせず ValueError で拒否することを検証する。
    """

    latent = torch.zeros((32, 4), dtype=torch.float32)
    for bad_hop in (0, -1, True):
        with pytest.raises(ValueError, match="hop_length"):
            decode_latent_windowed(_NeighborhoodDecoder(1), latent, hop_length=bad_hop)
