import pytest

from micro_lora.configs import get_lora_config
from micro_lora.data import prepare_chat_dataset


def test_lora_config_targets_attention_and_mlp_projections():
    config = get_lora_config(r=8, alpha=16)

    assert config.r == 8
    assert config.lora_alpha == 16
    assert "q_proj" in config.target_modules
    assert "down_proj" in config.target_modules


@pytest.mark.parametrize("r,alpha", [(0, 16), (8, 0), (-1, 16)])
def test_lora_config_rejects_non_positive_parameters(r, alpha):
    with pytest.raises(ValueError):
        get_lora_config(r=r, alpha=alpha)


def test_prepare_chat_dataset_bounds_default_worker_count(monkeypatch):
    calls = {}

    class FakeDataset:
        def map(self, function, num_proc):
            calls["num_proc"] = num_proc
            return self

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize):
            assert tokenize is False
            return "formatted"

    monkeypatch.setattr(
        "micro_lora.data.load_dataset",
        lambda dataset_id, split: FakeDataset(),
    )
    result = prepare_chat_dataset("example", FakeTokenizer())

    assert result is not None
    assert 1 <= calls["num_proc"] <= 4
