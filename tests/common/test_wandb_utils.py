from lerobot.common.wandb_utils import expand_wandb_scalars, get_safe_wandb_artifact_name


def test_expand_wandb_scalars_scalar():
    assert expand_wandb_scalars("loss", 0.5) == [("loss", 0.5)]


def test_expand_wandb_scalars_numeric_list():
    assert expand_wandb_scalars("loss_per_dim", [0.1, 0.2, 0.3]) == [
        ("loss_per_dim/0", 0.1),
        ("loss_per_dim/1", 0.2),
        ("loss_per_dim/2", 0.3),
    ]


def test_expand_wandb_scalars_empty_list():
    assert expand_wandb_scalars("loss_per_dim", []) == []


def test_get_safe_wandb_artifact_name_strips_invalid_chars():
    name = "policy_pi05-seed_1000-dataset_['foo', 'bar']-002000"
    assert get_safe_wandb_artifact_name(name) == "policy_pi05-seed_1000-dataset_foo_bar_-002000"
