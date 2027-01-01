from src.config_loader import load_config


def test_config_loads():
    cfg = load_config()
    assert cfg.synthetic_data.scale_factor >= 1
    assert cfg.quality_gate.max_regression >= 0
