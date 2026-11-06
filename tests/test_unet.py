import torch

from celebaflow.unet import UNet, load_ema


def test_unet_shape_and_label_init():
    m = UNet(n_labels=2, ch=32).eval()
    x, t = torch.randn(2, 3, 64, 64), torch.rand(2)
    out0 = m(x, t, torch.zeros(2, 2))
    out1 = m(x, t, torch.ones(2, 2))
    assert out0.shape == x.shape
    assert torch.equal(out0, out1)  # label embedding starts at zero


def test_load_ema_roundtrip(tmp_path):
    m = UNet(n_labels=2, ch=32)
    torch.save({"ema": m.state_dict(), "step": 7, "args": {"pair": "blond_male", "ch": 32, "dropout": 0.1}},
               tmp_path / "ck.pt")
    loaded, ck = load_ema(tmp_path / "ck.pt", dev="cpu")
    assert ck["step"] == 7 and loaded.n_labels == 2
