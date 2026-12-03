import torch

from celebaflow.unet import UNet, load_ema


def randomize_zero_init(model):
    """Residual-branch and output convs start at zero, which would hide any dependence on the label."""
    with torch.no_grad():
        for p in model.parameters():
            if not p.any():
                p.normal_(std=0.1)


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


def test_state_embedding_starts_unconditional():
    old = UNet(0, ch=32)
    randomize_zero_init(old)
    m = UNet(n_states=4, ch=32).eval()
    missing, unexpected = m.load_state_dict(old.state_dict(), strict=False)
    assert list(missing) == ["yemb.weight"] and not unexpected
    x = torch.randn(1, 3, 64, 64).expand(4, -1, -1, -1)
    out = m(x, torch.full((4,), 0.5), torch.arange(4))
    assert out.abs().sum() > 0
    assert all(torch.equal(out[0], out[s]) for s in (1, 2, 3))


def test_state_embedding_has_own_vector_for_ab():
    m = UNet(n_states=4, ch=32)
    torch.nn.init.normal_(m.yemb.weight)
    w = m.yemb.weight
    assert not torch.allclose(w[3], w[1] + w[2])


def test_load_ema_old_and_new(tmp_path):
    for args, kind in [({"pair": "blond_male"}, UNet(2, ch=32)), ({"pool": "x.npz"}, UNet(n_states=4, ch=32))]:
        torch.save({"ema": kind.state_dict(), "step": 1, "args": {**args, "ch": 32, "dropout": 0.1}}, tmp_path / "ck.pt")
        loaded, _ = load_ema(tmp_path / "ck.pt", dev="cpu")
        assert (loaded.n_labels, loaded.n_states) == (kind.n_labels, kind.n_states)
