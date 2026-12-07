"""Unit tests for NorMuon hybrid optimizer, WSD schedule, and optimization convergence."""

import torch

from meiiie.config import get_preset
from meiiie.model import MeiiieV2
from meiiie.optim import build_optimizer, newton_schulz_orthogonalize, wsd_lr_multiplier


def test_newton_schulz_produces_near_orthogonal_matrix() -> None:
    torch.manual_seed(0)
    G = torch.randn(32, 64)
    Q = newton_schulz_orthogonalize(G, steps=5)
    gram = Q @ Q.T
    # Singular values of Q should cluster near 1.0 (diagonal ~ 1, off-diagonal ~ 0)
    off_diag = (gram - torch.diag(torch.diag(gram))).abs().mean().item()
    assert off_diag < 0.08
    assert torch.isfinite(Q).all()


def test_wsd_schedule_phases() -> None:
    assert abs(wsd_lr_multiplier(0, 100, warmup_steps=10, decay_steps=20) - 0.1) < 1e-6
    assert abs(wsd_lr_multiplier(9, 100, warmup_steps=10, decay_steps=20) - 1.0) < 1e-6
    assert abs(wsd_lr_multiplier(50, 100, warmup_steps=10, decay_steps=20) - 1.0) < 1e-6
    assert wsd_lr_multiplier(90, 100, warmup_steps=10, decay_steps=20) < 0.5
    assert abs(wsd_lr_multiplier(100, 100, warmup_steps=10, decay_steps=20, min_lr_ratio=0.1) - 0.1) < 1e-6


def test_normuon_hybrid_converges_and_resumes() -> None:
    torch.manual_seed(42)
    cfg = get_preset("meiiie-micro", vocab_size=64, max_seq_len=32, n_layers=4)
    model = MeiiieV2(cfg)
    opt = build_optimizer(model, use_normuon=True, muon_lr=0.02, adam_lr=2e-3)

    x = torch.randint(4, 60, (4, 24))
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for step in range(20):
        opt.set_lr_multiplier(wsd_lr_multiplier(step, 20, warmup_steps=3, decay_steps=4))
        out = model(x, y)
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(out["ce_loss"].item()))

    assert losses[-1] < losses[0] * 0.5, f"NorMuon failed to converge: {losses[0]:.3f} -> {losses[-1]:.3f}"

    # Verify state_dict roundtrip
    sd = opt.state_dict()
    opt2 = build_optimizer(model, use_normuon=True, muon_lr=2e-2, adam_lr=2e-3)
    opt2.load_state_dict(sd)
    assert len(opt2.optimizers) == len(opt.optimizers)


def test_safe_fp16_step_skips_all_optimizers_on_inf_and_preserves_weights() -> None:
    from meiiie.optim import safe_fp16_step

    torch.manual_seed(7)
    cfg = get_preset("meiiie-micro", vocab_size=64, max_seq_len=32, n_layers=4)
    model = MeiiieV2(cfg)
    opt = build_optimizer(model, use_normuon=True, muon_lr=0.02, adam_lr=2e-3)
    scaler = torch.amp.GradScaler("cpu", init_scale=4096.0, enabled=False)

    # Snapshot weights before an overflowing step (AdamW grad = inf, NorMuon grads = finite)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    x = torch.randint(4, 60, (2, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    opt.zero_grad()
    model(x, y)["loss"].backward()
    model.embed.weight.grad.fill_(float("inf"))

    stepped = safe_fp16_step(opt, model, scaler, max_grad_norm=1.0)
    assert stepped is False
    for n, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weight in {n}"
        assert torch.equal(p, before[n]), f"Weight {n} mutated despite inf in another optimizer!"

    # Next clean step must update normally and keep all weights finite
    opt.zero_grad()
    model(x, y)["loss"].backward()
    stepped2 = safe_fp16_step(opt, model, scaler, max_grad_norm=1.0)
    assert stepped2 is True
    for n, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite weight in {n} after clean step"


def test_normuon_rms_target_is_0_2_across_shapes_and_zero_safe() -> None:
    from meiiie.optim import NorMuon

    torch.manual_seed(0)
    for shape in [(64, 64), (192, 64), (64, 192)]:
        p = torch.nn.Parameter(torch.randn(shape) * 0.02)
        p.grad = torch.randn(shape)
        opt = NorMuon([p], lr=0.02, weight_decay=0.0)
        before = p.detach().clone()
        opt.step()
        delta_rms = ((before - p.detach()) / 0.02).pow(2).mean().sqrt().item()
        assert 0.19 <= delta_rms <= 0.21, f"Expected Moonlight RMS ~0.2 for {shape}, got {delta_rms:.4f}"

    # Zero gradient must produce zero update (no NaN / eps blowup)
    pz = torch.nn.Parameter(torch.randn(32, 32) * 0.02)
    pz.grad = torch.zeros_like(pz)
    optz = NorMuon([pz], lr=0.02, weight_decay=0.0)
    before_z = pz.detach().clone()
    optz.step()
    assert torch.equal(pz, before_z)


def test_safe_step_blocks_nonfinite_before_mutating_weights_or_adamw_state() -> None:
    from meiiie.optim import safe_step

    torch.manual_seed(11)
    cfg = get_preset("meiiie-micro", vocab_size=64, max_seq_len=32, n_layers=2)
    model = MeiiieV2(cfg)
    opt = build_optimizer(model, use_normuon=True, muon_lr=0.02, adam_lr=2e-3)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    x = torch.randint(4, 60, (2, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    opt.zero_grad()
    out = model(x, y, return_logits=False)
    out["loss"].backward()
    model.embed.weight.grad[0, 0] = float("nan")

    stepped = safe_step(opt, model, max_grad_norm=1.0, loss_tensor=out["loss"].detach())
    assert stepped is False
    for n, p in model.named_parameters():
        assert torch.equal(p, before[n]), f"Weight {n} mutated on nonfinite step!"
    # AdamW state must remain completely empty (uncorrupted)
    assert all(len(o.state) == 0 for o in opt.optimizers)


def test_batched_polar_express_normuon_matches_serial_and_tightens_spectrum() -> None:
    from meiiie.optim import NorMuon, newton_schulz_orthogonalize

    torch.manual_seed(123)
    # 1. Verify Polar Express 5-step spectrum is strictly tighter than classic NS-5
    G = torch.randn(64, 192)
    q_pe = newton_schulz_orthogonalize(G, steps=5, polar_express=True)
    q_ns = newton_schulz_orthogonalize(G, steps=5, polar_express=False)
    sv_pe = torch.linalg.svdvals(q_pe)
    sv_ns = torch.linalg.svdvals(q_ns)
    assert sv_pe.min().item() > sv_ns.min().item() + 0.10
    assert sv_pe.min().item() > 0.82

    # 2. Verify multi-bucket batched NorMuon matches single-matrix NorMuon step-for-step
    shapes = [(32, 32), (32, 32), (96, 32), (96, 32), (32, 96)]
    params_batched = [torch.nn.Parameter(torch.randn(s) * 0.02) for s in shapes]
    params_serial = [torch.nn.Parameter(p.detach().clone()) for p in params_batched]

    opt_batched = NorMuon(params_batched, lr=0.02, weight_decay=0.01, polar_express=True)
    opts_serial = [NorMuon([p], lr=0.02, weight_decay=0.01, polar_express=True) for p in params_serial]

    for _ in range(3):
        grads = [torch.randn(s) for s in shapes]
        for pb, ps, g in zip(params_batched, params_serial, grads):
            pb.grad = g.clone()
            ps.grad = g.clone()
        opt_batched.step()
        for o in opts_serial:
            o.step()

    for pb, ps in zip(params_batched, params_serial):
        diff = (pb.detach() - ps.detach()).abs().max().item()
        assert diff < 1e-6, f"Batched NorMuon diverged from serial: max_diff={diff}"
