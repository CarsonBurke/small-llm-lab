"""RL optimizer ownership and state contracts; no model forward or GPU work."""
import copy

import pytest
import torch

from postraining.latent_jepa.model import LatentConfig, LatentModel, PrototypeDecoder
from postraining.latent_jepa.optim import split_parameters
from postraining.latent_jepa.rl import actor_optimizers, adam_snrs, parse_args, policy_parameters
from postraining.latent_jepa.telemetry import resolve


def ids(opt):
    return [id(p) for group in opt.param_groups for p in group["params"]]


@pytest.mark.parametrize("train_encoder", [False, True])
@pytest.mark.parametrize("optimizer", ["adamw", "normuon"])
def test_rl_ownership_matches_pretraining_geometry(train_encoder, optimizer):
    actor = LatentModel(LatentConfig(vocab=32, pad_id=0, dim=16, heads=2, encoder_layers=1,
                                   predictor_layers=1, latent_dim=8, projector_hidden=16,
                                   inverse_hidden=16, anchor="inverse", span_weight=1)).requires_grad_(False)
    decoder = PrototypeDecoder(torch.nn.Parameter(torch.randn(32, 8)))
    params, _ = policy_parameters("latent", actor, decoder, train_encoder, True)
    std = [torch.nn.Parameter(torch.ones(8))]
    adam, matrix = actor_optimizers(actor, params, std, optimizer=optimizer,
                                   actor_lr=1e-5, std_lr=3e-4, fused=False)
    expected_matrices, splits, _ = split_parameters(actor, actor.interface_layers())
    expected = {id(p) for p in expected_matrices} & {id(p) for p in params}
    all_ids = ids(adam) + (ids(matrix) if matrix else [])
    assert len(all_ids) == len(set(all_ids))
    assert set(all_ids) == {id(p) for p in params + std}
    assert id(decoder.prototypes) in ids(adam)
    assert [g["lr"] for g in adam.param_groups] == [1e-5, 3e-4]
    if optimizer == "normuon":
        assert set(ids(matrix)) == expected
        assert matrix._splits == {id(p): k for p, k in splits.items() if id(p) in expected}
        assert matrix.param_groups[0]["lr"] == 1e-4
    else:
        assert matrix is None
    for opt in (adam, matrix):
        if opt:
            assert all(g["weight_decay"] == 0 for g in opt.param_groups)
            assert not opt.state  # no pretraining optimizer state is imported


class ToyActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = torch.nn.Linear(4, 4)
        self.interface = torch.nn.Linear(4, 2)

    def interface_layers(self):
        return (self.interface,)


@pytest.mark.parametrize("optimizer", ["adamw", "normuon"])
def test_optimizer_checkpoint_roundtrip_next_update(monkeypatch, optimizer):
    # Pure optimizer arithmetic on synthetic parameters, without a model forward.
    from postraining.latent_jepa import optim
    monkeypatch.setattr(optim, "_compiled", optim._normuon_update)
    torch.manual_seed(0)
    actor = ToyActor()
    std = [torch.nn.Parameter(torch.ones(2))]
    opts = actor_optimizers(actor, list(actor.parameters()), std, optimizer=optimizer,
                            actor_lr=1e-5, std_lr=3e-4, matrix_lr=2e-4, fused=False)
    params = list(actor.parameters()) + std
    for p in params:
        p.grad = torch.randn_like(p)
    for opt in opts:
        if opt:
            opt.step()
    assert resolve(adam_snrs(opts[0], {"snr": list(actor.parameters())}))["snr"] > 0
    clone = copy.deepcopy(actor)
    clone_std = [torch.nn.Parameter(std[0].detach().clone())]
    resumed = actor_optimizers(clone, list(clone.parameters()), clone_std, optimizer=optimizer,
                               actor_lr=1e-5, std_lr=3e-4, matrix_lr=2e-4, fused=False)
    for original, restored in zip(opts, resumed):
        if original:
            restored.load_state_dict(copy.deepcopy(original.state_dict()))
    for p, q in zip(params, list(clone.parameters()) + clone_std):
        q.grad = p.grad.clone()
    for collection in (opts, resumed):
        for opt in collection:
            if opt:
                opt.step()
                opt.zero_grad(set_to_none=True)
    for p, q in zip(params, list(clone.parameters()) + clone_std):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        assert p.grad is None and q.grad is None


def test_optimizer_cli_defaults_and_guard():
    base = ["--run-dir", "unused", "--pretrain", "unused", "--arm", "latent", "--estimator", "score", "--initial-std", "0.05"]
    # The default recipe: NorMuon at 10 x the latent score estimator's AdamW rate.
    default = parse_args(base)
    assert (default.optimizer, default.actor_lr, default.matrix_lr) == ("normuon", 1e-5, 1e-4)
    args = parse_args(base + ["--optimizer", "normuon", "--actor-lr", "0.0002"])
    assert args.matrix_lr == 0.002
    assert parse_args(base + ["--optimizer", "normuon", "--matrix-lr", "0.003"]).matrix_lr == 0.003
    # AdamW alone stays an explicit control, and the trust-region runs keep it.
    adamw = parse_args(base + ["--optimizer", "adamw"])
    assert adamw.optimizer == "adamw" and adamw.matrix_lr is None
    assert parse_args(base + ["--kl-control"]).optimizer == "adamw"
    with pytest.raises(SystemExit):
        parse_args(base + ["--optimizer", "normuon", "--kl-control"])
    with pytest.raises(SystemExit):
        parse_args(base + ["--optimizer", "adamw", "--matrix-lr", "0.003"])


def test_matrix_momentum_warms_up_as_pretraining_does():
    """Pretraining's NorMuon schedule (pretrain.py): 0.85 at the first
    update, linear to 0.95 at update 300 and after; one update per iteration."""
    from postraining.latent_jepa.optim import NorMuon
    from postraining.latent_jepa.rl import set_matrix_momentum

    base = ["--run-dir", "unused", "--pretrain", "unused", "--arm", "latent", "--estimator", "score",
            "--initial-std", "0.05", "--optimizer", "normuon"]
    args = parse_args(base)
    assert (args.matrix_momentum_start, args.matrix_momentum, args.matrix_momentum_warmup) == (0.85, 0.95, 300)
    opt = NorMuon([torch.nn.Parameter(torch.zeros(4, 3))], lr=1e-3)
    assert [set_matrix_momentum(opt, it, args) for it in (0, 150, 300, 5000)] == pytest.approx([0.85, 0.90, 0.95, 0.95])
    assert opt.param_groups[0]["momentum"] == pytest.approx(0.95)
    flat = parse_args(base + ["--matrix-momentum-warmup", "0"])
    assert set_matrix_momentum(opt, 0, flat) == 0.95
    for bad in (["--matrix-momentum", "1.0"], ["--matrix-momentum-start", "-0.1"], ["--matrix-momentum-warmup", "-1"]):
        with pytest.raises(SystemExit):
            parse_args(base + bad)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires queued CUDA validation")
def test_compiled_cuda_optimizer_checkpoint_roundtrip():
    """Run through mlq: real compiled NorMuon, QKV splits, and fused Adam."""
    from postraining.latent_jepa.model import Block

    class CudaActor(ToyActor):
        def __init__(self):
            super().__init__()
            self.block = Block(16, 2)

    torch.manual_seed(1)
    actor = CudaActor().cuda()
    std = [torch.nn.Parameter(torch.ones(4, device="cuda"))]
    opts = actor_optimizers(actor, list(actor.parameters()), std, optimizer="normuon",
                            actor_lr=1e-5, std_lr=3e-4, matrix_lr=1e-4)
    params = list(actor.parameters()) + std
    before = [p.detach().clone() for p in params]
    for p in params:
        p.grad = torch.randn_like(p)
    for opt in opts:
        opt.step()
    torch.cuda.synchronize()
    assert all(torch.isfinite(p).all() for p in params)
    assert all(not torch.equal(p, old) for p, old in zip(params, before))
    assert opts[1]._splits[id(actor.block.qkv.weight)] == 3
    clone = copy.deepcopy(actor)
    clone_std = [torch.nn.Parameter(std[0].detach().clone())]
    restored = actor_optimizers(clone, list(clone.parameters()), clone_std, optimizer="normuon",
                                actor_lr=1e-5, std_lr=3e-4, matrix_lr=1e-4)
    for opt, resumed in zip(opts, restored):
        resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for p, q in zip(params, list(clone.parameters()) + clone_std):
        q.grad = p.grad.clone()
    for collection in (opts, restored):
        for opt in collection:
            opt.step()
            opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    for p, q in zip(params, list(clone.parameters()) + clone_std):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        assert p.grad is None and q.grad is None
