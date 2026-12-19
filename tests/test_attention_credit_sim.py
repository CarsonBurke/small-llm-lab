import dataclasses

import pytest
import torch

from sims.attention_credit.credit import (
    PRESETS,
    CreditSoftmax,
    CreditSpec,
    NATQ_DAMPING_FLOOR,
    CreditState,
    natural_query_update,
    score_update,
)
from sims.attention_credit.model import CreditSim, ModelConfig, credit_loss
from sims.attention_credit.task import TASKS, TaskConfig, TaskSampler, bayes_loss
from sims.attention_credit.train import TrainConfig, run



@pytest.fixture(autouse=True)
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def short(spec):
    """A preset with its candidate counts cut to fit small_setup's 24 keys."""
    return dataclasses.replace(
        spec, marg_top=min(spec.marg_top, 4), marg_sample=min(spec.marg_sample, 8), eval_top=4, eval_sample=8
    )


def small_setup(seed=0, model_cfg=None, **task_overrides):
    cfg = TaskConfig(context_len=24, n_content=8, n_cues=6, n_bindings=2, n_marked=3, **task_overrides)
    sampler = TaskSampler(cfg)
    torch.manual_seed(seed)
    model_cfg = model_cfg or ModelConfig(d_model=16, n_heads=2)
    model = CreditSim(sampler.vocab.size, cfg.n_content, cfg.context_len, model_cfg, seeds=(seed,))
    # Larger weights than the default init so attention is far from uniform.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
    batch = sampler.sample(5, torch.Generator().manual_seed(seed))
    return cfg, sampler, model, batch


def test_task_contract():
    cfg = TaskConfig(context_len=40, n_content=10, n_cues=8, n_bindings=3, n_marked=4, label_noise=0.0)
    sampler = TaskSampler(cfg)
    b = sampler.sample(16, torch.Generator().manual_seed(1))
    voc = sampler.vocab
    assert torch.allclose(b.p_star.sum(-1), torch.ones_like(b.p_star[..., 0]))
    names = [TASKS[t] for t in b.task]
    for q, name in enumerate(names):
        rel = b.relevant[:, q]
        if name == "retrieve":
            assert (rel.sum(-1) == 1).all()
            pos = rel.float().argmax(-1)
            rows = torch.arange(16)
            assert (b.tokens[rows, pos - 1] == b.queries[:, q]).all()
            assert (b.tokens[rows, pos] == b.targets[:, q]).all()  # no label noise
        elif name == "average":
            assert (rel.sum(-1) == cfg.n_marked).all()
            assert (b.prev[rel] == voc.mark).all()
            # every target is one of the marked values
            for i in range(16):
                assert b.targets[i, q] in b.tokens[i][rel[i]]
        else:
            assert rel[:, -1].all() and rel.sum() == 16
            assert (b.targets[:, q] == sampler.local_perm[b.tokens[:, -1]]).all()
    # Bayes loss of noise-free single-key tasks is zero.
    loss = bayes_loss(b)
    single = torch.tensor([n != "average" for n in names])
    assert torch.allclose(loss[:, single], torch.zeros_like(loss[:, single]), atol=1e-6)


def test_vanilla_rule_matches_autograd_softmax():
    s = torch.randn(3, 2, 4, 7, requires_grad=True)
    g = torch.randn(3, 2, 4, 7)
    (ref,) = torch.autograd.grad(torch.softmax(s, -1), s, g)
    state = CreditState(spec=CreditSpec(), tokens=12)
    (got,) = torch.autograd.grad(CreditSoftmax.apply(s, state), s, g)
    assert torch.allclose(ref, got)


def test_posterior_small_beta_is_scaled_vanilla():
    a = torch.softmax(torch.randn(2, 3, 9), -1)
    g = torch.randn(2, 3, 9) / 6
    vanilla = score_update(a, g, CreditState(spec=CreditSpec(), tokens=6))
    beta = 1e-5
    post = score_update(a, g, CreditState(spec=CreditSpec(score_rule="posterior", beta=beta), tokens=6))
    assert torch.allclose(post / beta, vanilla, rtol=1e-3, atol=1e-5 * vanilla.abs().max())


def test_posterior_saturates_to_cross_entropy():
    # A buried key with large advantage gets a score gradient near -1 (CE on a
    # one-hot target), not -a.
    a = torch.tensor([[0.495, 0.495, 0.01]])
    g = torch.tensor([[0.0, 0.0, -20.0]])  # tokens=1: A = -(g - gbar)
    d = score_update(a, g, CreditState(spec=CreditSpec(score_rule="posterior"), tokens=1))
    assert d[0, 2] < -0.95
    vanilla = score_update(a, g, CreditState(spec=CreditSpec(), tokens=1))
    assert vanilla[0, 2].abs() < 0.25


def test_gaussian_numerator_correction_is_not_enough():
    # Independent zero-mean Gaussian advantages: the uncorrected posterior
    # drifts toward the noisiest key; correcting each numerator overshoots,
    # because the softmax normaliser is random too.
    torch.manual_seed(0)
    a = torch.tensor([0.6, 0.3, 0.1])
    sigma = torch.tensor([0.2, 0.5, 2.0])
    n = 400_000
    adv = torch.randn(n, 3) * sigma
    g = -adv  # tokens=1, and the softmax ignores the centring shift
    r_none = a - score_update(a.expand(n, 3), g, CreditState(spec=CreditSpec(score_rule="posterior"), tokens=1))
    st = CreditState(spec=CreditSpec(score_rule="posterior", calibration="gaussian"), tokens=1, sigma2=sigma.square().expand(n, 3))
    r_gauss = a - score_update(a.expand(n, 3), g, st)
    assert r_none.mean(0)[2] > a[2] + 0.1
    assert r_gauss.mean(0)[2] < a[2] - 0.02


def scores_grad_for_label(model, batch, spec, y):
    b = dataclasses.replace(batch, targets=torch.full_like(batch.targets, y))
    loss, fwd, state = credit_loss(model, b, spec, [torch.Generator().manual_seed(0)])
    fwd.scores.retain_grad()
    loss.backward()
    model.zero_grad()
    return fwd.scores.grad * b.n_tokens, fwd  # per-token units


def test_expected_calibration_is_zero_mean_under_the_model():
    cfg, sampler, model, batch = small_setup(seed=6)
    spec = PRESETS["posterior_cal"]
    grads = []
    for y in range(cfg.n_content):
        g, fwd = scores_grad_for_label(model, batch, spec, y)
        grads.append(g)
    p = torch.softmax(fwd.logits.detach(), -1)  # (B, Q, C)
    stacked = torch.stack(grads, -1)  # (B, H, Q, T, C)
    mean = (stacked * p[:, None, :, None, :]).sum(-1)
    assert stacked.abs().max() > 1e-3
    assert mean.abs().max() < 1e-10
    # The uncalibrated posterior is not.
    grads = [scores_grad_for_label(model, batch, PRESETS["posterior"], y)[0] for y in range(cfg.n_content)]
    biased = (torch.stack(grads, -1) * p[:, None, :, None, :]).sum(-1)
    assert biased.abs().max() > 1e-4


def test_calibrated_posterior_small_beta_is_scaled_vanilla():
    cfg, sampler, model, batch = small_setup(seed=7)
    beta = 1e-5
    spec = dataclasses.replace(PRESETS["posterior_cal"], beta=beta)
    got, _ = scores_grad_for_label(model, batch, spec, 2)
    ref, _ = scores_grad_for_label(model, batch, CreditSpec(), 2)
    assert torch.allclose(got / beta, ref, rtol=1e-3, atol=1e-5 * ref.abs().max())


def test_calibrated_posterior_tends_to_cross_entropy_on_a_buried_key():
    # One buried key explains label 0; the model gives label 0 probability p0.
    # Advantages under each label: label 0 singles out key 2, others favour no key.
    a = torch.tensor([0.495, 0.495, 0.01])
    p = torch.tensor([0.2, 0.8])
    adv = torch.tensor([[0.0, 0.0, 30.0], [0.0, 0.0, 0.0]])  # (C, T), not centred; softmax ignores shifts
    baseline = (p[:, None] * torch.softmax(a.log() + adv, -1)).sum(0)
    g = -adv[0][None]  # observed label 0
    st = CreditState(spec=PRESETS["posterior_cal"], tokens=1, baseline=baseline[None])
    d = score_update(a[None], g, st)[0]
    assert torch.allclose(d[2], -(1 - p[0]) + 0.8 * 0.01 - 0.0, atol=1e-3)


def test_uniform_natural_solves_fisher_system():
    a = torch.softmax(torch.randn(5), -1)
    g = torch.randn(5)
    d = score_update(a, g, CreditState(spec=CreditSpec(score_rule="uniform_natural"), tokens=1))
    fisher = torch.diag(a) - torch.outer(a, a)
    vanilla = a * (g - (a * g).sum())
    assert torch.allclose(fisher @ d, vanilla, atol=1e-10)
    assert abs(d.sum()) < 1e-10


def test_natural_query_update_contract():
    q = torch.randn(2, 2, 3, 4)
    k = torch.randn(2, 2, 6, 4)
    g = torch.randn(2, 2, 3, 4)
    lin = natural_query_update(q, k, g, 0.1, norm_restore=False)
    assert torch.allclose(natural_query_update(q, k, 2.5 * g, 0.1, False), 2.5 * lin)
    restored = natural_query_update(q, k, g, 0.1, norm_restore=True)
    assert torch.allclose(restored.norm(dim=-1), g.norm(dim=-1))
    # (F + lambda I) x = g for one row, computed directly.
    a = torch.softmax(q[0, 0, 0] @ k[0, 0].T / 2.0, -1)
    kc = k[0, 0] - a @ k[0, 0]
    F = (a[:, None] * kc).T @ kc / 4
    lam = 0.1 * F.trace() / 4 + NATQ_DAMPING_FLOOR
    assert torch.allclose((F + lam * torch.eye(4)) @ lin[0, 0, 0], g[0, 0, 0], atol=1e-10)


MODDED = ModelConfig(d_model=16, n_heads=2, qk_norm=True, head_gate=True)


@pytest.mark.parametrize("model_cfg", [None, MODDED], ids=["plain", "modded"])
def test_label_advantages_match_the_backward(model_cfg):
    cfg, sampler, model, batch = small_setup(model_cfg=model_cfg)
    fwd = model(batch)
    p = torch.softmax(fwd.logits.detach(), -1)
    adv = model.label_advantages(fwd, p)  # (B, H, Q, C, T)
    import sims.attention_credit.credit as credit_mod

    orig = credit_mod.score_update
    for y in range(cfg.n_content):
        captured = {}

        def spy(a, grad_a, st, scores=None, _cap=captured):
            gbar = (a * grad_a).sum(-1, keepdim=True)
            _cap["A"] = -(grad_a - gbar) * st.tokens
            return a * (grad_a - gbar)

        b = dataclasses.replace(batch, targets=torch.full_like(batch.targets, y))
        credit_mod.score_update = spy
        try:
            f2 = model(b, CreditSpec(), CreditState(spec=CreditSpec(), tokens=b.n_tokens))
            torch.nn.functional.cross_entropy(f2.logits.reshape(-1, cfg.n_content), b.targets.reshape(-1)).backward()
        finally:
            credit_mod.score_update = orig
        model.zero_grad()
        # The backward's advantage is centred under a; label_advantages under p.
        # They differ by a per-row constant, which the softmax ignores.
        diff = captured["A"] - adv[:, :, :, y]
        assert torch.allclose(diff, diff[..., :1].expand_as(diff), atol=1e-9)
    # Under the model's own prediction every key's advantage has mean zero.
    assert (p[:, None, :, :, None] * adv).sum(-2).abs().max() < 1e-10


def test_marg_score_gradient_is_prior_minus_posterior():
    cfg, sampler, model, batch = small_setup(seed=3)
    spec = CreditSpec(marg_weight=1.0, marg_scores_only=True)
    loss, fwd, state = credit_loss(model, batch, spec)
    fwd.scores.retain_grad()
    loss.backward()
    logp = model.counterfactual_logp(fwd, batch.targets, "credit").detach()
    a = fwd.attn.detach()
    r = torch.softmax(a.log() + logp, -1)
    H = model.cfg.n_heads
    expected = (a - r) / (batch.n_tokens * H)
    assert torch.allclose(fwd.scores.grad, expected, atol=1e-10)


def test_marg_scores_only_trains_only_the_scores():
    cfg, sampler, model, batch = small_setup(seed=4)
    spec = CreditSpec(marg_weight=1.0, marg_scores_only=True)
    loss, fwd, _ = credit_loss(model, batch, spec)
    loss.backward()
    with_marg = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    fwd = model(batch, spec, None)
    soft = torch.nn.functional.cross_entropy(fwd.logits.reshape(-1, cfg.n_content), batch.targets.reshape(-1))
    soft.backward()
    for name, p in model.named_parameters():
        if name.split(".")[0] in ("wq", "wk", "ln_q", "ln_k", "tok_emb", "prev_emb", "pos_emb", "query_emb"):
            continue  # the score path: soft gives these nothing, marg gives them its credit
        assert torch.allclose(p.grad, with_marg[name]), name
    assert model.wq.weight.grad is None or model.wq.weight.grad.abs().max() == 0
    assert with_marg["wq.weight"].abs().max() > 0


def test_decoys_and_siblings():
    cfg = TaskConfig(context_len=48, n_content=10, n_cues=8, n_bindings=3, n_marked=2, label_noise=0.0,
                     decoys=True, decoy_match=1.0)
    sampler = TaskSampler(cfg)
    b = sampler.sample(16, torch.Generator().manual_seed(2))
    voc = sampler.vocab
    for q in range(cfg.n_bindings):
        assert (b.decoy[:, q].sum(-1) == 1).all()
        pos = b.decoy[:, q].float().argmax(-1)
        rows = torch.arange(16)
        assert (b.prev[rows, pos] == b.queries[:, q] - voc.cue0 + voc.sibling0).all()
        assert (b.tokens[rows, pos] == b.targets[:, q]).all()  # decoy_match=1
        assert not (b.decoy[:, q] & b.relevant[:, q]).any()
    assert not b.decoy[:, cfg.n_bindings :].any()
    model = CreditSim(voc.size, cfg.n_content, cfg.context_len,
                      ModelConfig(d_model=64, n_heads=2, train_embeddings=False, sibling_similarity=0.8),
                      voc.sibling_pairs())
    cues, sibs = voc.sibling_pairs()
    w = model.tok_emb.weight[0]
    cos = torch.nn.functional.cosine_similarity(w[cues], w[sibs], dim=-1)
    assert 0.6 < cos.mean() < 0.95


def test_rownorm_rows_have_unit_norm():
    a = torch.softmax(torch.randn(4, 7), -1)
    g = torch.randn(4, 7)
    d = score_update(a, g, CreditState(spec=PRESETS["rownorm"], tokens=3))
    assert torch.allclose(d.norm(dim=-1) * 3, torch.ones(4))
    exact = score_update(a, g, CreditState(spec=CreditSpec(), tokens=3))
    assert torch.allclose(torch.nn.functional.cosine_similarity(d, exact, dim=-1), torch.ones(4))


@pytest.mark.parametrize("rule", sorted(PRESETS))
def test_every_preset_trains_one_step(rule):
    cfg, sampler, model, batch = small_setup(seed=5)
    if PRESETS[rule].score_rule == "scout":
        from sims.attention_credit.scout import Scout

        model.scout = Scout(model.cfg.d_model, model.cfg.n_heads, model.cfg.d_head)
    loss, _, state = credit_loss(model, batch, short(PRESETS[rule]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.wq.weight.grad.abs().sum() > 0
    for key in ("answer_share_by_query", "answer_adv_by_query", "answer_adv_rank_by_query", "answer_lift_by_query"):
        assert state.telemetry[key].shape == (1, batch.queries.shape[1])  # (members, queries)
        assert torch.isfinite(state.telemetry[key]).all()


def test_answer_advantage_rank_separates_a_singled_out_key():
    """The rank telemetry is 0 when only the answer key would help the label and
    1 when every key ties with it (ties count against the answer)."""
    from sims.attention_credit.credit import CreditState, record_credit

    B, H, Q, T = 1, 1, 2, 8
    a = torch.full((B, H, Q, T), 1 / T)
    relevant = torch.zeros(B, Q, T, dtype=torch.bool)
    relevant[0, :, 3] = True
    grad_a = torch.zeros(B, H, Q, T)
    grad_a[0, 0, 0, 3] = -1.0  # query 0: only the answer key lowers the loss
    state = CreditState(spec=PRESETS["vanilla"], tokens=1, relevant=relevant)
    record_credit(a, grad_a, a * (grad_a - (a * grad_a).sum(-1, keepdim=True)), state)
    (rank,) = state.telemetry["answer_adv_rank_by_query"]  # the only member
    assert rank[0] == 0.0
    assert rank[1] == 1.0
    assert state.telemetry["answer_adv_by_query"][0, 0] > 0
    assert state.telemetry["answer_lift_by_query"][0, 0] > torch.tensor(1 / T).log()


def test_probe_keys_are_unbiased_for_the_mixture_likelihood():
    from sims.attention_credit.model import probe_keys

    torch.manual_seed(0)
    T = 40
    attn = torch.softmax(3 * torch.randn(1, 1, 1, T), -1)
    lik = torch.rand(1, 1, 1, T)
    full = (attn * lik).sum()
    gen = torch.Generator().manual_seed(1)
    ests = []
    for _ in range(20000):
        keys, log_w = probe_keys(attn, 4, 6, [gen])
        assert keys.unique().numel() == 10
        ests.append((log_w.exp() * attn.gather(-1, keys) * lik.gather(-1, keys)).sum())
    assert abs(torch.stack(ests).mean() - full) < 0.01 * full


@pytest.mark.parametrize("calibration", ["gaussian", "sampled"])
def test_cheap_calibrations_match_the_full_label_tensor(calibration):
    from sims.attention_credit.model import fill_calibration

    cfg, sampler, model, batch = small_setup(seed=8)
    fwd = model(batch)
    p = torch.softmax(fwd.logits.detach(), -1)
    adv = model.label_advantages(fwd, p)  # (B, H, Q, C, T)
    spec = CreditSpec(score_rule="posterior", calibration=calibration, calibration_samples=3)
    state = CreditState(spec=spec, tokens=batch.n_tokens)
    fill_calibration(model, fwd, state, [torch.Generator().manual_seed(5)])
    if calibration == "gaussian":
        ref = (p[:, None, :, :, None] * adv.square()).sum(-2)
        assert torch.allclose(state.sigma2, ref, rtol=1e-8, atol=1e-10)
    else:
        B, Q, C = p.shape
        draws = torch.multinomial(p.reshape(B * Q, C), 3, replacement=True,
                                  generator=torch.Generator().manual_seed(5)).view(B, 1, Q, 3, 1)
        adv_k = adv.gather(-2, draws.expand(-1, adv.shape[1], -1, -1, adv.shape[-1]))
        a = fwd.attn.detach()[..., None, :]
        ref = torch.softmax(a.log() + adv_k, -1).mean(-2)
        assert torch.allclose(state.baseline, ref, atol=1e-10)


def test_filler_vocab_leaves_the_answer_only_on_its_binding():
    cfg = TaskConfig(context_len=64, n_content=10, n_cues=8, n_bindings=3, n_marked=2, label_noise=0.0,
                     filler_vocab=20)
    sampler = TaskSampler(cfg)
    b = sampler.sample(32, torch.Generator().manual_seed(3))
    voc = sampler.vocab
    filler = b.tokens >= voc.filler0
    content = b.tokens < voc.n_content
    # Content appears only as pair values and at the last position.
    assert content[:, -1].all()
    assert (content.sum(-1) == cfg.n_bindings + cfg.n_marked + 1).all()
    assert (filler | content | (b.tokens >= voc.cue0) & (b.tokens < voc.filler0)).all()


@pytest.mark.parametrize("target", ["decoy", "last"])
def test_lock_loss_pushes_attention_onto_its_target(target):
    from sims.attention_credit.model import lock_loss

    cfg, sampler, model, batch = small_setup(seed=2, decoys=True)
    retrieve = batch.task == TASKS.index("retrieve")
    if target == "decoy":
        mask = batch.decoy[:, None, retrieve]
    else:
        mask = torch.zeros(cfg.context_len, dtype=torch.bool)
        mask[-1] = True

    def mass():
        return (model(batch, PRESETS["vanilla"], None).attn[:, :, retrieve] * mask).sum(-1).mean()

    before = mass()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)  # training uses Adam; the loss is scale-sensitive under SGD
    for _ in range(50):
        opt.zero_grad()
        lock_loss(model(batch, PRESETS["vanilla"], None), batch, target, 0.9).backward()
        opt.step()
    assert mass() > 2 * before
    with pytest.raises(ValueError):
        lock_loss(model(batch, PRESETS["vanilla"], None), batch, "nowhere", 0.9)
    if target == "decoy":
        _, _, _, plain = small_setup(seed=2)
        with pytest.raises(ValueError):
            lock_loss(model(plain, PRESETS["vanilla"], None), plain, "decoy", 0.9)


def test_lock_phase_is_identical_across_rules_and_t50_counts_from_release(tmp_path):
    from sims.attention_credit.analyze import load, task_stats

    task = TaskConfig(context_len=24, n_content=8, n_cues=6, n_bindings=2, n_marked=3, decoys=True)
    model_cfg = ModelConfig(d_model=16, n_heads=2)
    train = TrainConfig(steps=6, lock_steps=4, eval_every=2, eval_batches=1, eval_batch_size=8, probe_size=4, batch_size=8, threads=1)
    evals = {}
    for rule in ("vanilla", "posterior_cal"):
        run(task, model_cfg, train, PRESETS[rule], tmp_path / rule, rule)
        evals[rule] = load(tmp_path / rule)[1]
    # Evals at steps 0, 2 and 4 come before any rule-specific update.
    for i in range(3):
        assert evals["vanilla"][i]["total_excess"] == evals["posterior_cal"][i]["total_excess"]
    assert evals["vanilla"][-1]["total_excess"] != evals["posterior_cal"][-1]["total_excess"]
    fake = [{"step": s, "retrieve": {"answer_mass_routed": m, "excess": 1.0, "entropy": 0, "top_mass": 0, "acc": 0, "decoy_mass_routed": 0}}
            for s, m in ((0, 0.9), (4, 0.1), (6, 0.6))]
    assert task_stats(fake, "retrieve", lock_steps=4)["t50"] == 2


def test_sweep_accepts_runs_made_before_a_field_existed(tmp_path):
    import json

    from sims.attention_credit.sweep import is_complete

    cfg = {"rule": "vanilla", "context_len": 24, "n_content": 8, "n_cues": 6, "n_bindings": 2, "n_marked": 3,
           "d_model": 16, "n_heads": 2, "steps": 2, "eval_every": 2, "eval_batches": 1, "eval_batch_size": 8,
           "probe_size": 4, "batch_size": 8, "threads": 1}
    out = tmp_path / "run"
    from sims.attention_credit.sweep import run_point
    run_point(cfg, str(out))
    assert is_complete(out, cfg)
    lines = (out / "metrics.jsonl").read_text().splitlines()
    header = json.loads(lines[0])
    del header["train"]["lock_steps"], header["train"]["lock_weight"]
    (out / "metrics.jsonl").write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")
    assert is_complete(out, cfg)
    with pytest.raises(ValueError):
        is_complete(out, {**cfg, "lock_steps": 1})
    del header["device"]  # runs from before the GPU path were on cpu
    (out / "metrics.jsonl").write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")
    assert is_complete(out, cfg)
    with pytest.raises(ValueError):  # a seed-paired comparison must not mix devices
        is_complete(out, cfg, "cuda")


# Routed sparse attention (sparse.py)

from sims.attention_credit.sparse import (  # noqa: E402
    EMPTY_LOGIT,
    SPARSE_PRESETS,
    SparseRouter,
    SparseSpec,
    allocate_budget,
    cluster_utilities,
)


def sparse_setup(seed=0, **spec_overrides):
    """small_setup with a router sized for its 24-key context."""
    cfg, sampler, model, batch = small_setup(seed)
    spec = SparseSpec(**{"n_clusters": 6, "top_k": 2, "k_min": 1, "k_max": 4, **spec_overrides})
    model.router = SparseRouter(spec, model)
    return cfg, model, batch, spec


def capture_keys(model):
    """Retain the gradient of the key projection's output, (B, T, H*dh)."""
    captured = {}

    def hook(_module, _inputs, out):
        out.retain_grad()
        captured["k"] = out

    return captured, model.wk.register_forward_hook(hook)


def key_grads(model, batch, captured):
    """Per-head key gradient, (B, H, T, dh)."""
    B, T = batch.tokens.shape
    H, dh = model.cfg.n_heads, model.cfg.d_head
    return captured["k"].grad.view(B, T, H, dh).transpose(1, 2)


def test_stopgrad_router_sends_no_gradient_outside_the_selection():
    cfg, model, batch, spec = sparse_setup(seed=9, top_k=1)
    captured, handle = capture_keys(model)
    loss, fwd, _ = credit_loss(model, batch, CreditSpec())
    handle.remove()
    fwd.scores.retain_grad()
    fwd.v.retain_grad()
    loss.backward()
    attend = fwd.routing.attend
    assert not fwd.routing.logits.requires_grad
    assert fwd.scores.grad[attend].abs().max() > 0
    # The real check: a key that no query of its head reads gets no gradient
    # through any path, scores, values or the router.
    unread = ~attend.any(2)  # (B, H, T)
    assert unread.any()
    assert (fwd.v.grad[unread] == 0).all()
    assert (key_grads(model, batch, captured)[unread] == 0).all()


def test_counterfactual_router_credits_keys_it_did_not_read():
    cfg, model, batch, spec = sparse_setup(seed=9, top_k=1, router="counterfactual", beta=3.0)
    captured, handle = capture_keys(model)
    loss, fwd, _ = credit_loss(model, batch, CreditSpec())
    handle.remove()
    fwd.scores.retain_grad()
    fwd.routing.logits.retain_grad()
    loss.backward()
    routing = fwd.routing
    excluded = ~routing.selected & (routing.counts > 0)[:, :, None]
    assert excluded.any()
    assert routing.logits.grad[excluded].abs().max() > 0
    assert (fwd.scores.grad[~routing.attend] == 0).all()  # credit goes through centroids, not scores
    unread = ~routing.attend.any(2)
    assert key_grads(model, batch, captured)[unread].abs().max() > 0
    # The surrogate is zero-valued: the reported loss is the CE.
    C = fwd.logits.shape[-1]
    ce = torch.nn.functional.cross_entropy(fwd.logits.reshape(-1, C), batch.targets.reshape(-1))
    assert torch.allclose(loss, ce)


def test_cluster_utility_is_the_derivative_of_mixing_in_the_cluster_mean():
    cfg, model, batch, spec = sparse_setup(seed=10)
    with torch.no_grad():
        fwd = model(batch)
        p = torch.softmax(fwd.logits, -1)
        u = cluster_utilities(model.label_jacobian(fwd.resid, p), fwd.routing.mu, fwd.heads)  # (B, H, Q, C, K)
        B, H, Q, C, K = u.shape
        u_obs = u.gather(-2, batch.targets[:, None, :, None, None].expand(B, H, Q, 1, K))[..., 0, :]
        w_o = model.head_out_weights()[0]

        def row_loss(resid):
            logits = model.readout(resid)
            return torch.nn.functional.cross_entropy(logits.reshape(-1, C), batch.targets.reshape(-1), reduction="none").view(B, Q)

        eps = 1e-5
        for h in range(H):
            for b in range(K):
                # y_h -> y_h + eps (mu_b - y_h): mix eps of cluster b's mean value into head h's read.
                delta = (fwd.routing.mu[:, h, b, None] - fwd.heads[:, h]) @ w_o[h].T  # (B, Q, d)
                fd = (row_loss(fwd.resid + eps * delta) - row_loss(fwd.resid - eps * delta)) / (2 * eps)
                assert torch.allclose(fd, -u_obs[:, h, :, b], atol=1e-8), (h, b)


def router_logit_grad(model, batch, y):
    b = dataclasses.replace(batch, targets=torch.full_like(batch.targets, y))
    loss, fwd, _ = credit_loss(model, b, CreditSpec())
    fwd.routing.logits.retain_grad()
    loss.backward()
    model.zero_grad()
    return fwd.routing.logits.grad * b.n_tokens, fwd  # per-token units


def test_counterfactual_router_is_zero_mean_at_a_calibrated_model():
    cfg, model, batch, spec = sparse_setup(seed=11, router="counterfactual", beta=3.0)
    grads = [router_logit_grad(model, batch, y) for y in range(cfg.n_content)]
    fwd = grads[0][1]
    p = torch.softmax(fwd.logits.detach(), -1)  # (B, Q, C), the same for every label
    stacked = torch.stack([g for g, _ in grads], -1)  # (B, H, Q, K, C)
    mean = (stacked * p[:, None, :, None, :]).sum(-1)
    assert stacked.abs().max() > 1e-3
    assert mean.abs().max() < 1e-10
    # The uncalibrated rule, pi - rho(y), is not: it favours clusters with noisy utility.
    model.router = SparseRouter(dataclasses.replace(spec, calibration="none"), model)
    stacked = torch.stack([router_logit_grad(model, batch, y)[0] for y in range(cfg.n_content)], -1)
    assert (stacked * p[:, None, :, None, :]).sum(-1).abs().max() > 1e-4


def test_counterfactual_router_small_beta_is_the_cluster_level_exact_gradient():
    cfg, model, batch, spec = sparse_setup(seed=12, router="counterfactual", beta=1e-5)
    got, fwd = router_logit_grad(model, batch, 3)
    with torch.no_grad():
        p = torch.softmax(fwd.logits, -1)
        u = cluster_utilities(model.label_jacobian(fwd.resid, p), fwd.routing.mu, fwd.heads)
        u_obs = u[..., 3, :]
        pi = torch.softmax(fwd.routing.logits, -1)
        ref = -pi * (u_obs - (pi * u_obs).sum(-1, keepdim=True))
    assert torch.allclose(got / spec.beta, ref, rtol=1e-3, atol=1e-5 * ref.abs().max())


def test_regret_budget_stays_in_bounds_at_the_mean_budget():
    cfg, model, batch, spec = sparse_setup(seed=13, budget="regret")
    with torch.no_grad():
        routing = model(batch).routing
    budget = routing.budget
    assert budget.min() >= spec.k_min and budget.max() <= spec.k_max
    n = budget.numel()
    n_wide = round(n * (spec.top_k - spec.k_min) / (spec.k_max - spec.k_min))
    assert (budget == spec.k_max).sum() == n_wide
    assert ((budget == spec.k_min) | (budget == spec.k_max)).all()
    assert abs(budget.double().mean() - spec.top_k) <= (spec.k_max - spec.k_min) / n
    # Rows get the clusters they were granted, and the widest beams go to the largest regret.
    nonempty = (routing.counts > 0).sum(-1)[:, :, None]
    assert (routing.selected.sum(-1) == torch.minimum(budget, nonempty)).all()
    assert routing.regret[budget == spec.k_max].min() >= routing.regret[budget == spec.k_min].max()
    # Degenerate spans fall back to the fixed budget.
    flat = allocate_budget(torch.randn(3, 4), SparseSpec(budget="regret", k_min=4, top_k=4, k_max=4))
    assert (flat == 4).all()


def test_oracle_router_always_reads_the_answer():
    cfg, model, batch, spec = sparse_setup(seed=14, router="oracle", top_k=3)
    with torch.no_grad():
        routing = model(batch).routing
    assert (routing.answer_selected == 1).all()
    stop = SparseRouter(dataclasses.replace(spec, router="stopgrad"), model)
    model.router = stop
    with torch.no_grad():
        assert (model(batch).routing.answer_selected < 1).any()


def test_oracle_grows_its_budget_to_hold_every_answer_cluster():
    cfg, model, batch, spec = sparse_setup(seed=14, router="oracle", top_k=1, clustering="block")
    with torch.no_grad():
        routing = model(batch).routing
    assert (routing.answer_selected == 1).all()  # the average task's 3 marked keys span several blocks
    assert routing.budget.max() > 1


def test_regret_budget_uses_no_label_or_answer_information():
    cfg, model, batch, spec = sparse_setup(seed=13, budget="regret")
    with torch.no_grad():
        ref = model(batch).routing
        blind = dataclasses.replace(
            batch,
            targets=torch.randint(cfg.n_content, batch.targets.shape, generator=torch.Generator().manual_seed(1)),
            relevant=torch.zeros_like(batch.relevant),
        )
        got = model(blind).routing
    assert torch.equal(ref.budget, got.budget)
    assert torch.equal(ref.attend, got.attend)


@pytest.mark.parametrize("clustering", ["kmeans", "block"])
def test_routing_every_cluster_is_dense_attention(clustering):
    cfg, sampler, model, batch = small_setup(seed=16)
    with torch.no_grad():
        dense = model(batch)
        model.router = SparseRouter(SparseSpec(clustering=clustering, n_clusters=6, top_k=6), model)
        sparse = model(batch)
    assert sparse.routing.attend.all()
    assert torch.allclose(dense.logits, sparse.logits)
    assert torch.allclose(dense.attn, sparse.attn)


def test_sparse_runs_refuse_rules_that_read_every_key(tmp_path):
    from sims.attention_credit.train import TrainConfig, run

    task = TaskConfig(context_len=24, n_content=8, n_cues=6, n_bindings=2, n_marked=3)
    with pytest.raises(ValueError, match="vanilla"):
        run(task, ModelConfig(d_model=16, n_heads=2), TrainConfig(steps=1), PRESETS["natq"], tmp_path / "r",
            "x", SparseSpec(n_clusters=6, top_k=2))


@pytest.mark.parametrize("clustering", ["kmeans", "block"])
def test_clusters_partition_the_non_window_keys(clustering):
    cfg, model, batch, spec = sparse_setup(seed=15, clustering=clustering, window=3)
    with torch.no_grad():
        routing = model(batch).routing
    members = routing.members
    assert (members[..., :-3].sum(-2) == 1).all()
    assert (members[..., -3:] == 0).all()
    assert routing.attend[..., -3:].all()


@pytest.mark.parametrize("rule", sorted(SPARSE_PRESETS))
def test_every_sparse_preset_trains_one_step(rule):
    cfg, model, batch, _ = sparse_setup(seed=5)
    small = dataclasses.replace(SPARSE_PRESETS[rule], n_clusters=6, top_k=2, k_min=1, k_max=4)
    model.router = SparseRouter(small, model)
    loss, fwd, state = credit_loss(model, batch, CreditSpec())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for key in ("router_answer_rank_by_query", "router_answer_selected_by_query", "router_budget_by_query"):
        assert state.telemetry[key].shape == (1, batch.queries.shape[1])  # (members, queries)
        assert torch.isfinite(state.telemetry[key]).all()


def test_learned_router_starts_as_lsa_plus_the_cluster_size():
    cfg, model, batch, spec = sparse_setup(seed=17, router="learned")
    with torch.no_grad():
        learned = model(batch).routing
        model.router = SparseRouter(dataclasses.replace(spec, router="stopgrad"), model)
        lsa = model(batch).routing
    valid = (lsa.counts > 0)[:, :, None].expand_as(lsa.logits)
    size = lsa.counts.clamp_min(1).log()[:, :, None].expand_as(lsa.logits)
    assert torch.allclose(learned.logits[valid], lsa.logits[valid] + size[valid])


def test_learned_router_loss_reaches_only_the_router():
    """The router cannot take a share of attention's gradient: its loss has no
    path to any other parameter, and the rest of the gradient is the sparse
    read's own CE gradient."""
    cfg, model, batch, spec = sparse_setup(seed=18, router="learned", explore="gumbel")
    torch.manual_seed(0)
    model.router.explore_gens = [torch.Generator().manual_seed(5)]
    loss, fwd, state = credit_loss(model, batch, CreditSpec())
    router_loss = model.router.read_loss(fwd.attn, fwd.routing, state)
    named = dict(model.named_parameters())
    grads = torch.autograd.grad(router_loss, list(named.values()), allow_unused=True, retain_graph=True)
    for (name, _), g in zip(named.items(), grads):
        if name.startswith("router."):
            assert g is not None and g.abs().max() > 0, name
        else:
            assert g is None or (g == 0).all(), name
    full = torch.autograd.grad(loss, list(named.values()), allow_unused=True, retain_graph=True)
    C = fwd.logits.shape[-1]
    ce = torch.nn.functional.cross_entropy(fwd.logits.reshape(-1, C), batch.targets.reshape(-1))
    ce_only = torch.autograd.grad(ce, list(named.values()), allow_unused=True)
    for (name, _), g, h in zip(named.items(), full, ce_only):
        if not name.startswith("router."):
            assert (g is None and h is None) or torch.allclose(g, h), name


def fake_routing(scores, members, logits, selected):
    """A Routing with only the fields read_loss reads; one head, window of 1."""
    from sims.attention_credit.sparse import Routing

    attend = (selected.to(scores.dtype) @ members) > 0
    attend[..., -1] = True
    attn = torch.softmax(scores.masked_fill(~attend, float("-inf")), -1)
    counts = members.sum(-1)
    return attn, Routing(members, counts, logits, selected, attend, None, None)


def cluster_log_mass(scores, members):
    """l_b = logsumexp of the cluster's scores, (B, 1, Q, K)."""
    return torch.logsumexp(scores[..., None, :] + members.clamp_min(1e-300).log()[:, :, None], -1)


def test_read_loss_is_stationary_at_attention_log_mass_on_every_subset():
    """At r = l + c the gradient is zero whatever was read (Luce): the fixed
    point does not depend on the selection distribution."""
    from sims.attention_credit.credit import CreditState

    gen = torch.Generator().manual_seed(0)
    B, Q, K, per = 64, 3, 6, 4
    T = K * per + 1
    members = torch.nn.functional.one_hot(torch.arange(K).repeat_interleave(per), K).T.double()
    members = torch.nn.functional.pad(members, (0, 1)).expand(B, 1, K, T)
    scores = 3 * torch.randn(B, 1, Q, T, generator=gen)
    target = cluster_log_mass(scores, members)
    logits = (target + torch.randn(B, 1, Q, 1, generator=gen)).requires_grad_()
    selected = torch.rand(B, 1, Q, K, generator=gen) < 0.5
    attn, routing = fake_routing(scores, members, logits, selected)
    state = CreditState(spec=CreditSpec(), tokens=1)
    loss = SparseRouter.read_loss(attn, routing, state)
    (grad,) = torch.autograd.grad(loss, logits)
    assert grad.abs().max() < 1e-12
    # Elsewhere it is not stationary, and the remaining KL is reported.
    off = (target + torch.randn(target.shape, generator=gen)).requires_grad_()
    attn, routing = fake_routing(scores, members, off, selected)
    (grad,) = torch.autograd.grad(SparseRouter.read_loss(attn, routing, state), off)
    assert grad[selected.sum(-1) > 1].abs().max() > 1e-3
    assert state.telemetry["router_fit_by_query"].min() > 0


@pytest.mark.parametrize("explore", [True, False])
def test_explored_read_loss_recovers_attention_ranking_and_greedy_does_not(explore):
    """Free per-row logits trained on reads of 2 of 6 clusters. Sampled reads
    (Gumbel-top-k) recover every cluster's log-mass up to a constant; greedy
    reads never compare a cluster that starts outside the top 2, so a buried
    cluster that attention would favour stays buried."""
    from sims.attention_credit.credit import CreditState

    gen = torch.Generator().manual_seed(1)
    B, K, per = 32, 6, 3
    T = K * per + 1
    members = torch.nn.functional.one_hot(torch.arange(K).repeat_interleave(per), K).T.double()
    members = torch.nn.functional.pad(members, (0, 1)).expand(B, 1, K, T)
    scores = 2 * torch.randn(B, 1, 1, T, generator=gen)
    target = cluster_log_mass(scores, members)
    # Start with each row's best cluster ranked last.
    logits = torch.zeros(B, 1, 1, K)
    logits.scatter_(-1, target.argmax(-1, keepdim=True), -3.0)
    logits.requires_grad_()
    opt = torch.optim.Adam([logits], lr=0.05)
    state = CreditState(spec=CreditSpec(), tokens=1)
    for _ in range(1500):
        noise = -torch.empty(B, 1, 1, K).exponential_(generator=gen).log() if explore else 0.0
        top = (logits.detach() + noise).topk(2, -1).indices
        selected = torch.zeros(B, 1, 1, K, dtype=torch.bool).scatter_(-1, top, True)
        attn, routing = fake_routing(scores, members, logits, selected)
        opt.zero_grad()
        SparseRouter.read_loss(attn, routing, state).backward()
        opt.step()
    r = logits.detach()
    found = (r.argmax(-1) == target.argmax(-1)).double()
    if not explore:
        assert found.max() == 0
        return
    assert found.min() == 1
    # Up to a constant, the router matches the log-mass of every cluster that
    # holds real mass; a cluster far below the top is sampled rarely, so it
    # converges slowly, and it never decides the read.
    near = target > target.amax(-1, keepdim=True) - 2.0
    gap = r - target
    ref = (gap * near).sum(-1, keepdim=True) / near.sum(-1, keepdim=True)
    assert ((gap - ref).abs() * near).max() < 0.05


def test_gumbel_selection_samples_the_router_softmax_and_is_reproducible():
    cfg, model, batch, spec = sparse_setup(seed=19, router="learned", explore="gumbel", top_k=1, temperature=2.0)
    router = model.router
    with torch.no_grad():
        logits = model(batch).routing.logits
        n, hits = 4000, torch.zeros_like(logits)
        router.explore_gens = [torch.Generator().manual_seed(3)]
        first = model(batch).routing.selected
        for _ in range(n - 1):
            hits += model(batch).routing.selected
        hits += first
        router.explore_gens = [torch.Generator().manual_seed(3)]
        assert torch.equal(model(batch).routing.selected, first)  # the same stream gives the same reads
        # Top-1 of Gumbel-perturbed logits is a draw from softmax(logits / temperature).
        expected = torch.softmax(logits / 2.0, -1)
        assert (hits / n - expected).abs().max() < 4 * (0.25 / n) ** 0.5
        # Evaluation reads the deterministic top-k and draws nothing.
        model.eval()
        state = router.explore_gens[0].get_state()
        greedy = model(batch).routing
        assert torch.equal(router.explore_gens[0].get_state(), state)
        assert torch.equal(greedy.selected, torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).bool())
        assert greedy.greedy_answer_selected is None


def test_gumbel_top_k_inclusion_matches_plackett_luce_enumeration():
    import itertools

    cfg, model, batch, spec = sparse_setup(seed=21, router="learned", explore="gumbel", top_k=2)
    router = model.router
    logits = torch.tensor([[1.0, 0.0, -1.0, 2.0, 0.5, -0.5]]).expand(4000, 6).contiguous()
    valid = torch.ones_like(logits, dtype=torch.bool)
    router.members = 1
    router.explore_gens = [torch.Generator().manual_seed(8)]
    pri = router.explore_priority(logits, None, torch.full((4000,), 2), valid)
    picks = torch.zeros(6, dtype=torch.float64)
    top = pri.topk(2, -1).indices
    assert (top[:, 0] != top[:, 1]).all()
    picks.index_add_(0, top.flatten(), torch.ones(top.numel(), dtype=torch.float64))
    w = logits[0].exp()
    exact = torch.zeros(6, dtype=torch.float64)
    for i, j in itertools.permutations(range(6), 2):  # P(first i, then j)
        pr = w[i] / w.sum() * w[j] / (w.sum() - w[i])
        exact[i] += pr
        exact[j] += pr
    se = (exact * (1 - exact) / 4000).sqrt()
    assert ((picks / 4000 - exact).abs() < 4 * se).all()


def test_slot_exploration_keeps_the_greedy_head_and_floors_every_cluster():
    cfg, model, batch, spec = sparse_setup(seed=22, router="learned", explore="slot", top_k=3, explore_floor=0.5)
    router = model.router
    n, K = 20000, 6
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, -30.0, EMPTY_LOGIT]]).expand(n, K).contiguous()
    valid = torch.tensor([True] * 5 + [False]).expand(n, K)
    greedy_rank = torch.arange(K).expand(n, K)
    router.members = 1
    router.explore_gens = [torch.Generator().manual_seed(9)]
    pri = router.explore_priority(logits, greedy_rank, torch.full((n,), 3), valid)
    top = pri.topk(3, -1).indices
    chosen = torch.zeros(n, K, dtype=torch.bool).scatter_(-1, top, True)
    assert chosen[:, :2].all()  # the greedy top k - 1
    assert not chosen[:, 5].any()  # never an empty cluster
    # The third slot: half the router's softmax over the rest, half uniform over them.
    rest = torch.softmax(logits[0, 2:5], -1)
    expected = 0.5 * rest + 0.5 / 3
    got = chosen[:, 2:5].double().mean(0)
    assert ((got - expected).abs() < 4 * (expected * (1 - expected) / n).sqrt()).all()
    assert got[2] > 0.15  # buried 30 nats down, still read about a sixth of the time


def test_exact_router_ranks_by_attention_cluster_log_mass():
    cfg, model, batch, spec = sparse_setup(seed=23, router="exact")
    with torch.no_grad():
        fwd = model(batch)
        dense_scores = fwd.scores.clone()
        model.router = None
        dense = model(batch)
    routing = fwd.routing
    want = cluster_log_mass(dense.scores, routing.members)
    valid = (routing.counts > 0)[:, :, None].expand_as(want)
    assert torch.allclose(routing.logits[valid], want[valid])
    assert not routing.logits.requires_grad


def test_exact_log_mass_does_not_underflow_far_below_the_best_cluster():
    from sims.attention_credit.sparse import cluster_log_mass as exact_log_mass

    K, per = 4, 3
    T = K * per + 1
    members = torch.nn.functional.one_hot(torch.arange(K).repeat_interleave(per), K).T.double()
    members = torch.nn.functional.pad(members, (0, 1))[None, None]
    scores = torch.randn(1, 1, 2, T, generator=torch.Generator().manual_seed(0))
    scores[..., per : 2 * per] -= 300.0  # cluster 1, far below the rest
    scores[..., 2 * per : 3 * per] -= 600.0
    got = exact_log_mass(scores, members, 1)
    want = torch.stack([scores[..., b * per : (b + 1) * per].logsumexp(-1) for b in range(K)], -1)
    assert torch.allclose(got, want)


def test_bound_summary_bounds_every_member_and_trains_only_the_router():
    from sims.attention_credit.sparse import cluster_extremes

    cfg, model, batch, spec = sparse_setup(seed=24, router="learned", summary="bound")
    router = model.router
    loss, fwd, state = credit_loss(model, batch, CreditSpec())
    routing = fwd.routing
    # Recompute every key's router score: the cluster logit is at least the best member's.
    B, T = batch.tokens.shape
    H, dh = model.cfg.n_heads, model.cfg.d_head
    with torch.no_grad():
        x = model.tok_emb(batch.tokens) + model.prev_emb(batch.prev) + model.pos_emb.weight[0, torch.arange(T - 1, -1, -1)]
        xq = model.tok_emb(batch.queries) + model.query_emb[0]
        rq = router.wq(model.ln_q(xq)).view(B, -1, H, dh).transpose(1, 2)
        rk = router.wk(model.ln_k(x)).view(B, T, H, dh).transpose(1, 2)
        key_scores = rq @ rk.transpose(-1, -2) / dh**0.5  # (B, H, Q, T)
        best = key_scores[..., None, :].masked_fill(routing.members[:, :, None] == 0, float("-inf")).amax(-1)
        valid = (routing.counts > 0)[:, :, None].expand_as(best)
        assert (routing.logits[valid] >= best[valid] - 1e-9).all()
        hi, lo = cluster_extremes(rk, routing.members, spec.window)
        assert torch.allclose(hi[routing.counts > 0].amax(), rk[..., :-1, :].amax())
    router_loss = router.read_loss(fwd.attn, routing, state)
    named = dict(model.named_parameters())
    grads = torch.autograd.grad(router_loss, list(named.values()), allow_unused=True)
    for (name, _), g in zip(named.items(), grads):
        if name.startswith("router."):
            assert g is not None and g.abs().max() > 0, name
        else:
            assert g is None or (g == 0).all(), name


def test_utility_target_trains_only_the_router():
    cfg, model, batch, spec = sparse_setup(seed=25, router="learned", target="utility", beta=3.0)
    loss, fwd, state = credit_loss(model, batch, CreditSpec())
    C = fwd.logits.shape[-1]
    ce = torch.nn.functional.cross_entropy(fwd.logits.reshape(-1, C), batch.targets.reshape(-1))
    assert torch.allclose(loss, ce)  # the counterfactual surrogate is zero-valued
    named = dict(model.named_parameters())
    full = torch.autograd.grad(loss, list(named.values()), allow_unused=True, retain_graph=True)
    ce_only = torch.autograd.grad(ce, list(named.values()), allow_unused=True)
    for (name, _), g, h in zip(named.items(), full, ce_only):
        if name.startswith("router."):
            assert g is not None and g.abs().max() > 0, name
        else:
            assert (g is None and h is None) or torch.allclose(g, h), name


def test_hindsight_scores_are_the_label_posterior_on_the_provisional_read():
    """The slot's scores are logsumexp over each cluster of beta A_j(y), with
    A the first-order advantage under the observed label on the greedy top k - 1."""
    cfg, model, batch, spec = sparse_setup(seed=26, explore="hindsight", top_k=3, beta=2.0)
    router = model.router
    with torch.no_grad():
        model.router = SparseRouter(dataclasses.replace(spec, explore="none", top_k=2), model)
        prov = model(batch)
    p = torch.softmax(prov.logits, -1)
    adv = model.label_advantages(prov, p)  # (B, H, Q, C, T)
    B, H, Q, C, T = adv.shape
    a_y = adv.gather(-2, batch.targets[:, None, :, None, None].expand(B, H, Q, 1, T))[..., 0, :]
    want = cluster_log_mass(2.0 * a_y, prov.routing.members)
    model.router = router
    got = router.hindsight_scores(model, batch, *hindsight_inputs(model, batch), prov.routing.members, prov.routing.attend)
    valid = (prov.routing.counts > 0)[:, :, None].expand_as(want)
    centred = lambda x: x - x.masked_fill(~valid, 0).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True)
    assert torch.allclose(centred(got)[valid], centred(want)[valid], atol=1e-8)


def hindsight_inputs(model, batch):
    """xq, q, k, v as the model's forward computes them."""
    captured = {}
    real = model.router.route

    def spy(_model, _batch, xq, qin, kin, q, k, v):
        captured.update(xq=xq, q=q, k=k, v=v)
        return real(_model, _batch, xq, qin, kin, q, k, v)

    model.router.route = spy
    with torch.no_grad():
        model(batch)
    del model.router.route
    return captured["xq"], captured["q"], captured["k"], captured["v"]


def test_hindsight_and_oracle_train_read_the_label_only_in_training():
    cfg, model, batch, spec = sparse_setup(seed=27, router="learned", explore="hindsight", top_k=2, beta=5.0)
    blind = dataclasses.replace(
        batch,
        targets=torch.randint(cfg.n_content, batch.targets.shape, generator=torch.Generator().manual_seed(1)),
        relevant=torch.zeros_like(batch.relevant),
    )
    with torch.no_grad():
        model.eval()
        assert torch.equal(model(batch).routing.attend, model(blind).routing.attend)
        model.train()
        draws = []
        for b in (batch, blind):
            model.router.explore_gens = [torch.Generator().manual_seed(4)]
            draws.append(model(b).routing.attend)
        assert not torch.equal(*draws)  # the label moves the hindsight slot
        model.router = SparseRouter(dataclasses.replace(spec, explore="oracle"), model)
        assert (model(batch).routing.answer_selected == 1).all()
        model.eval()
        assert (model(batch).routing.answer_selected < 1).any()


def test_exploration_uses_no_label_or_answer_information():
    cfg, model, batch, spec = sparse_setup(seed=20, router="learned", explore="gumbel")
    blind = dataclasses.replace(
        batch,
        targets=torch.randint(cfg.n_content, batch.targets.shape, generator=torch.Generator().manual_seed(1)),
        relevant=torch.zeros_like(batch.relevant),
    )
    with torch.no_grad():
        model.router.explore_gens = [torch.Generator().manual_seed(4)]
        ref = model(batch).routing
        model.router.explore_gens = [torch.Generator().manual_seed(4)]
        got = model(blind).routing
    assert torch.equal(ref.attend, got.attend)


def test_sparse_run_records_its_router(tmp_path):
    import json

    from sims.attention_credit.train import TrainConfig, run, sparse_from_args, spec_from_args

    assert sparse_from_args("vanilla", None) is None
    assert sparse_from_args("sparse_cf", 4.0).beta == 4.0
    assert spec_from_args("sparse_cf", 4.0, None) == CreditSpec()
    task = TaskConfig(context_len=24, n_content=8, n_cues=6, n_bindings=2, n_marked=3)
    sparse = SparseSpec(n_clusters=6, top_k=2, router="counterfactual")
    train = TrainConfig(steps=2, eval_every=1, eval_batches=1, eval_batch_size=4, batch_size=4, probe_size=4, threads=1)
    run(task, ModelConfig(d_model=16, n_heads=2), train, CreditSpec(), tmp_path / "r", "sparse_cf", sparse)
    rows = [json.loads(line) for line in (tmp_path / "r" / "metrics.jsonl").read_text().splitlines()]
    assert rows[0]["sparse"] == sparse.to_dict()
    assert "answer_selected" in rows[-1]["retrieve"]
    assert "train_router_answer_rank" in rows[-1]


def test_lock_holds_each_row_at_its_mass_cap():
    from sims.attention_credit.model import lock_loss

    cfg, sampler, model, batch = small_setup(seed=2, decoys=True)
    retrieve = batch.task == TASKS.index("retrieve")
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(200):
        opt.zero_grad()
        lock_loss(model(batch, PRESETS["vanilla"], None), batch, "last", mass_cap=0.6).backward()
        opt.step()
    mass = model(batch, PRESETS["vanilla"], None).attn[:, :, retrieve, -1]
    assert (mass - 0.6).abs().max() < 0.05  # held at the cap, not pushed to 1
    with pytest.raises(ValueError):
        lock_loss(model(batch, PRESETS["vanilla"], None), batch, "last", mass_cap=0.0)


def test_flat_prior_posterior_tends_to_uniform_natural_and_stays_calibrated():
    """tau = 0 at small beta points where uniform_natural does; at any tau the
    calibrated update has zero mean when labels come from the model."""
    from sims.attention_credit.model import fill_calibration

    cfg, sampler, model, batch = small_setup(seed=4)

    def score_grads(spec, targets=None):
        b = batch if targets is None else dataclasses.replace(batch, targets=targets)
        captured = {}

        def hook(grad):
            captured["g"] = grad

        state = CreditState(spec=spec, tokens=b.n_tokens)
        fwd = model(b, spec, state)
        fwd.scores.register_hook(hook)
        loss = torch.nn.functional.cross_entropy(fwd.logits.reshape(-1, fwd.logits.shape[-1]), b.targets.reshape(-1))
        if spec.needs_label_advantages:
            fill_calibration(model, fwd, state, None)
        loss.backward()
        return captured["g"], fwd

    small = dataclasses.replace(PRESETS["posterior_cal_flat"], beta=1e-4)
    flat, _ = score_grads(small)
    natural, _ = score_grads(PRESETS["uniform_natural"])
    cos = torch.nn.functional.cosine_similarity(flat.flatten(), natural.flatten(), dim=0)
    assert cos > 0.999

    half = PRESETS["posterior_cal_half"]
    _, fwd = score_grads(half)
    p = torch.softmax(fwd.logits.detach(), -1)
    mean = 0
    for c in range(p.shape[-1]):
        g, _ = score_grads(half, targets=torch.full_like(batch.targets, c))
        mean = mean + p[..., c][:, None, :, None] * g
    assert mean.abs().max() < 1e-10
    with pytest.raises(ValueError):
        CreditSpec(score_rule="posterior", prior_power=0.5)


def _scout_model(seed=6):
    from sims.attention_credit.scout import Scout

    cfg, sampler, model, batch = small_setup(seed=seed)
    model.scout = Scout(model.cfg.d_model, model.cfg.n_heads, model.cfg.d_head)
    return cfg, sampler, model, batch


def test_scout_with_zero_prediction_is_the_exact_gradient():
    cfg, sampler, model, batch = _scout_model()
    a = torch.softmax(torch.randn(2, 2, 3, cfg.context_len), -1)
    grad_a = torch.randn_like(a)
    state = CreditState(spec=PRESETS["scout"], tokens=7, scout_pred=torch.zeros_like(a))
    exact = score_update(a, grad_a, CreditState(spec=PRESETS["vanilla"], tokens=7))
    assert torch.allclose(score_update(a, grad_a, state), exact)


def test_flat_scout_pull_on_a_key_does_not_depend_on_its_read_weight():
    T = 6
    pred = torch.zeros(1, 1, 1, T)
    pred[..., 2] = 1.0  # the scout expects key 2 to help
    pulls = []
    for buried in (1e-3, 1e-12):
        a = torch.full((1, 1, 1, T), (1 - buried) / (T - 1))
        a[..., 2] = buried
        state = CreditState(spec=PRESETS["scout"], tokens=1, scout_pred=pred)
        exact = score_update(a, torch.zeros_like(a), CreditState(spec=PRESETS["vanilla"], tokens=1))
        pulls.append((score_update(a, torch.zeros_like(a), state) - exact)[..., 2].item())
    assert pulls[0] < 0 and pulls[0] == pytest.approx(pulls[1])  # descent raises key 2's score either way


def test_scout_trains_only_itself_and_fits_advantages():
    from sims.attention_credit.scout import scout_loss

    cfg, sampler, model, batch = _scout_model()
    spec = PRESETS["scout"]
    _, _, state = credit_loss(model, batch, spec)
    assert state.scout_pred is not None and state.keep_advantage
    model.zero_grad()
    loss, _, state = credit_loss(model, batch, spec)
    loss.backward()
    main = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None and not n.startswith("scout.")}
    fit = scout_loss(state.scout_pred, state.advantage)
    fit.backward()
    for n, p in model.named_parameters():
        if n.startswith("scout."):
            assert p.grad is not None and p.grad.abs().sum() > 0
        elif p.grad is not None:
            assert torch.equal(p.grad, main[n]), n  # the fit adds nothing outside the scout
    # The scout can fit a fixed advantage pattern.
    target = state.advantage
    opt = torch.optim.Adam(model.scout.parameters(), lr=0.02)
    first = None
    for _ in range(200):
        opt.zero_grad()
        state = CreditState(spec=spec, tokens=batch.n_tokens)
        model(batch, spec, state)
        err = scout_loss(state.scout_pred, target)
        first = err.item() if first is None else first
        err.backward()
        opt.step()
    assert err.item() < 0.5 * first


def test_scout_lock_phase_matches_vanilla(tmp_path):
    from sims.attention_credit.analyze import load

    task = TaskConfig(context_len=24, n_content=8, n_cues=6, n_bindings=2, n_marked=3, decoys=True)
    model_cfg = ModelConfig(d_model=16, n_heads=2)
    train = TrainConfig(steps=6, lock_steps=4, lock_target="last", eval_every=2, eval_batches=1, eval_batch_size=8,
                        probe_size=4, batch_size=8, threads=1)
    evals = {}
    for rule in ("vanilla", "scout"):
        run(task, model_cfg, train, PRESETS[rule], tmp_path / rule, rule)
        evals[rule] = load(tmp_path / rule)[1]
    for i in range(3):
        assert evals["vanilla"][i]["total_excess"] == evals["scout"][i]["total_excess"]
    assert evals["vanilla"][-1]["total_excess"] != evals["scout"][-1]["total_excess"]  # the pull acts after release
    rank = evals["scout"][-1]["train_scout_answer_rank"]["retrieve"]
    assert 0.0 <= rank <= 1.0
    assert "train_scout_fit" in evals["scout"][-1]


def test_lock_does_not_enter_the_recorded_advantages():
    """The lock's gradient reaches the scores but not the advantages the backward
    records, which the scout is fitted to."""
    from sims.attention_credit.model import lock_loss

    cfg, sampler, model, batch = _scout_model()
    loss, fwd, state = credit_loss(model, batch, PRESETS["vanilla"])
    loss.backward(retain_graph=True)
    plain = state.advantage.clone()
    _, fwd, state = credit_loss(model, batch, PRESETS["vanilla"])
    model.zero_grad()
    (torch.nn.functional.cross_entropy(fwd.logits.reshape(-1, fwd.logits.shape[-1]), batch.targets.reshape(-1))
     + lock_loss(fwd, batch, "last", 0.9)).backward()
    assert torch.allclose(state.advantage, plain)
    assert model.wq.weight.grad.abs().sum() > 0


def test_analyze_fills_fields_a_run_predates():
    from sims.attention_credit.analyze import flat_config

    header = {"rule": "vanilla", "spec": dataclasses.asdict(PRESETS["vanilla"]),
              "task": dataclasses.asdict(TaskConfig()), "model": dataclasses.asdict(ModelConfig()),
              "train": dataclasses.asdict(TrainConfig())}
    del header["spec"]["prior_power"], header["train"]["lock_steps"]
    flat = flat_config(header)
    assert flat["prior_power"] == 1.0 and flat["lock_steps"] == 0


# ---- ensembles: members train as their seeds would alone -------------------

ENSEMBLE_TASK = dict(context_len=40, n_content=8, n_cues=6, n_bindings=2, n_marked=3, decoys=True, local_shortcut=0.5)


def ensemble_train(**overrides):
    return TrainConfig(**{"steps": 6, "eval_every": 3, "eval_batches": 1, "eval_batch_size": 8, "probe_size": 4,
                          "batch_size": 8, "warmup": 2, "threads": 1, **overrides})


def comparable(path):
    """A run's metrics without the fields that legitimately differ: wall time and ensemble membership."""
    import json

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0].pop("ensemble_seeds")
    for row in rows[1:]:
        row.pop("elapsed_s")
    return rows


def assert_rows_close(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            assert_rows_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_rows_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert a == pytest.approx(b, rel=1e-7, abs=1e-9), path
    else:
        assert a == b, path


@pytest.mark.parametrize("rule, train_overrides", [
    ("vanilla", {}),
    ("posterior_cal_s1", {}),  # per-member calibration streams
    ("scout_half", {"lock_steps": 3, "lock_target": "last"}),  # scout, and the lock phase
    ("marg_scores_k32", {}),  # per-member probe-key draws
    ("sparse_regret", {}),  # a regret budget ranked within each member's batch
    ("sparse_cf", {}),
    ("sparse_learn_slot", {}),  # router parameters and per-member exploration streams
    ("sparse_learn_bound_slot", {}),
    ("sparse_learn_gumbel", {}),
    ("sparse_exact_slot", {}),
    ("sparse_learn_hindsight", {}),
    ("sparse_learn_post", {}),  # chunk likelihoods, sliced over rows
    ("sparse_lsa_chunk_half", {}),
    ("sparse_lsa+posterior_cal_s1", {}),
    ("posterior_probe3", {}),
    ("posterior_cal_half_ret", {}),
    ("mix_post_locked", {"lock_steps": 3, "lock_target": "last"}),  # scout, its lock, then distillation
    ("mix_prior", {}),
    ("sparse_lsa+posterior_probe3", {}),  # a posterior credit rule inside the read, with calibration streams
    ("posterior_cal_half_orth_guard", {"lock_steps": 3, "lock_target": "last"}),  # guard moments per member
    ("evaluator_mix", {"lock_steps": 3, "lock_target": "last"}),  # evaluator through the lock, candidate draws
    ("vanilla", {"attn_fisher_damping": 1e-3, "lock_steps": 3, "lock_target": "last"}),  # per-member Fisher factors
    # learned per-member temperatures, the split credit after a lock, and the exact eval path
    ("vanilla", {"lock_steps": 3, "lock_target": "last", "optimizer": "muon",
                 "model": {"qk_norm": True, "qk_scale_learned": True, "qk_credit_scale": 4.0}}),
])
def test_ensemble_members_train_as_their_seeds_would_alone(tmp_path, rule, train_overrides):
    from sims.attention_credit.sparse import SPARSE_PRESETS
    from sims.attention_credit.train import run_ensemble, sparse_from_args, spec_from_args

    task = TaskConfig(**ENSEMBLE_TASK)
    train_overrides = dict(train_overrides)
    model_cfg = ModelConfig(d_model=16, n_heads=2, train_embeddings=False, **train_overrides.pop("model", {}))
    rule, _, credit = rule.partition("+")
    spec = spec_from_args(rule, None, None, credit or None)
    sparse = sparse_from_args(rule, None)
    if sparse is not None:
        sparse = dataclasses.replace(sparse, n_clusters=6, top_k=2, k_min=1, k_max=4)
    if rule == "marg_scores_k32":
        spec = dataclasses.replace(spec, marg_top=4, marg_sample=8)
    train = ensemble_train(**train_overrides)
    seeds = (3, 0, 7)
    finals = run_ensemble(task, model_cfg, train, spec, {s: tmp_path / f"ens{s}" for s in seeds}, rule, sparse)
    assert all(isinstance(f, dict) for f in finals)
    for seed in seeds:
        solo = tmp_path / f"solo{seed}"
        run(task, model_cfg, dataclasses.replace(train, seed=seed), spec, solo, rule, sparse)
        assert_rows_close(comparable(tmp_path / f"ens{seed}" / "metrics.jsonl"), comparable(solo / "metrics.jsonl"))
        ens_probes = torch.load(tmp_path / f"ens{seed}" / "probes.pt")
        solo_probes = torch.load(solo / "probes.pt")
        for step, attn in solo_probes["probe_attn"].items():
            assert torch.allclose(ens_probes["probe_attn"][step].float(), attn.float(), atol=2e-3), step


def test_a_diverging_member_is_frozen_and_the_others_are_untouched(tmp_path, monkeypatch):
    import sims.attention_credit.train as train_mod
    from sims.attention_credit.ensemble import by_member

    task = TaskConfig(**ENSEMBLE_TASK)
    model_cfg = ModelConfig(d_model=16, n_heads=2, train_embeddings=False)
    train = ensemble_train()
    real = train_mod.credit_loss
    calls = {"n": 0}

    def poisoned(model, batch, spec, generators=None):
        loss, fwd, state = real(model, batch, spec, generators)
        calls["n"] += 1
        if calls["n"] >= 2:  # from the second step, member 1's loss is NaN
            loss = loss + float("nan") * by_member(fwd.logits, model.members)[1].sum()
        return loss, fwd, state

    monkeypatch.setattr(train_mod, "credit_loss", poisoned)
    finals = train_mod.run_ensemble(task, model_cfg, train, CreditSpec(), {0: tmp_path / "a", 1: tmp_path / "b"})
    monkeypatch.setattr(train_mod, "credit_loss", real)
    assert isinstance(finals[0], dict)
    assert isinstance(finals[1], FloatingPointError)
    assert not (tmp_path / "b" / "probes.pt").exists()  # an incomplete run is not a result
    run(task, model_cfg, dataclasses.replace(train, seed=0), CreditSpec(), tmp_path / "solo", "custom")
    assert_rows_close(comparable(tmp_path / "a" / "metrics.jsonl"), comparable(tmp_path / "solo" / "metrics.jsonl"))


def test_sweep_trains_seeds_together_and_caps_ensemble_size():
    from sims.attention_credit.sweep import group_jobs

    jobs = [({"rule": r, "seed": s}, f"{r}{s}") for r in ("vanilla", "scout") for s in range(5)]
    groups = group_jobs(jobs, max_members=3)
    assert sorted(len(dirs) for _, dirs in groups) == [2, 2, 3, 3]
    for cfg, dirs in groups:
        assert all(out == f"{cfg['rule']}{seed}" for seed, out in dirs.items())


def test_folded_batches_keep_members_apart():
    from sims.attention_credit.task import Batch

    sampler = TaskSampler(TaskConfig(**ENSEMBLE_TASK))
    a, b = (sampler.sample(4, torch.Generator().manual_seed(s)) for s in (0, 1))
    folded = Batch.fold([a, b])
    assert torch.equal(folded.tokens[:4], a.tokens) and torch.equal(folded.tokens[4:], b.tokens)
    assert torch.equal(folded.task, a.task)


def test_prefetched_batches_are_the_ones_a_loop_would_draw():
    from dataclasses import fields

    from sims.attention_credit.task import Batch
    from sims.attention_credit.train import Prefetcher

    sampler = TaskSampler(TaskConfig(**ENSEMBLE_TASK))
    gens = lambda: [torch.Generator().manual_seed(s) for s in (4, 9)]  # noqa: E731
    loop_gens = gens()
    expected = [Batch.fold([sampler.sample(6, g) for g in loop_gens]) for _ in range(5)]
    pre = Prefetcher(sampler, 6, gens(), steps=5, depth=2)
    got = [pre.next() for _ in range(5)]
    pre.close()
    for a, b in zip(expected, got):
        assert all(torch.equal(getattr(a, f.name), getattr(b, f.name)) for f in fields(Batch))
    early = Prefetcher(sampler, 6, gens(), steps=100, depth=2)
    early.next()
    early.close()  # stops a producer that is blocked on a full queue


# Chunk posteriors (sparse.py, "Chunk posteriors").


def sparse_forward(seed, **spec_overrides):
    cfg, model, batch, spec = sparse_setup(seed=seed, **spec_overrides)
    loss, fwd, state = credit_loss(model, batch, CreditSpec())
    return model, batch, fwd, state, loss


def test_chunk_reads_are_the_head_attending_to_one_chunk_alone():
    from sims.attention_credit import sparse as sp

    model, batch, fwd, _, _ = sparse_forward(30)
    members, window = fwd.routing.members, model.router.spec.window
    reads, log_mass = sp.chunk_reads(fwd.routing.raw_scores, fwd.v.detach(), members, window)
    B, H, K, T = members.shape
    for c in range(K):
        on = members[:, :, c].bool()  # (B, H, T)
        scores = fwd.routing.raw_scores.masked_fill(~on[:, :, None], float("-inf"))
        expect = torch.softmax(scores, -1).nan_to_num(0.0) @ fwd.v
        has = on.any(-1)
        assert torch.allclose(reads[:, :, :, c][has], expect[has])
        assert torch.allclose(log_mass[..., c][has], torch.logsumexp(scores, -1)[has])
        assert (log_mass[..., c][~has] == float("-inf")).all()
        # Joined with the window: the head attending to the cluster and the window together.
        both = on.clone()
        both[..., -window:] = True
        joint = torch.softmax(fwd.routing.raw_scores.masked_fill(~both[:, :, None], float("-inf")), -1) @ fwd.v
        assert torch.allclose(sp.with_window(reads, log_mass)[:, :, :, c], joint)
    local = torch.softmax(fwd.routing.raw_scores[..., -window:], -1) @ fwd.v[:, :, -window:]
    assert torch.allclose(reads[..., -1, :], local)
    # Slicing over rows does not change the result.
    old = sp.CHUNK_READ_ELEMENTS
    sp.CHUNK_READ_ELEMENTS = 1
    try:
        assert torch.equal(sp.chunk_reads(fwd.routing.raw_scores, fwd.v.detach(), members, window)[0], reads)
    finally:
        sp.CHUNK_READ_ELEMENTS = old


def test_chunk_read_logp_replaces_one_head_and_keeps_the_others():
    from sims.attention_credit.sparse import chunk_read_logp, chunk_reads

    model, batch, fwd, _, _ = sparse_forward(31)
    members = fwd.routing.members
    reads, _ = chunk_reads(fwd.routing.raw_scores, fwd.v.detach(), members, 1)
    logp = chunk_read_logp(model, fwd, reads)  # (B, H, Q, K + 1, C)
    B, H, Q, K1, C = logp.shape
    for h in range(H):
        for c in (0, K1 - 1):
            heads = fwd.heads.detach().clone()
            heads[:, h] = reads[:, h, :, c]
            xq = fwd.resid.detach() - fwd.contrib.detach().sum(1)
            resid = xq + model.head_out(heads).sum(1)
            expect = torch.log_softmax(model.readout(resid), -1)
            assert torch.allclose(logp[:, h, :, c], expect, atol=1e-10)


def test_chunk_update_is_the_mixture_likelihood_gradient_and_calibrates():
    from sims.attention_credit.sparse import chunk_update

    gen = torch.Generator().manual_seed(3)
    B, H, Q, K, C = 4, 2, 3, 5, 7
    logits = torch.randn(B, H, Q, K, generator=gen).requires_grad_()
    valid = torch.rand(B, H, Q, K, generator=gen) < 0.8
    valid[..., 0] = True
    loglik = torch.log_softmax(2 * torch.randn(B, H, Q, K, C, generator=gen), -1)
    targets = torch.randint(C, (B, Q), generator=gen)
    p = torch.softmax(torch.randn(B, Q, C, generator=gen), -1)
    log_prior = torch.log_softmax(logits.masked_fill(~valid, float("-inf")), -1)
    ll = loglik.gather(-1, targets[:, None, :, None, None].expand(B, H, Q, K, 1))[..., 0]
    nll = -torch.logsumexp((log_prior + ll).masked_fill(~valid, float("-inf")), -1).sum()
    (grad,) = torch.autograd.grad(nll, logits)
    update, rho = chunk_update(log_prior.detach(), loglik, targets, p, valid, 1.0, calibrated=False)
    assert torch.allclose(update, grad)
    assert (rho[~valid] == 0).all() and torch.allclose(rho.sum(-1), torch.ones(B, H, Q))
    # Calibrated, at any tau: zero mean when y is drawn from p.
    for tau in (1.0, 0.5, 0.0):
        mean = sum(
            p[:, None, :, y, None] * chunk_update(log_prior.detach(), loglik, torch.full((B, Q), y), p, valid, tau, True)[0]
            for y in range(C)
        )
        assert torch.allclose(mean, torch.zeros_like(mean), atol=1e-12)


def test_posterior_target_trains_only_the_router_and_covers_unread_clusters():
    model, batch, fwd, state, loss = sparse_forward(32, router="learned", target="posterior")
    p = torch.softmax(fwd.logits.detach(), -1)
    from sims.attention_credit.sparse import chunk_read_logp, chunk_reads, with_window

    loglik = chunk_read_logp(model, fwd, with_window(*chunk_reads(fwd.routing.raw_scores, fwd.v.detach(), fwd.routing.members, 1)))
    router_loss = model.router.posterior_loss(fwd.routing, loglik, batch, p, state)
    assert router_loss.item() == 0.0  # zero-valued surrogate
    (g_logits,) = torch.autograd.grad(router_loss, fwd.routing.logits, retain_graph=True)
    valid = (fwd.routing.counts > 0)[:, :, None].expand_as(g_logits)
    unread = valid & ~fwd.routing.selected
    assert g_logits[unread].abs().max() > 0  # every cluster gets a target, not only the read ones
    assert (g_logits[~valid] == 0).all()
    named = dict(model.named_parameters())
    grads = torch.autograd.grad(router_loss, list(named.values()), allow_unused=True)
    for (name, _), g in zip(named.items(), grads):
        if name.startswith("router."):
            assert g is not None and g.abs().max() > 0, name
        else:
            assert g is None or (g == 0).all(), name
    assert "router_post_rank_by_query" in state.telemetry and "router_post_mass_by_query" in state.telemetry


def test_chunk_credit_is_the_chunk_mixture_gradient_on_the_read_scores():
    """Uncalibrated, the chunk credit's score gradient equals autograd of
    -log sum_c m_c L_c(y) over the read clusters and the window, with L fixed
    and m attention's mass; unread keys get nothing, and nothing is nan."""
    from sims.attention_credit.sparse import chunk_read_logp, chunk_reads

    model, batch, fwd, state, _ = sparse_forward(33, chunk_credit=1.0, calibration="none", top_k=2)
    routing = fwd.routing
    p = torch.softmax(fwd.logits.detach(), -1)
    loglik = chunk_read_logp(model, fwd, chunk_reads(routing.raw_scores, fwd.v.detach(), routing.members, 1)[0])
    surrogate = model.router.chunk_credit_loss(fwd, loglik, batch, p, state)
    (g,) = torch.autograd.grad(surrogate, fwd.scores, retain_graph=True)
    assert torch.isfinite(g).all()
    assert (g[~routing.attend] == 0).all()

    B, H, Q, K1, C = loglik.shape
    ll = loglik.gather(-1, batch.targets[:, None, :, None, None].expand(B, H, Q, K1, 1))[..., 0]
    a = torch.softmax(fwd.scores, -1)
    comp = torch.cat([routing.members * 1.0, torch.zeros_like(routing.members[:, :, :1])], -2)
    comp[:, :, -1, -1] = 1.0  # the window component
    m = a @ comp.transpose(-1, -2)  # (B, H, Q, K + 1)
    read = torch.cat([routing.selected, torch.ones_like(routing.selected[..., :1])], -1)
    nll = -torch.logsumexp((m.clamp_min(1e-300).log() + ll).masked_fill(~read, float("-inf")), -1)
    (expect,) = torch.autograd.grad(nll.sum() / state.tokens, fwd.scores)
    assert torch.allclose(g, expect, atol=1e-10)


def test_chunk_spec_validation():
    with pytest.raises(ValueError, match="tempered"):
        SparseSpec(router="learned", target="posterior", calibration="none", prior_power=0.5)
    with pytest.raises(ValueError, match="tempered"):
        SparseSpec(prior_power=0.5)  # no posterior to temper
    SparseSpec(chunk_credit=1.0, prior_power=0.5)


def test_posterior_credit_inside_a_sparse_read_gives_unread_keys_nothing():
    cfg, model, batch, spec = sparse_setup(seed=34, top_k=1)
    loss, fwd, state = credit_loss(model, batch, PRESETS["posterior_cal"])
    from sims.attention_credit.credit import posterior

    adv = torch.randn_like(fwd.attn) * 50
    r = posterior(fwd.attn.detach(), adv, 1.0, 0.5, state.read_mask)
    assert (r[~fwd.routing.attend] == 0).all()
    assert torch.allclose(r.sum(-1), torch.ones_like(r[..., 0]))
    fwd.scores.retain_grad()
    loss.backward()
    assert torch.isfinite(fwd.scores.grad).all()


def test_sparse_credit_args():
    from sims.attention_credit.train import spec_from_args

    assert spec_from_args("sparse_lsa", 2.0, None) == CreditSpec()
    spec = spec_from_args("sparse_lsa", 2.0, None, "posterior_cal_half", 3.0)
    assert spec == dataclasses.replace(PRESETS["posterior_cal_half"], beta=3.0)
    with pytest.raises(ValueError, match="sparse"):
        spec_from_args("vanilla", None, None, "posterior_cal")


def test_chunk_credit_is_off_during_the_lock(tmp_path):
    """The lock phase trains every arm with the exact rule, so a run locked for
    all its steps is the same with or without chunk credit."""
    import json

    from sims.attention_credit.sparse import SPARSE_PRESETS

    task = TaskConfig(**ENSEMBLE_TASK)
    model_cfg = ModelConfig(d_model=16, n_heads=2, train_embeddings=False)
    train = ensemble_train(lock_steps=6, lock_target="last")
    evals = {}
    for rule in ("sparse_lsa", "sparse_lsa_chunk"):
        sparse = dataclasses.replace(SPARSE_PRESETS[rule], n_clusters=6, top_k=2)
        run(task, model_cfg, train, CreditSpec(), tmp_path / rule, rule, sparse)
        rows = [json.loads(line) for line in (tmp_path / rule / "metrics.jsonl").read_text().splitlines()]
        evals[rule] = [r["total_excess"] for r in rows if r.get("kind") == "eval"]
    assert evals["sparse_lsa"] == evals["sparse_lsa_chunk"]


def test_sparse_credit_telemetry_is_finite_in_float32():
    """Unread keys hold exactly zero posterior mass; their log must not reach
    the lift (float32 cannot hold the old 1e-300 floor)."""
    torch.set_default_dtype(torch.float32)
    cfg, model, batch, spec = sparse_setup(seed=35, top_k=1)
    for rule in ("vanilla", "posterior_cal"):
        _, _, state = credit_loss(model, batch, PRESETS[rule])
        for key, value in state.telemetry.items():
            assert torch.isfinite(value).all(), (rule, key)



def test_probe_bonus_is_label_uncertainty_and_keeps_the_rule_zero_mean():
    """The probe adds kappa * sqrt(Var_{y~p} A_j(y)) to the credit's log-prior;
    the expected calibration then makes the update's mean under p exactly zero,
    so the probe decides which keys are tested, not where a calibrated model sits."""
    from sims.attention_credit.credit import posterior
    from sims.attention_credit.model import fill_calibration

    cfg, sampler, model, batch = small_setup(seed=40)
    spec = PRESETS["posterior_probe3"]
    state = CreditState(spec=spec, tokens=batch.n_tokens, relevant=batch.relevant, task=batch.task)
    fwd = model(batch, spec, state)
    fill_calibration(model, fwd, state, None)
    p = torch.softmax(fwd.logits.detach(), -1)
    adv = model.label_advantages(fwd, p)  # (B, H, Q, C, T)
    sigma = (p[:, None, :, :, None] * adv.square()).sum(-2).sqrt()
    assert torch.allclose(state.probe, spec.probe_bonus * sigma)
    a = fwd.attn.detach()
    r = posterior(a[..., None, :], adv, spec.beta, spec.prior_power, None, state.probe)  # every label
    mean_update = state.baseline - (p[:, None, :, :, None] * r).sum(-2)
    assert torch.allclose(mean_update, torch.zeros_like(mean_update), atol=1e-12)
    assert "probe_answer_gain_by_query" in state.telemetry
    # Without the bonus the prior is the read's alone.
    plain = posterior(a[..., None, :], adv, spec.beta, spec.prior_power)
    assert not torch.allclose(plain, r)


def test_probe_bonus_needs_the_expected_calibration():
    with pytest.raises(ValueError, match="probe_bonus"):
        CreditSpec(score_rule="posterior", calibration="sampled", prior_power=0.5, probe_bonus=1.0)
    with pytest.raises(ValueError, match="probe_bonus"):
        CreditSpec(score_rule="posterior", probe_bonus=1.0)



def mixture_setup(seed, **spec_overrides):
    from sims.attention_credit.mixture import MixtureScout

    cfg, sampler, model, batch = small_setup(seed)
    model.mixture = MixtureScout(model, cfg.n_content)
    spec = dataclasses.replace(PRESETS["mix_post"], **spec_overrides)
    return model, batch, spec


def test_mixture_scout_trains_itself_and_distillation_trains_only_attention():
    from sims.attention_credit.mixture import distill_loss, mixture_terms

    model, batch, spec = mixture_setup(41)
    state = CreditState(spec=spec, tokens=batch.n_tokens, relevant=batch.relevant, task=batch.task)
    fwd = model(batch, spec, state)
    mix, post = mixture_terms(state.mix_log_prior, state.mix_loglik, batch.targets, 1)
    # The scout's loss is the exact mixture likelihood over every key.
    ll = state.mix_loglik.gather(-1, batch.targets[:, :, None, None].expand(*state.mix_loglik.shape[:-1], 1))[..., 0]
    expect = -torch.log((state.mix_log_prior.exp() * ll.exp()).sum(-1)).mean()
    assert torch.allclose(mix, expect)
    assert torch.allclose(post.sum(-1), torch.ones_like(post[..., 0]))
    named = dict(model.named_parameters())
    for loss, owner in ((mix, "mixture."), (distill_loss(fwd.scores, post, 1), None)):
        grads = torch.autograd.grad(loss, list(named.values()), allow_unused=True, retain_graph=True)
        for (name, _), g in zip(named.items(), grads):
            touched = g is not None and g.abs().max() > 0
            if owner is not None:
                assert not touched or name.startswith(owner), name
                assert touched or not name.startswith("mixture.wk"), name  # the prior learns
            else:
                assert not (touched and name.startswith("mixture.")), name
        if owner is None:
            assert dict(zip(named, grads))["wq.weight"].abs().max() > 0
    # Distillation's score gradient is (softmax - target) / rows, on head 0 only.
    scores = fwd.scores.detach().requires_grad_()
    (g,) = torch.autograd.grad(distill_loss(scores, post, 1), scores)
    rows = post.shape[0] * post.shape[1]
    assert torch.allclose(g[:, 0], (torch.softmax(scores[:, 0], -1) - post) / rows)
    assert (g[:, 1:] == 0).all()


def test_lock_loss_on_matches_the_attention_lock():
    from sims.attention_credit.model import lock_loss, lock_loss_on

    cfg, sampler, model, batch = small_setup(42, decoys=True)
    fwd = model(batch)
    retrieve = batch.task == TASKS.index("retrieve")
    for target in ("last", "decoy"):
        # The form before the refactor: the probability-domain mass, clamped.
        if target == "decoy":
            mask = batch.decoy[:, None, retrieve]
        else:
            mask = torch.zeros(fwd.scores.shape[-1], dtype=torch.bool)
            mask[-1] = True
        mass = (torch.softmax(fwd.scores, -1)[:, :, retrieve] * mask).sum(-1)
        old = (mass.clamp_min(1e-30).log() - torch.log(torch.tensor(0.9))).square().mean()
        assert torch.allclose(lock_loss(fwd, batch, target, 0.9), old)
        assert torch.allclose(lock_loss_on(torch.log_softmax(fwd.scores, -1), batch, target, 0.9, 1), old)


def test_mixture_scout_leaves_the_lock_unchanged(tmp_path):
    """Distillation is off during the lock and the scout is never read, so a run
    locked for all its steps reads the same with or without the scout."""
    import json

    task = TaskConfig(**ENSEMBLE_TASK)
    model_cfg = ModelConfig(d_model=16, n_heads=2, train_embeddings=False)
    train = ensemble_train(lock_steps=6, lock_target="last")
    evals = {}
    for rule in ("vanilla", "mix_post", "mix_post_locked"):
        run(task, model_cfg, train, PRESETS[rule], tmp_path / rule, rule)
        rows = [json.loads(line) for line in (tmp_path / rule / "metrics.jsonl").read_text().splitlines()]
        evals[rule] = [r["total_excess"] for r in rows if r.get("kind") == "eval"]
    assert evals["vanilla"] == evals["mix_post"] == evals["mix_post_locked"]


def test_credit_tasks_gates_the_rule_by_query():
    cfg, sampler, model, batch = small_setup(43)
    spec = PRESETS["posterior_cal_half_ret"]
    state = CreditState(spec=spec, tokens=batch.n_tokens, relevant=batch.relevant, task=batch.task)
    gen = torch.Generator().manual_seed(0)
    a = torch.softmax(torch.randn(5, 2, batch.queries.shape[1], 24, generator=gen), -1)
    grad_a = torch.randn(a.shape, generator=gen)
    state.baseline = torch.softmax(torch.randn(a.shape, generator=gen), -1)
    out = score_update(a, grad_a, state)
    full = score_update(a, grad_a, dataclasses.replace(state, spec=dataclasses.replace(spec, credit_tasks="all")))
    exact = a * (grad_a - (a * grad_a).sum(-1, keepdim=True))
    ret = batch.task == TASKS.index("retrieve")
    assert ret.any() and (~ret).any()
    assert torch.equal(out[:, :, ret], full[:, :, ret])
    assert torch.equal(out[:, :, ~ret], exact[:, :, ~ret])



def test_temperature_orthogonal_removes_only_the_scale_component():
    from sims.attention_credit.credit import temperature_orthogonal

    gen = torch.Generator().manual_seed(11)
    scores = torch.randn(3, 2, 4, 30, generator=gen)
    exact = torch.randn(scores.shape, generator=gen)
    exact = exact - exact.mean(-1, keepdim=True)
    x = torch.randn(scores.shape, generator=gen)
    x = x - x.mean(-1, keepdim=True)
    s = scores - scores.mean(-1, keepdim=True)
    out = temperature_orthogonal(exact + x, exact, scores)
    # The departure keeps no component along the centred scores, and stays zero-sum.
    assert torch.allclose(((out - exact) * s).sum(-1), torch.zeros(()), atol=1e-5)
    assert torch.allclose((out - exact).sum(-1), torch.zeros(()), atol=1e-5)
    # A departure along the scores vanishes; one orthogonal to them is kept whole.
    assert torch.allclose(temperature_orthogonal(exact + 2.5 * s, exact, scores), exact, atol=1e-5)
    perp = x - ((x * s).sum(-1, keepdim=True) / (s * s).sum(-1, keepdim=True)) * s
    assert torch.allclose(temperature_orthogonal(exact + perp, exact, scores), exact + perp, atol=1e-5)


def test_credit_orth_leaves_each_heads_scale_to_the_exact_gradient():
    """The derivative of the loss along W_q -> (1 + eps) W_q of one head is
    sum over rows <d_scores, s>; under credit_orth it equals the exact rule's."""
    cfg, sampler, model, batch = small_setup(44, decoys=True)
    grads = {}
    for name in ("vanilla", "posterior_cal_half", "posterior_cal_half_orth"):
        model.zero_grad()
        loss, fwd, state = credit_loss(model, batch, PRESETS[name])
        fwd.scores.retain_grad()
        loss.backward()
        grads[name] = (fwd.scores.grad, fwd.scores.detach())
    def scale(name):
        g, s = grads[name]
        return (g * (s - s.mean(-1, keepdim=True))).sum(dim=(0, 2, 3))  # per head
    assert torch.allclose(scale("posterior_cal_half_orth"), scale("vanilla"), rtol=1e-4, atol=1e-7)
    assert not torch.allclose(scale("posterior_cal_half"), scale("vanilla"), rtol=1e-2)


def test_evaluator_trains_values_and_readout_only():
    """The single-read loss reaches the values, W_o and the readout, never the
    scores; the restricted mixture reaches the scores only."""
    cfg, sampler, model, batch = small_setup(45, decoys=True)
    from sims.attention_credit.model import evaluator_terms

    for emb in (model.tok_emb.weight, model.prev_emb.weight, model.pos_emb.weight, model.query_emb):
        emb.requires_grad_(False)  # as the sweeps run it; trainable embeddings also feed the keys

    def touched(spec, aux_credit):
        model.zero_grad()
        fwd = model(batch)
        state = CreditState(spec=short(spec), tokens=batch.n_tokens, relevant=batch.relevant, task=batch.task)
        evaluator_terms(model, fwd, batch, state, None, aux_credit).backward()
        return {n for n, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}

    single = touched(PRESETS["evaluator"], aux_credit=True)
    assert {"wv.weight", "wo.weight", "unembed.weight"} <= single
    assert not single & {"wq.weight", "wk.weight", "ln_q.weight", "ln_k.weight"}
    both = touched(PRESETS["evaluator_mix"], aux_credit=True)
    assert {"wq.weight", "wk.weight"} <= both
    # The mixture adds nothing but the scores' parameters.
    assert both - single <= {"wq.weight", "wk.weight", "ln_q.weight", "ln_q.bias", "ln_k.weight", "ln_k.bias"}
    assert touched(PRESETS["evaluator_mix"], aux_credit=False) == single


def test_evaluator_telemetry_and_validation():
    cfg, sampler, model, batch = small_setup(46, decoys=True)
    loss, fwd, state = credit_loss(model, batch, short(PRESETS["evaluator"]))
    for key in ("eval_answer_gain_by_query", "eval_answer_recall_by_query"):
        x = state.telemetry[key]
        assert x.shape == (1, batch.queries.shape[1]) and torch.isfinite(x).all()
    assert ((state.telemetry["eval_answer_recall_by_query"] >= 0) & (state.telemetry["eval_answer_recall_by_query"] <= 1)).all()
    with pytest.raises(ValueError, match="exceed the context"):
        credit_loss(model, batch, PRESETS["evaluator"])
    with pytest.raises(ValueError, match="needs the evaluator"):
        CreditSpec(eval_mix=1.0)
    with pytest.raises(ValueError, match="credit_orth"):
        CreditSpec(credit_orth=True)


def test_eval_mix_is_off_during_the_lock(tmp_path):
    """The evaluator trains through the lock (it never moves attention); its
    score term waits for release, so a run locked throughout is the same with
    or without it."""
    import json

    task = TaskConfig(**ENSEMBLE_TASK)
    model_cfg = ModelConfig(d_model=16, n_heads=2, train_embeddings=False)
    train = ensemble_train(lock_steps=6, lock_target="last")
    evals = {}
    for rule in ("vanilla", "evaluator", "evaluator_mix"):
        run(task, model_cfg, train, PRESETS[rule], tmp_path / rule, rule)
        rows = [json.loads(line) for line in (tmp_path / rule / "metrics.jsonl").read_text().splitlines()]
        evals[rule] = [r["total_excess"] for r in rows if r.get("kind") == "eval"]
    assert evals["evaluator"] == evals["evaluator_mix"]
    assert evals["evaluator"] != evals["vanilla"]


def test_evaluator_refuses_trainable_embeddings(tmp_path):
    task = TaskConfig(**ENSEMBLE_TASK)
    with pytest.raises(ValueError, match="frozen embeddings"):
        run(task, ModelConfig(d_model=16, n_heads=2), ensemble_train(), PRESETS["evaluator"], tmp_path / "x", "evaluator")


def test_guarded_rule_backpropagates_the_exact_gradient_and_keeps_the_departure():
    cfg, sampler, model, batch = small_setup(47, decoys=True)
    grads, states = {}, {}
    for name in ("vanilla", "posterior_cal_half_orth", "posterior_cal_half_orth_guard"):
        model.zero_grad()
        loss, fwd, state = credit_loss(model, batch, PRESETS[name])
        fwd.scores.retain_grad()
        loss.backward()
        grads[name], states[name] = fwd.scores.grad.clone(), state
    assert torch.allclose(grads["posterior_cal_half_orth_guard"], grads["vanilla"], atol=1e-7)
    departure = states["posterior_cal_half_orth_guard"].departure
    assert torch.allclose(grads["vanilla"] + departure, grads["posterior_cal_half_orth"], atol=1e-6)
    # Telemetry still describes the rule, not the exact gradient it now returns.
    for key in ("answer_share_by_query", "answer_adv_rank_by_query"):
        assert torch.allclose(states["posterior_cal_half_orth_guard"].telemetry[key],
                              states["posterior_cal_half_orth"].telemetry[key])


def test_level_set_guard_steps_orthogonal_to_the_exact_momentum():
    from sims.attention_credit.guard import LevelSetGuard
    from sims.attention_credit.optim import build_optimizer

    cfg, sampler, model, batch = small_setup(48, decoys=True)
    for emb in (model.tok_emb.weight, model.prev_emb.weight, model.pos_emb.weight, model.query_emb):
        emb.requires_grad_(False)
    opt = build_optimizer(model, "adamw", 1e-3, 0.0)
    guard = LevelSetGuard(model, betas=(0.9, 0.95))
    alive = torch.ones(1, dtype=torch.bool)
    for _ in range(3):
        opt.zero_grad()
        loss, fwd, state = credit_loss(model, batch, PRESETS["posterior_cal_half_guard"])
        loss.backward(retain_graph=True)
        departure = guard.departure_grads(fwd.scores, state.departure)
        assert any(g.abs().sum() > 0 for g in departure)
        opt.step()
        before = [p.detach().clone() for p, _ in guard.params]
        removed = guard.step(departure, opt, 1e-3, alive)
        assert ((removed >= 0) & (removed <= 1)).all()
        for (p, blocks), b in zip(guard.params, before):
            step = (p.detach() - b).reshape(blocks)
            ref = opt.momentum(p).reshape(blocks)
            # Zero first-order change of the loss along the exact momentum, per block.
            assert torch.allclose((step * ref).sum(-1), torch.zeros(()), atol=1e-9 * (1 + ref.abs().max().item()))
    with pytest.raises(ValueError, match="credit_guard"):
        CreditSpec(credit_guard=True)


def test_guard_runs_end_to_end_and_is_off_during_the_lock(tmp_path):
    import json

    task = TaskConfig(**ENSEMBLE_TASK)
    model_cfg = ModelConfig(d_model=16, n_heads=2, train_embeddings=False)
    locked = ensemble_train(lock_steps=6, lock_target="last")
    evals = {}
    for rule in ("vanilla", "posterior_cal_half_orth_guard"):
        run(task, model_cfg, locked, PRESETS[rule], tmp_path / rule, rule)
        rows = [json.loads(line) for line in (tmp_path / rule / "metrics.jsonl").read_text().splitlines()]
        evals[rule] = [r["total_excess"] for r in rows if r.get("kind") == "eval"]
    assert evals["vanilla"] == evals["posterior_cal_half_orth_guard"]
    out = tmp_path / "free"
    run(task, model_cfg, ensemble_train(), PRESETS["posterior_cal_half_orth_guard"], out, "g")
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    last = [r for r in rows if r.get("kind") == "eval"][-1]
    assert 0 <= last["train_guard_removed"]["retrieve"] <= 1


def test_qk_norm_fixes_the_logit_range_and_ignores_projection_scale():
    cfg, sampler, model, batch = small_setup(model_cfg=MODDED)
    scores = model(batch).scores
    assert scores.abs().max() <= MODDED.qk_logit_max * (1 + 1e-5)
    with torch.no_grad():
        model.wq.weight.mul_(7.0)
        model.wk.weight.mul_(0.2)
    # Up to the RMS norm's eps.
    assert torch.allclose(model(batch).scores, scores, atol=1e-4)


def test_modded_options_leave_the_plain_init_unchanged():
    def build(model_cfg):
        return CreditSim(40, 8, 24, model_cfg, seeds=(5,))

    plain, modded = build(ModelConfig(d_model=16, n_heads=2)), build(MODDED)
    gated = dict(modded.named_parameters())
    for name, p in plain.named_parameters():
        assert torch.equal(p, gated[name]), name
    assert gated["head_gate.weight"].abs().max() == 0 and gated["head_gate.bias"].abs().max() == 0


@pytest.mark.parametrize("mode", ["full", "credit", "evaluator"])
def test_gated_counterfactual_is_the_head_reading_one_key(mode, monkeypatch):
    import sims.attention_credit.model as model_mod

    cfg, sampler, model, batch = small_setup(seed=2, model_cfg=MODDED)
    with torch.no_grad():
        model.head_gate.weight.normal_(0, 0.5)  # a non-trivial gate
    fwd = model(batch, CreditSpec(), CreditState(spec=CreditSpec(), tokens=batch.n_tokens))
    cf = model.counterfactual_logp(fwd, batch.targets, mode)  # modes differ in gradients only
    h, j = 1, 5
    orig = model_mod.CreditSoftmax.apply

    def one_hot(scores, state):
        a = orig(scores, state).clone()
        a[:, h] = 0.0
        a[:, h, :, j] = 1.0
        return a

    monkeypatch.setattr(model_mod.CreditSoftmax, "apply", one_hot)
    f2 = model(batch, CreditSpec(), CreditState(spec=CreditSpec(), tokens=batch.n_tokens))
    logp = torch.log_softmax(f2.logits, -1).gather(-1, batch.targets[..., None])[..., 0]
    assert torch.allclose(cf[:, h, :, j], logp, atol=1e-5)


def test_polar_factor_is_orthogonal_and_muon_members_stay_apart():
    from sims.attention_credit.optim import EnsembleMuon, polar

    x = torch.randn(3, 8, 20, dtype=torch.float64)
    o = polar(x)
    sv = torch.linalg.svdvals(o)
    assert (sv > 0.6).all() and (sv < 1.3).all()  # the cascade's band, not exact orthogonality
    assert torch.allclose(polar(x.mT), o.mT)
    w = torch.nn.Parameter(torch.randn(2, 8, 20, dtype=torch.float64))
    opt = EnsembleMuon([w], lr=0.1)
    before = w.detach().clone()
    w.grad = torch.randn_like(w)
    w.grad[1] = 0.0  # a dead member
    opt.step()
    assert torch.equal(w[1], before[1])
    rms = (w[0] - before[0]).square().mean().sqrt()
    assert 0.1 * 0.2 * 0.6 < rms < 0.1 * 0.2 * 1.3  # RMS-matched to a typical Adam step


def test_muon_split_puts_projections_on_muon_and_the_rest_on_adam():
    from sims.attention_credit.optim import EnsembleMuon, build_optimizer

    model = small_setup(model_cfg=MODDED)[2]
    opt = build_optimizer(model, "muon", 1e-3, 0.0)
    muon = {id(p) for o in opt.opts if isinstance(o, EnsembleMuon) for g in o.param_groups for p in g["params"]}
    names = {n for n, p in model.named_parameters() if id(p) in muon}
    assert names == {"wq.weight", "wk.weight", "wv.weight", "wo.weight", "mlp.1.weight", "mlp.3.weight"}
    assert sum(len(g["params"]) for g in opt.param_groups) == sum(1 for p in model.parameters() if p.requires_grad)
    with pytest.raises(ValueError, match="optimizer"):
        build_optimizer(model, "sgd", 1e-3, 0.0)


def test_level_set_guard_under_muon_steps_orthogonal_to_its_momentum():
    from sims.attention_credit.guard import LevelSetGuard
    from sims.attention_credit.optim import build_optimizer

    cfg, sampler, model, batch = small_setup(48, model_cfg=MODDED, decoys=True)
    for emb in (model.tok_emb.weight, model.prev_emb.weight, model.pos_emb.weight, model.query_emb):
        emb.requires_grad_(False)
    opt = build_optimizer(model, "muon", 1e-3, 0.0)
    guard = LevelSetGuard(model, betas=(0.9, 0.95))
    alive = torch.ones(1, dtype=torch.bool)
    for _ in range(3):
        opt.zero_grad()
        loss, fwd, state = credit_loss(model, batch, PRESETS["posterior_cal_half_guard"])
        loss.backward(retain_graph=True)
        departure = guard.departure_grads(fwd.scores, state.departure)
        opt.step()
        before = [p.detach().clone() for p, _ in guard.params]
        guard.step(departure, opt, 1e-3, alive)
        for (p, blocks), b in zip(guard.params, before):
            step = (p.detach() - b).reshape(blocks)
            ref = opt.momentum(p).reshape(blocks)
            assert torch.allclose((step * ref).sum(-1), torch.zeros(()), atol=1e-9 * (1 + ref.abs().max().item()))


@pytest.mark.parametrize("rule", ["vanilla", "posterior_cal_half_orth_guard"])
def test_modded_ensemble_members_train_as_their_seeds_would_alone(tmp_path, rule):
    from sims.attention_credit.train import run_ensemble

    task = TaskConfig(**ENSEMBLE_TASK)
    model_cfg = ModelConfig(d_model=16, n_heads=2, train_embeddings=False, qk_norm=True, head_gate=True)
    train = ensemble_train(optimizer="muon", lock_steps=3, lock_target="last")
    seeds = (3, 0)
    finals = run_ensemble(task, model_cfg, train, PRESETS[rule], {s: tmp_path / f"ens{s}" for s in seeds}, rule)
    assert all(isinstance(f, dict) for f in finals)
    for seed in seeds:
        solo = tmp_path / f"solo{seed}"
        run(task, model_cfg, dataclasses.replace(train, seed=seed), PRESETS[rule], solo, rule)
        assert_rows_close(comparable(tmp_path / f"ens{seed}" / "metrics.jsonl"), comparable(solo / "metrics.jsonl"))


def test_sparse_runs_refuse_the_modded_attention(tmp_path):
    from sims.attention_credit.train import run_ensemble, sparse_from_args

    task = TaskConfig(**ENSEMBLE_TASK)
    for over in ({"qk_norm": True}, {"head_gate": True}):
        model_cfg = ModelConfig(d_model=16, n_heads=2, train_embeddings=False, **over)
        with pytest.raises(ValueError, match="plain attention"):
            run_ensemble(task, model_cfg, ensemble_train(), PRESETS["vanilla"], {0: tmp_path / str(over)}, "s",
                         sparse_from_args("sparse_regret", None))


def test_belief_jacobian_is_the_autograd_derivative_of_log_p():
    cfg, sampler, model, batch = small_setup(seed=7, model_cfg=MODDED)
    fwd = model(batch)
    p = torch.softmax(fwd.logits.detach(), -1)
    jac = fwd.attn.detach()[..., None, :] * model.label_advantages(fwd, p)  # (B, H, Q, C, T)
    # d log p(y) / d s for row (b, q), head h, label y, from autograd.
    b, h, q, y = 1, 0, 2, 3
    s = fwd.scores.detach().clone().requires_grad_(True)
    import sims.attention_credit.model as model_mod

    orig = model_mod.CreditSoftmax.apply
    try:
        model_mod.CreditSoftmax.apply = lambda scores, state: torch.softmax(torch.where(
            torch.arange(scores.shape[1]).view(1, -1, 1, 1) == h, s, scores), -1)
        out = model(batch, CreditSpec(), CreditState(spec=CreditSpec(), tokens=batch.n_tokens))
    finally:
        model_mod.CreditSoftmax.apply = orig
    logp = torch.log_softmax(out.logits, -1)[b, q, y]
    (grad,) = torch.autograd.grad(logp, s)
    assert torch.allclose(grad[b, h, q], jac[b, h, q, y], atol=1e-6)


def test_max_mass_cap_bounds_one_keys_mass_against_orthogonal_keys():
    import math

    cfg = ModelConfig(d_model=16, n_heads=2, qk_norm=True, qk_max_mass=0.9)
    for T in (128, 512, 2048):
        cap = cfg.qk_cap(T)
        assert math.isclose(math.exp(cap) / (math.exp(cap) + T - 1), 0.9)
    assert ModelConfig(d_model=16, n_heads=2, qk_norm=True).qk_cap(2048) == 8.32
    with pytest.raises(ValueError, match="qk_max_mass"):
        ModelConfig(qk_max_mass=0.9)


def test_attention_fisher_factors_are_exact_for_one_row():
    from sims.attention_credit.natural import AttentionFisher

    cfg, sampler, model, batch = small_setup(seed=8)
    per_query = ("queries", "targets", "p_star", "clean", "relevant", "decoy")
    one = dataclasses.replace(
        batch, tokens=batch.tokens[:1], prev=batch.prev[:1], task=batch.task[:1],
        **{name: getattr(batch, name)[:1, :1] for name in per_query},
    )
    fwd = model(one)
    fisher = AttentionFisher(model, damping=1e-3)
    fisher.observe(fwd)
    H, dh = model.cfg.n_heads, model.cfg.d_head
    a = fwd.attn.detach()[0, :, 0]  # (H, T)
    for name, lin, left, right in (("k", model.wk, "k_left", "k_right"), ("q", model.wq, "q_left", "q_right")):
        prefix = "wk" if name == "k" else "wq"

        def scores_of(w, prefix=prefix):
            out = torch.func.functional_call(model, {f"{prefix}.weight": w}, (one,))
            return out.scores[0, :, 0]  # (H, T)

        jac = torch.autograd.functional.jacobian(scores_of, lin.weight.detach().clone())  # (H, T, 1, H*dh, d)
        for h in range(H):
            j = jac[h, :, 0, h * dh:(h + 1) * dh].reshape(a.shape[1], -1)  # (T, dh * d)
            fs = torch.diag(a[h]) - a[h, :, None] * a[h, None, :]
            exact = j.T @ fs @ j
            kfac = torch.kron(fisher.factors[left][0, h].contiguous(), fisher.factors[right][0, h].contiguous())
            assert torch.allclose(exact, kfac, atol=1e-9 * (1 + exact.abs().max().item())), (name, h)


def test_attention_fisher_preconditions_after_the_lock_only(tmp_path):
    import json

    task = TaskConfig(**ENSEMBLE_TASK)
    model_cfg = ModelConfig(d_model=16, n_heads=2, train_embeddings=False)
    evals = {}
    for damping in (0.0, 1e-3):
        out = tmp_path / str(damping)
        run(task, model_cfg, ensemble_train(lock_steps=3, lock_target="last", attn_fisher_damping=damping),
            PRESETS["vanilla"], out, "v")
        rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        evals[damping] = [r["total_excess"] for r in rows if r.get("kind") == "eval"]
    assert evals[0.0][:2] == evals[1e-3][:2]  # through the release eval
    assert evals[0.0][2:] != evals[1e-3][2:]
    with pytest.raises(ValueError, match="plain scores"):
        run(task, MODDED, ensemble_train(attn_fisher_damping=1e-3), PRESETS["vanilla"], tmp_path / "m", "m")


SPLIT = dict(d_model=16, n_heads=2, qk_norm=True, qk_scale_learned=True)


def _split_grads(model, batch):
    model.zero_grad()
    loss, _, _ = credit_loss(model, batch, PRESETS["vanilla"])
    loss.backward()
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_split_temperature_is_exact_at_the_reference():
    cfg, sampler, exact_model, batch = small_setup(model_cfg=ModelConfig(**SPLIT))
    split_model = CreditSim(sampler.vocab.size, cfg.n_content, cfg.context_len,
                            ModelConfig(**SPLIT, qk_credit_scale=exact_model.qk_cap), seeds=(0,))
    split_model.load_state_dict(exact_model.state_dict())
    with torch.no_grad():
        for m in (exact_model, split_model):
            m.qk_log_scale.zero_()  # beta_h = cap = the reference
    exact, split = _split_grads(exact_model, batch), _split_grads(split_model, batch)
    assert exact.keys() == split.keys()
    for name in exact:
        torch.testing.assert_close(split[name], exact[name], rtol=1e-5, atol=1e-7, msg=name)


def test_split_temperature_keeps_the_exact_temperature_gradient_and_lifts_buried_keys():
    cfg, sampler, exact_model, batch = small_setup(model_cfg=ModelConfig(**SPLIT))
    split_model = CreditSim(sampler.vocab.size, cfg.n_content, cfg.context_len,
                            ModelConfig(**SPLIT, qk_credit_scale=2.0), seeds=(0,))
    split_model.load_state_dict(exact_model.state_dict())
    with torch.no_grad():
        for m in (exact_model, split_model):
            m.qk_log_scale.fill_(1.0)  # beta_h = e * cap, much sharper than the reference 2
    exact, split = _split_grads(exact_model, batch), _split_grads(split_model, batch)
    # The temperature and everything downstream of the read are exact; only the
    # parameters behind the cosines (projections, their norms, embeddings) differ.
    for name in exact:
        if not name.startswith(("qk_log_scale", "wv", "wo", "ln_v", "unembed", "mlp")):
            continue
        torch.testing.assert_close(split[name], exact[name], rtol=1e-5, atol=1e-7, msg=name)
    assert not torch.allclose(split["wk.weight"], exact["wk.weight"])
    # Per row, the cosines' credit is beta_h * e (A - e.A): a key's share of it is
    # its reference mass, not its read mass.
    fwd = split_model(batch)
    cos = fwd.scores.detach() / (split_model.qk_cap * torch.e)
    a, e = torch.softmax(fwd.scores.detach(), -1), torch.softmax(2.0 * cos, -1)
    buried = a < 1e-3
    assert buried.any() and (e[buried] > a[buried]).all()


def test_split_temperature_is_off_during_the_lock_and_refuses_other_rules():
    cfg, sampler, model, batch = small_setup(model_cfg=ModelConfig(**SPLIT, qk_credit_scale=2.0))
    exact_model = CreditSim(sampler.vocab.size, cfg.n_content, cfg.context_len, ModelConfig(**SPLIT), seeds=(0,))
    exact_model.load_state_dict(model.state_dict())
    model.split_credit = False
    exact, off = _split_grads(exact_model, batch), _split_grads(model, batch)
    for name in exact:
        torch.testing.assert_close(off[name], exact[name], msg=name)
    model.split_credit = True
    with pytest.raises(ValueError, match="split temperature"):
        credit_loss(model, batch, PRESETS["posterior_cal_half"])
    with pytest.raises(ValueError, match="needs qk_norm"):
        ModelConfig(qk_scale_learned=True)


def test_task_shift_draws_early_batches_from_the_shortcut_task():
    from sims.attention_credit.train import Prefetcher

    cfg = TaskConfig(context_len=24, n_content=8, n_cues=6, n_bindings=2, n_marked=3, local_shortcut=0.0)
    late = TaskSampler(cfg)
    early = TaskSampler(dataclasses.replace(cfg, local_shortcut=1.0))
    gens = [torch.Generator().manual_seed(0)]
    pre = Prefetcher(late, 32, gens, 4, early=(2, early))
    batches = [pre.next() for _ in range(4)]
    pre.close()
    nb = cfg.n_bindings
    for i, b in enumerate(batches):
        copies = (b.clean[:, :nb] == b.tokens[:, -1:]).float().mean().item()
        if i < 2:
            assert copies == 1.0  # the last position answers every retrieval query
        else:
            assert copies < 0.5  # chance only
