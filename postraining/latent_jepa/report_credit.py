"""Aligned Q-critic predictions for reports, never causal attribution."""
from __future__ import annotations


def action_credit_rows(actor, std_head, value_head, ro, latent_policy):
    """Predict with the current, pre-update critic on the recorded actions:
    ``BackboneQ`` on its own forward (bf16 autocast, as it trains), or the
    historical ``ActionQ`` head on the actor's states."""
    from .policy import ActionQ, BackboneQ
    if not isinstance(value_head, (ActionQ, BackboneQ)):
        return None
    import torch
    with torch.no_grad():
        mu, std, states = latent_policy(actor, std_head, ro, states=True)
        actions, _, _, valid = ro.actions()
        if isinstance(value_head, BackboneQ):
            # The noise the actions were drawn with, as BackboneQ trains.
            eps = ro.actions()[2]
            with torch.autocast(states.device.type, torch.bfloat16, enabled=states.device.type == "cuda"):
                c, q = value_head(ro, eps)
        else:
            c, q = value_head(states, (actions - mu) / std)
        values = torch.stack((q, c), -1).cpu().tolist()
        masks = valid.cpu().tolist()
    return [[{"q": pair[0], "baseline": pair[1], "advantage": pair[0] - pair[1]}
             for pair, keep in zip(row, mask) if keep] for row, mask in zip(values, masks)]


def attach_action_credit(view, vocab, emitted, row_credit, think):
    """Attach one prediction per actual action; forced fences carry none."""
    if row_credit is None:
        return view
    if len(row_credit) != think + len(emitted):
        raise ValueError("critic/action alignment mismatch")
    segments = view["emitted_segments"]
    # Prefix segments and the thought marker precede the forced answer-open.
    answer_open = next(i for i, s in enumerate(segments)
                       if s.get("role") == "answer_open" and s.get("source") == "prefix")
    prefix = segments[:answer_open + 1]
    for segment in prefix:
        if segment.get("role") == "latent":
            segment["action_credit"] = row_credit[:think]
    roles = {vocab.eot: "eos", vocab.think: "think_open", vocab.end_think: "think_close",
             vocab.answer: "answer_open", vocab.end_answer: "answer_close"}
    answer = []
    for token, credit in zip(emitted, row_credit[think:]):
        text = vocab.render([token])
        # A policy token can end inside a UTF-8 character. Replacement glyphs
        # would invent text; show that action's exact bytes explicitly instead.
        if 0 <= token < vocab.text_ids and hasattr(vocab, "token_bytes"):
            raw = vocab.token_bytes(token)
            try:
                text = raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                text = "[bytes " + raw.hex(" ") + "]"
        segment = {"kind": "text", "text": text, "token_id": int(token),
                   "action_credit": credit}
        if not 0 <= token < vocab.text_ids:
            segment.update(kind="special", role=roles.get(token, "special"), source="text")
        answer.append(segment)
    view["emitted_segments"] = prefix + answer
    view["critic_prediction_schema"] = "action_q_predictions/v1"
    return view
