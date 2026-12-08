"""Field solve and exact certificate replay serialization."""


def serialize_replay(replay):
    search = replay.search
    candidate = search.candidate
    if candidate is None:
        raise RuntimeError("Solver returned no complete action")
    return dict(
        position=replay.global_position.detach().cpu().tolist(),
        rotation=candidate.R.tolist(),
        gripper=int(candidate.g),
        local_position=replay.position.detach().cpu().tolist(),
        search_status=search.status,
        search_reason=search.reason,
        search_L=float(search.L),
        search_U=float(search.U),
        search_gap=float(search.gap),
        replay_position_error=float(replay.replay_position_error),
        replay_rotation_error=float(replay.replay_rotation_error),
        replay_score_error=float(replay.replay_score_error),
        replay_path_equal=bool(replay.replay_path_equal),
        budget_usage=[
            dict(
                root_id=r.root_id,
                status=r.status,
                reason=r.reason,
                expansions=r.expansions,
                candidates=r.candidates,
                center_probes=r.center_probes,
                continuous_starts=r.continuous_starts,
                remaining_nodes=r.remaining_count
                if r.remaining_count is not None
                else len(r.remaining),
            )
            for r in search.root_results
        ],
    )


def _detach_refinement(refinement):
    """Release temporary u-iteration graphs as soon as discovery returns."""
    refinement.u = refinement.u.detach()
    refinement.rotation = refinement.rotation.detach()
    refinement.score = refinement.score.detach()
    return refinement


def solve_fields(b, F, boxes, origin, scale, decoder):
    """Prediction-only single-field solve; labels cannot enter this boundary."""
    import torch
    from pose_field.network import TorchField, CoarseOutput
    from pose_field.field_decoding import (
        ContinuousFields,
        root_center_refinements,
        decode_batch,
    )

    if not torch.is_grad_enabled():
        raise RuntimeError("Exit NN no_grad before local refinement")
    field = TorchField(
        torch.as_tensor(b).detach().cpu().double()[None, None].clone(),
        torch.as_tensor(F).detach().cpu().double()[None, None].clone(),
    )
    fields = ContinuousFields(CoarseOutput(field), field, boxes, origin[None], scale)
    centers = root_center_refinements(fields, decoder)
    centers.logits = centers.logits.detach()
    for sample in centers.by_sample:
        for refinement in sample.values():
            _detach_refinement(refinement)
    replay = decode_batch(fields, decoder, center_refinements=centers)[0]
    _detach_refinement(replay.refinement)
    return serialize_replay(replay)
