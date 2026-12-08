"""Native global heatmap decoding."""


def decode_global(renderer, logits):
    import torch

    if tuple(logits.shape[1:]) != (3, 224, 224):
        raise ValueError("Native global logits required")
    hm = logits.flatten(2).softmax(-1).reshape_as(logits)
    return torch.cat(
        [
            renderer.get_max_3d_frm_hm_cube(
                hm[i : i + 1], fix_cam=True, dyn_cam_info=None
            ).reshape(1, 3)
            for i in range(len(logits))
        ],
        dim=0,
    )
