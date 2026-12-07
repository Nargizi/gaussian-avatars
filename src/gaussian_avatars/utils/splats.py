import torch
import torch.nn.functional as F


def combine_splats(
    *splats: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Combine multiple Gaussian splat collections into one.

    Assumes all collections share the same coordinate system,
    device, dtype and parameter conventions.

    Collections with lower SH degrees are zero-padded.
    """
    if not splats:
        raise ValueError("At least one splat collection is required")

    max_sh = max(s["shN"].shape[1] for s in splats)

    combined = {}

    for key in ("means", "scales", "quats", "opacities", "sh0"):
        combined[key] = torch.cat(
            [s[key] for s in splats], dim=0
        )

    combined["shN"] = torch.cat([
        F.pad(s["shN"], (0, 0, 0, max_sh - s["shN"].shape[1]))
        for s in splats
    ], dim=0)

    return combined
