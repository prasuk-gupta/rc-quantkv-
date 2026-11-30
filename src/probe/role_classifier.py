"""Runtime wrapper around the trained token-role probe.

At prefill the classifier runs once over the prompt's layer-``layer_idx`` hidden
states and returns one role id per position. Those ids are stored alongside K/V
in the role-conditional cache and reordered with them on every eviction, so the
probe never runs again for positions already in the cache.

The probe is a single ``nn.Linear(hidden_dim, 3)`` -- ~13 KB on disk. Its cost at
inference is one matmul against a 3-column matrix, which is negligible beside the
forward pass that produced the hidden states.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .dataset_generator import DELIMITER, KEY, LABEL_NAMES, NUM_ROLES, VALUE


class RoleClassifier:
    """Loads a probe checkpoint and labels token positions by structural role."""

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        blob = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.hidden_dim: int = blob["hidden_dim"]
        self._layer_idx: int = blob["layer_idx"]
        self.model_name: str = blob["model_name"]
        self.label_names: list[str] = blob.get("label_names", list(LABEL_NAMES))
        self.val_report: dict = blob.get("val_report", {})
        self.device = device

        self.probe = nn.Linear(self.hidden_dim, NUM_ROLES)
        self.probe.load_state_dict(blob["state_dict"])
        self.probe.to(device).eval()
        for p in self.probe.parameters():
            p.requires_grad_(False)

    @property
    def layer_idx(self) -> int:
        """Which hidden-state layer this probe expects.

        Must match the layer used at extraction time -- feeding a different
        layer's activations produces confident nonsense rather than an error,
        so the caller is expected to read this property rather than hardcode it.
        """
        return self._layer_idx

    def _check(self, hidden_states: torch.Tensor) -> None:
        if hidden_states.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"probe expects hidden_dim={self.hidden_dim} (trained on "
                f"{self.model_name}), got {hidden_states.shape[-1]}"
            )

    @torch.no_grad()
    def classify_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """(..., H) hidden states -> (..., 3) logits."""
        self._check(hidden_states)
        return self.probe(hidden_states.to(self.device).float())

    @torch.no_grad()
    def classify(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """(..., H) hidden states -> (...) int64 role ids."""
        return self.classify_logits(hidden_states).argmax(-1)

    @torch.no_grad()
    def classify_protected(
        self, hidden_states: torch.Tensor, value_margin: float = 0.0
    ) -> torch.Tensor:
        """Role ids with a thumb on the scale for VALUE.

        Adds ``value_margin`` to the VALUE logit before the argmax. The errors
        are not symmetric: a value misread as a delimiter is scored at
        ``w_delimiter`` and evicted, losing the answer, while a delimiter misread
        as a value merely wastes one cache slot. A positive margin buys value
        recall at the cost of value precision, and is the runtime lever for that
        trade -- no retraining needed to move along the curve.
        """
        logits = self.classify_logits(hidden_states)
        if value_margin:
            logits = logits.clone()
            logits[..., VALUE] += value_margin
        return logits.argmax(-1)

    def describe(self) -> str:
        r = self.val_report
        line = (
            f"RoleClassifier({self.model_name}, layer={self._layer_idx}, "
            f"hidden_dim={self.hidden_dim})"
        )
        if r:
            line += (
                f"\n  val: macro_f1={r.get('macro_f1', float('nan')):.4f}  "
                f"value_recall={r.get('value', {}).get('recall', float('nan')):.4f}"
            )
        return line


class OracleRoleClassifier:
    """Ground-truth roles from the generator, for the upper-bound ablation.

    Reports the gap between the learned probe and perfect role knowledge -- i.e.
    how much of the available headroom the probe actually captures. If the oracle
    and probe curves coincide in the eviction benchmark, probe accuracy is not
    the bottleneck and effort belongs elsewhere.
    """

    def __init__(self, role_ids: torch.Tensor):
        self.role_ids = role_ids.long()

    @property
    def layer_idx(self) -> int:
        return 0  # unused; roles come from the generator, not activations

    def classify(self, hidden_states: torch.Tensor) -> torch.Tensor:
        n = hidden_states.shape[-2] if hidden_states.dim() > 1 else len(self.role_ids)
        if n > len(self.role_ids):
            raise ValueError(
                f"oracle holds {len(self.role_ids)} roles but {n} positions were "
                "requested -- the generator labels and the prompt have diverged."
            )
        return self.role_ids[:n]

    def classify_protected(self, hidden_states, value_margin: float = 0.0):
        return self.classify(hidden_states)
