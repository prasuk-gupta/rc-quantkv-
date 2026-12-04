"""Role-conditional KV cache: score, evict once after prefill, then optionally quantize.

Scoring policies (pure functions, one ``(T,)`` float32 score per cached position)
---------------------------------------------------------------------------------
With ``S`` the accumulated attention a position received during prefill (column
sum), ``W`` the attention it received from the last observation-window queries,
and ``||v||_1`` its value norm (mean over KV heads)::

    h2o        S
    snapkv     maxpool1d(W)
    vatp       S * ||v||_1
    rc         S * ||v||_1 * w[role]         (this project's arm)
    rc_snapkv  maxpool1d(W) * w[role]        (role weights as score multipliers)
    rc_quota   maxpool1d(W), then per-role budget QUOTAS (the base paper's allocator)

``rc_snapkv`` and ``rc_quota`` share a score but differ in mechanism. A multiplier
re-ranks tokens across roles; a quota fixes how many slots each role gets and
ranks only within a role. The base paper (arXiv 2607.13205, Algorithm 1) uses
quotas, so ``rc_quota`` is the faithful reproduction arm and ``rc_snapkv`` is this
project's variant. See :func:`quota_keep_positions` for the remaining deviations.

``exposure_normalize`` divides ``S`` (and ``W``) by ``T - j`` first. Under a
causal mask position ``j`` is visible to ``T - j`` queries, so a raw column sum
favours old tokens purely because they were exposed longer; normalising is the
control that separates "attended because important" from "attended because
early".

Why eviction and alignment live together
----------------------------------------
Eviction reorders *every* per-position quantity at once -- keys, values, role
ids, scores and original positions -- by index-selecting the same ``keep``
vector. A partial reorder silently misaligns roles with tokens and still yields
plausible numbers, so :meth:`RoleConditionalCache.check_alignment` asserts the
invariants and runs at the end of every :meth:`from_prefill`.

Why evict first, then quantize
------------------------------
Quantization stats (per-channel key groups along T) are computed over the
tokens that are actually kept. Quantizing first would waste bits on tokens
about to be dropped and let evicted outliers inflate survivors' step sizes.

RoPE positions after eviction
-----------------------------
Keys are cached post-RoPE, so survivors keep their true rotations. But HF
derives the next token's position from ``get_seq_length()``, which after
eviction is the *physical* length -- the next query would be rotated to the
wrong position. Decode loops must pass explicit ``position_ids=[[true_pos]]``
and ``cache_position=[true_pos]``; ``true_length`` tracks ``true_pos``.
``get_seq_length`` deliberately stays physical, because the eager causal-mask
builder sizes its mask from it. With ``q_len == 1`` and a true
``cache_position`` >= the physical length, every physical column is visible.
All layers must hold the same physical length, because layer 0's length sizes
the mask for every layer.
"""

from __future__ import annotations

import math
import numbers
import warnings
from typing import Any, Iterator, Sequence

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from src.cache.quantizer import KVQuantizer
from src.probe.dataset_generator import LABEL_NAMES, NUM_ROLES, VALUE

SCORING_METHODS = ("h2o", "snapkv", "vatp", "rc", "rc_snapkv", "rc_quota", "random")
ROLE_METHODS = ("rc", "rc_snapkv", "rc_quota")
QUOTA_METHODS = ("rc_quota",)  # roles enter through slot counts, not the score
WINDOW_METHODS = ("snapkv", "rc_snapkv", "rc_quota")
VALUE_NORM_METHODS = ("vatp", "rc")
# "full" keeps everything; "fixed" keeps caller-supplied positions (tests / oracles).
CACHE_METHODS = ("full", "fixed") + SCORING_METHODS

# Role recorded for decoded tokens until the decode loop calls set_last_role().
PLACEHOLDER_ROLE = VALUE
_QUANT_KEYS = ("key_bits", "value_bits", "group_size", "residual_length", "exact_roles")


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
def _score_vector(x: torch.Tensor | None, name: str, method: str) -> torch.Tensor:
    if x is None:
        raise ValueError(f"method {method!r} needs {name}, got None")
    t = torch.as_tensor(x)
    if t.ndim != 1:
        raise ValueError(f"{name} must be 1-D (T,), got shape {tuple(t.shape)}")
    # copy=True: a pure function must never hand back (or later alias) its input.
    return t.detach().to(torch.float32, copy=True)


def role_weight_vector(
    role_weights: dict[str, float] | None, device: torch.device | str | None = None
) -> torch.Tensor:
    """``{"delimiter","key","value"}`` weights -> float32 tensor indexed by role id."""
    if role_weights is None:
        raise ValueError(f"role methods need role_weights with keys {LABEL_NAMES}")
    unknown = set(role_weights) - set(LABEL_NAMES)
    missing = set(LABEL_NAMES) - set(role_weights)
    if unknown or missing:
        raise ValueError(
            f"role_weights must have exactly the keys {LABEL_NAMES}; "
            f"missing={sorted(missing)} unknown={sorted(unknown)}"
        )
    return torch.tensor([float(role_weights[n]) for n in LABEL_NAMES], dtype=torch.float32, device=device)


def exposure(T: int, device: torch.device | str | None = None) -> torch.Tensor:
    """Number of causal queries that can see position j: ``T - j``."""
    return torch.arange(T, 0, -1, dtype=torch.float32, device=device)


def _maxpool1d(x: torch.Tensor, kernel: int) -> torch.Tensor:
    """Same-length 1-D max-pool over the KV axis (SnapKV's clustering step)."""
    if kernel < 1:
        raise ValueError(f"pool_kernel must be >= 1, got {kernel}")
    if kernel == 1 or x.numel() == 0:
        return x
    pooled = F.max_pool1d(x.view(1, 1, -1), kernel_size=kernel, stride=1, padding=kernel // 2)
    # Odd kernels already return length T; an even kernel yields T+1 -> trim.
    return pooled.view(-1)[: x.numel()]


def random_scores(T: int, seed: int, device: torch.device | str | None = None) -> torch.Tensor:
    """Reproducible uniform scores ``(T,)`` for the random-eviction baseline.

    Drawn on the CPU from an explicit generator and then moved, so the values
    depend only on ``seed`` and ``T`` -- never on the device, the backend or
    the global RNG state. That is what lets a reported random-baseline number
    be regenerated from the config months later.
    """
    g = torch.Generator(device="cpu").manual_seed(int(seed) % (2 ** 63 - 1))
    return torch.rand(T, generator=g, dtype=torch.float32).to(device)


def policy_scores(
    method: str,
    attn_colsum: torch.Tensor | None,
    attn_window: torch.Tensor | None,
    value_l1: torch.Tensor | None,
    role_ids: torch.Tensor | None,
    role_weights: dict | None,
    exposure_normalize: bool = False,
    pool_kernel: int = 7,
    rand_seed: int | None = None,
    n_positions: int | None = None,
) -> torch.Tensor:
    """Per-position importance ``(T,)`` float32 for one layer (see module docstring)."""
    if method in ("full", "fixed"):
        raise ValueError(f"method {method!r} does not score positions (it never evicts by score)")
    if method not in SCORING_METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {SCORING_METHODS}")
    if method in ROLE_METHODS and role_ids is None:
        raise ValueError(f"method {method!r} is role-conditional and needs role_ids, got None")

    if method == "random":
        # Needs no attention, no value norm and no roles -- only a length and a seed.
        if rand_seed is None:
            raise ValueError('method "random" needs rand_seed (so the draw is reproducible)')
        T_rand = n_positions
        if T_rand is None:
            for cand in (attn_colsum, attn_window, value_l1, role_ids):
                if cand is not None:
                    T_rand = int(torch.as_tensor(cand).reshape(-1).numel())
                    break
        if T_rand is None:
            raise ValueError('method "random" needs n_positions when no other tensor is given')
        if exposure_normalize:
            raise ValueError('"+en" is meaningless for "random" (the scores carry no exposure)')
        return random_scores(T_rand, rand_seed)

    if method in WINDOW_METHODS:
        base = _score_vector(attn_window, "attn_window", method)
    else:
        base = _score_vector(attn_colsum, "attn_colsum", method)
    T = base.numel()

    if exposure_normalize:
        base = base / exposure(T, base.device)
    if method in WINDOW_METHODS:
        base = _maxpool1d(base, pool_kernel)
    if method in VALUE_NORM_METHODS:
        v = _score_vector(value_l1, "value_l1", method).to(base.device)
        if v.numel() != T:
            raise ValueError(f"value_l1 has {v.numel()} positions, scores have {T}")
        base = base * v
    if method in ROLE_METHODS and method not in QUOTA_METHODS:
        roles = torch.as_tensor(role_ids).to(device=base.device, dtype=torch.long)
        if roles.ndim != 1 or roles.numel() != T:
            raise ValueError(f"role_ids must be (T,)=({T},), got shape {tuple(roles.shape)}")
        if T and (int(roles.min()) < 0 or int(roles.max()) >= NUM_ROLES):
            raise ValueError(f"role_ids must lie in [0, {NUM_ROLES - 1}]")
        base = base * role_weight_vector(role_weights, base.device)[roles]
    return base


def select_keep_positions(
    scores: torch.Tensor, budget: int, sink_tokens: int = 4, recent_window: int = 32
) -> torch.Tensor:
    """Sinks ∪ recent window ∪ top-k middle positions, sorted ascending.

    Ties go to the earlier position (stable sort on negated scores), so a run
    is reproducible and tie-breaking is an explicit, testable bias rather than
    an accident of the sort kernel.
    """
    if scores.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {tuple(scores.shape)}")
    if isinstance(budget, bool) or not isinstance(budget, numbers.Integral):
        raise TypeError(f"budget must be an int token count (use resolve_budget), got {budget!r}")
    if sink_tokens < 0 or recent_window < 0:
        raise ValueError("sink_tokens and recent_window must be >= 0")
    T = scores.numel()
    device = scores.device
    if budget >= T:
        return torch.arange(T, dtype=torch.long, device=device)

    n_sink = min(sink_tokens, T)
    recent_start = max(T - recent_window, n_sink)
    n_forced = n_sink + (T - recent_start)
    if budget < n_forced:
        raise ValueError(
            f"budget={budget} is smaller than the {n_forced} force-kept positions "
            f"(sink_tokens={sink_tokens}, recent_window={recent_window}, T={T}); "
            "raise the budget or shrink sink_tokens / recent_window"
        )

    k = int(budget) - n_forced  # < number of middle positions, since budget < T
    chosen = torch.empty(0, dtype=torch.long, device=device)
    if k > 0:
        mid = scores[n_sink:recent_start].to(torch.float32)
        if torch.isnan(mid).any():
            raise ValueError("scores contain NaN")
        order = torch.argsort(-mid, stable=True)
        chosen = order[:k] + n_sink
    keep = torch.cat(
        [
            torch.arange(n_sink, dtype=torch.long, device=device),
            chosen,
            torch.arange(recent_start, T, dtype=torch.long, device=device),
        ]
    )
    return torch.sort(keep).values


def quota_keep_positions(
    scores: torch.Tensor,
    role_ids: torch.Tensor,
    budget: int,
    quotas: dict[str, float],
    sink_tokens: int = 4,
    recent_window: int = 32,
    spill_to_zero_weight: bool = False,
) -> torch.Tensor:
    """The base paper's role-conditional allocator: per-role slot quotas.

    After force-keeping sinks and the recent window, the ``k`` remaining slots are
    split across roles in proportion to ``quotas`` (renormalised over the roles
    present in the evictable region), and each role keeps its top-scoring tokens.
    Slots a role cannot fill (it has fewer tokens than its share) go to the other
    positive-quota roles in proportion to their quota, repeatedly, until nothing
    is left or every positive-quota role is exhausted.

    Allocation is by COUNT and never looks at scores, so every layer keeps the
    same number of tokens per role -- which keeps physical cache lengths equal
    across layers, a hard requirement of HF's eager causal mask.

    Deviations from arXiv 2607.13205 Algorithm 1, each forced or unstated there:

    * Six roles -> three. Paper DELIM (.20) + WS (.05) map to ``delimiter``; VALUE
      (.70) + PROSE (.05) map to ``value`` (our question and free-text payloads are
      VALUE). Separate DELIM and WS floors cannot be expressed.
    * The paper takes ceil(alpha * B * n_kv), which can overshoot the budget; shares
      here are rounded by largest remainder, which sums to exactly ``k``.
    * Whether slack may flow into a zero-quota role is not stated. The paper's
      No-KEY counterfactual leaves budget unused, so the default is no spill.
    * The paper allocates per (layer, head); scores here are per layer (mean over
      heads), matching the rest of this module.
    """
    if scores.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {tuple(scores.shape)}")
    if isinstance(budget, bool) or not isinstance(budget, numbers.Integral):
        raise TypeError(f"budget must be an int token count (use resolve_budget), got {budget!r}")
    T = scores.numel()
    device = scores.device
    roles = torch.as_tensor(role_ids).to(device=device, dtype=torch.long).reshape(-1)
    if roles.numel() != T:
        raise ValueError(f"role_ids has {roles.numel()} positions, scores have {T}")
    unknown = set(quotas) - set(LABEL_NAMES)
    if unknown:
        raise ValueError(f"unknown quota roles {sorted(unknown)}; expected a subset of {LABEL_NAMES}")
    share = [float(quotas.get(name, 0.0)) for name in LABEL_NAMES]
    if any(math.isnan(q) or q < 0 for q in share):
        raise ValueError(f"quotas must be >= 0, got {quotas}")
    if budget >= T:
        return torch.arange(T, dtype=torch.long, device=device)

    n_sink = min(sink_tokens, T)
    recent_start = max(T - recent_window, n_sink)
    n_forced = n_sink + (T - recent_start)
    if budget < n_forced:
        raise ValueError(
            f"budget={budget} is smaller than the {n_forced} force-kept positions "
            f"(sink_tokens={sink_tokens}, recent_window={recent_window}, T={T}); "
            "raise the budget or shrink sink_tokens / recent_window"
        )
    forced = torch.cat(
        [torch.arange(n_sink, dtype=torch.long, device=device), torch.arange(recent_start, T, dtype=torch.long, device=device)]
    )
    k = int(budget) - n_forced
    if k <= 0:
        return forced

    mid_idx = torch.arange(n_sink, recent_start, dtype=torch.long, device=device)
    mid_roles = roles[mid_idx]
    mid_scores = scores[mid_idx].to(torch.float32)
    if torch.isnan(mid_scores).any():
        raise ValueError("scores contain NaN")
    avail = [int((mid_roles == r).sum()) for r in range(NUM_ROLES)]
    active = [r for r in range(NUM_ROLES) if avail[r] > 0 and share[r] > 0]
    if not active:
        raise ValueError(f"no role present in the evictable region has a positive quota: {quotas}")

    # Largest-remainder apportionment of k over active roles.
    total = sum(share[r] for r in active)
    exact = {r: share[r] / total * k for r in active}
    alloc = {r: int(math.floor(exact[r])) for r in active}
    for r in sorted(active, key=lambda r: (-(exact[r] - alloc[r]), r))[: k - sum(alloc.values())]:
        alloc[r] += 1
    count = [0] * NUM_ROLES
    for r in active:
        count[r] = min(alloc[r], avail[r])

    # Water-fill slack into positive-quota roles that still have tokens.
    slack = k - sum(count)
    while slack > 0:
        open_roles = [r for r in active if count[r] < avail[r]]
        if not open_roles:
            break
        w = sum(share[r] for r in open_roles)
        grant = {r: min(avail[r] - count[r], int(math.floor(slack * share[r] / w))) for r in open_roles}
        if sum(grant.values()) == 0:
            # Too little slack to split proportionally: one unit each, largest quota first.
            for r in sorted(open_roles, key=lambda r: (-share[r], r)):
                if slack == 0:
                    break
                count[r] += 1
                slack -= 1
            continue
        for r, g in grant.items():
            count[r] += g
            slack -= g
    if slack > 0 and spill_to_zero_weight:
        for r in range(NUM_ROLES):
            extra = min(slack, avail[r] - count[r])
            count[r] += extra
            slack -= extra

    chosen = [forced]
    for r in range(NUM_ROLES):
        if count[r] == 0:
            continue
        sel = (mid_roles == r).nonzero(as_tuple=True)[0]
        top = torch.argsort(-mid_scores[sel], stable=True)[: count[r]]
        chosen.append(mid_idx[sel[top]])
    return torch.sort(torch.cat(chosen)).values


def resolve_budget(budget: int | float, T: int) -> int:
    """Float in (0, 1] -> ceil(fraction * T); int -> absolute. Clamped to [1, T]."""
    if T < 0:
        raise ValueError("T must be >= 0")
    if isinstance(budget, bool):
        raise TypeError("budget must be an int or a float, not bool")
    if isinstance(budget, numbers.Integral):
        n = int(budget)
    elif isinstance(budget, numbers.Real):
        f = float(budget)
        if not 0.0 < f <= 1.0:
            raise ValueError(f"fractional budget must be in (0, 1], got {f}; pass an int for a token count")
        # The epsilon stops float noise (0.3 * 40 = 12.000000000000002) adding a token.
        n = math.ceil(f * T - 1e-9)
    else:
        raise TypeError(f"budget must be int or float, got {type(budget).__name__}")
    if T == 0:
        return 0
    return max(1, min(n, T))


def _normalize_quant(quant: dict | None) -> dict | None:
    """Accept the YAML ``quant:`` block (with ``enabled``) or a bare kwargs dict."""
    if quant is None:
        return None
    q = dict(quant)
    if not q.pop("enabled", True):
        return None
    unknown = set(q) - set(_QUANT_KEYS)
    if unknown:
        raise ValueError(f"unknown quant keys {sorted(unknown)}; expected {_QUANT_KEYS}")
    roles = q.get("exact_roles")
    if roles:
        bad = set(roles) - set(LABEL_NAMES)
        if bad:
            raise ValueError(f"unknown exact_roles {sorted(bad)}; expected a subset of {LABEL_NAMES}")
    return q


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
class RoleConditionalCache(DynamicCache):
    """DynamicCache holding an evicted (and optionally quantized) KV subset.

    Per layer ``l`` it keeps, aligned with the physical token axis:
    ``kept_positions[l]`` (original absolute positions, strictly increasing),
    ``role_ids[l]`` (or None when built without roles) and ``scores[l]`` (or
    None for ``full`` / ``fixed``).

    In quant mode ``key_cache`` / ``value_cache`` hold only the full-precision
    residual (as HF's own ``QuantizedCache`` does), so ``len(cache)`` and
    ``metrics.kv_cache_bytes`` stay correct; ``cache[l]`` / iteration return
    the dequantized full-length tensors.
    """

    def __init__(self, quant: dict | None = None) -> None:
        super().__init__()
        self.quant_config = _normalize_quant(quant)
        self.exact_roles: tuple[str, ...] = tuple((self.quant_config or {}).get("exact_roles") or ())
        if self.quant_config is not None:
            kwargs = {k: v for k, v in self.quant_config.items() if k != "exact_roles"}
            self._quant = KVQuantizer(**kwargs)
        else:
            self._quant = None
        self.kept_positions: list[torch.Tensor] = []
        self.role_ids: list[torch.Tensor | None] = []
        self.scores: list[torch.Tensor | None] = []
        self.true_length = 0  # tokens the model has consumed; the next RoPE position
        self._step_start = 0
        self._warned_position = False

    @property
    def is_quantized(self) -> bool:
        return self._quant is not None

    def _exact_mask(self, role_ids: torch.Tensor | None) -> torch.Tensor | None:
        """Tokens of ``exact_roles`` stay unquantized (mixed precision).

        Prior work (KVSink, IntactKV) finds attention-sink tokens must keep full
        precision under KV quantization. Delimiters are this project's candidate
        sinks, so ``exact_roles=["delimiter"]`` tests that directly: same eviction
        decision, same budget, only the precision of one role changes.
        """
        if not self.exact_roles or role_ids is None:
            return None
        wanted = torch.tensor([LABEL_NAMES.index(r) for r in self.exact_roles], device=role_ids.device)
        return torch.isin(role_ids, wanted)

    # -- construction ------------------------------------------------------- #
    @classmethod
    def from_prefill(
        cls,
        full_cache: DynamicCache,
        *,
        method: str,
        budget: int | float | None = None,
        attn_colsum: Sequence[torch.Tensor] | None = None,
        attn_window: Sequence[torch.Tensor] | None = None,
        role_ids: torch.Tensor | None = None,
        role_weights: dict | None = None,
        sink_tokens: int = 4,
        recent_window: int = 32,
        exposure_normalize: bool = False,
        pool_kernel: int = 7,
        quant: dict | None = None,
        true_length: int | None = None,
        keep_positions: Sequence[torch.Tensor] | torch.Tensor | None = None,
        rand_seed: int | None = None,
    ) -> "RoleConditionalCache":
        """Build an evicted copy of ``full_cache``; the source is never mutated.

        ``keep_positions`` (only with ``method="fixed"``) bypasses scoring with
        caller-chosen positions -- one LongTensor shared by all layers or one per
        layer -- so tests can compare against an exact masked-attention oracle.
        """
        if method not in CACHE_METHODS:
            raise ValueError(f"unknown method {method!r}; expected one of {CACHE_METHODS}")
        if (method == "fixed") != (keep_positions is not None):
            raise ValueError('keep_positions is required by, and only allowed with, method="fixed"')
        n_layers = len(full_cache)
        if n_layers == 0:
            raise ValueError("full_cache is empty")

        cache = cls(quant=quant)
        # Re-compressing an already-evicted cache must map back to original positions.
        src_positions = getattr(full_cache, "kept_positions", None)
        roles_src = None if role_ids is None else torch.as_tensor(role_ids).long()

        for layer in range(n_layers):
            k_full, v_full = full_cache[layer]  # dequantized if the source is quantized
            if k_full.shape[0] != 1:
                raise ValueError(
                    f"batch size {k_full.shape[0]} unsupported: positional metadata is shared across the batch"
                )
            T = k_full.shape[-2]
            device = k_full.device
            if roles_src is not None and roles_src.shape != (T,):
                raise ValueError(f"role_ids must be ({T},), got {tuple(roles_src.shape)}")

            scores = None
            if method == "full":
                keep = torch.arange(T, dtype=torch.long, device=device)
            elif method == "fixed":
                keep = cls._validate_keep(
                    keep_positions[layer] if isinstance(keep_positions, (list, tuple)) else keep_positions,
                    T,
                    device,
                )
            else:
                value_l1 = v_full[0].float().abs().sum(-1).mean(0)
                scores = policy_scores(
                    method,
                    None if attn_colsum is None else attn_colsum[layer],
                    None if attn_window is None else attn_window[layer],
                    value_l1,
                    roles_src,
                    role_weights,
                    exposure_normalize=exposure_normalize,
                    pool_kernel=pool_kernel,
                    # Decorrelate layers: each evicts its own random subset.
                    rand_seed=None if rand_seed is None else int(rand_seed) * 1000003 + layer,
                    n_positions=T,
                ).to(device)
                if scores.numel() != T:
                    raise ValueError(f"layer {layer}: {scores.numel()} scores for {T} cached positions")
                if budget is None:
                    raise ValueError(f"method {method!r} needs a budget")
                if method in QUOTA_METHODS:
                    if role_weights is None:
                        raise ValueError(f"method {method!r} needs quotas (passed as role_weights)")
                    keep = quota_keep_positions(
                        scores, roles_src.to(device), resolve_budget(budget, T), role_weights,
                        sink_tokens, recent_window,
                    )
                else:
                    keep = select_keep_positions(scores, resolve_budget(budget, T), sink_tokens, recent_window)

            # index_select allocates: survivors never share storage with the source.
            k = k_full.index_select(-2, keep)
            v = v_full.index_select(-2, keep)
            if cache._quant is not None:
                kept_roles = None if roles_src is None else roles_src.to(device)[keep]
                cache._quant.load_full(layer, k, v, exact_mask=cache._exact_mask(kept_roles))
            else:
                cache.key_cache.append(k)
                cache.value_cache.append(v)

            orig = keep if src_positions is None else src_positions[layer].to(device)[keep]
            cache.kept_positions.append(orig.clone())
            cache.role_ids.append(None if roles_src is None else roles_src.to(device)[keep])
            cache.scores.append(None if scores is None else scores[keep])

        if cache._quant is not None:
            cache._sync_residual()
        lengths = {cache.get_seq_length(l) for l in range(n_layers)}
        if len(lengths) != 1:
            # Layer 0's length sizes the causal mask for every layer (eager path).
            raise ValueError(f"layers ended with different physical lengths {sorted(lengths)}")

        if true_length is None:
            true_length = getattr(full_cache, "true_length", None) or full_cache[0][0].shape[-2]
        cache.true_length = int(true_length)
        cache._step_start = cache.true_length
        cache._seen_tokens = cache.true_length
        cache.check_alignment()
        return cache

    @staticmethod
    def _validate_keep(keep: torch.Tensor, T: int, device: torch.device) -> torch.Tensor:
        keep = torch.as_tensor(keep).to(device=device, dtype=torch.long).reshape(-1)
        if keep.numel() == 0:
            raise ValueError("keep_positions is empty")
        if int(keep.min()) < 0 or int(keep.max()) >= T:
            raise ValueError(f"keep_positions out of range [0, {T})")
        if keep.numel() > 1 and not bool((keep[1:] > keep[:-1]).all()):
            raise ValueError("keep_positions must be strictly increasing")
        return keep

    # -- HF cache protocol -------------------------------------------------- #
    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_len = key_states.shape[-2]
        if layer_idx == 0:
            # One step = one pass over all layers; count it once, like _seen_tokens.
            self._step_start = self.true_length
            self.true_length += q_len
            self._seen_tokens += q_len
            self._check_cache_position(cache_kwargs, q_len)
        if layer_idx > len(self.key_cache):
            raise IndexError(f"layer {layer_idx} updated before layer {len(self.key_cache)} (skipped layers unsupported)")
        start = self._step_start
        device = key_states.device
        new_pos = torch.arange(start, start + q_len, dtype=torch.long, device=device)

        if layer_idx == len(self.key_cache):  # first tokens for this layer (fresh cache)
            self.kept_positions.append(new_pos)
            self.role_ids.append(torch.full((q_len,), PLACEHOLDER_ROLE, dtype=torch.long, device=device))
            self.scores.append(torch.zeros(q_len, dtype=torch.float32, device=device))
            if self._quant is None:
                self.key_cache.append(key_states)
                self.value_cache.append(value_states)
        else:
            self.kept_positions[layer_idx] = torch.cat([self.kept_positions[layer_idx], new_pos])
            if self.role_ids[layer_idx] is not None:
                fill = torch.full((q_len,), PLACEHOLDER_ROLE, dtype=torch.long, device=device)
                self.role_ids[layer_idx] = torch.cat([self.role_ids[layer_idx], fill])
            if self.scores[layer_idx] is not None:
                self.scores[layer_idx] = torch.cat(
                    [self.scores[layer_idx], torch.zeros(q_len, dtype=torch.float32, device=device)]
                )
            if self._quant is None:
                self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
                self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)

        if self._quant is None:
            return self.key_cache[layer_idx], self.value_cache[layer_idx]
        self._quant.append(layer_idx, key_states, value_states)
        self._sync_residual()
        return self._quant.get(layer_idx)

    def _check_cache_position(self, cache_kwargs: dict[str, Any] | None, q_len: int) -> None:
        """Warn once when the model rotated the new token to a non-true position."""
        if self._warned_position or not cache_kwargs:
            return
        cp = cache_kwargs.get("cache_position")
        if cp is None or cp.numel() == 0:
            return
        if int(cp.reshape(-1)[0]) != self._step_start:
            self._warned_position = True
            warnings.warn(
                f"cache_position {int(cp.reshape(-1)[0])} != true position {self._step_start}: "
                "after eviction pass explicit position_ids/cache_position or RoPE positions are wrong",
                RuntimeWarning,
                stacklevel=3,
            )

    def _sync_residual(self) -> None:
        """Point key_cache/value_cache at the quantizer's full-precision residuals."""
        res = self._quant.residual_tensors()  # [k0, v0, k1, v1, ...] for initialized layers
        self.key_cache = list(res[0::2])
        self.value_cache = list(res[1::2])

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        """PHYSICAL length that update() returns for this layer (sizes the causal mask)."""
        layer_idx = 0 if layer_idx is None else layer_idx
        if self._quant is not None:
            return self._quant.seq_length(layer_idx)
        return super().get_seq_length(layer_idx)

    def get_max_cache_shape(self) -> int | None:
        return None

    def __getitem__(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= layer_idx < len(self):
            raise KeyError(f"Cache only has {len(self)} layers, attempted to access layer with index {layer_idx}")
        if self._quant is not None:
            return self._quant.get(layer_idx)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for layer_idx in range(len(self)):
            yield self[layer_idx]

    def __len__(self) -> int:
        return len(self.key_cache)

    def to_legacy_cache(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        return tuple(self[layer_idx] for layer_idx in range(len(self)))

    # Operations that edit the token or batch axis without the metadata would
    # silently desynchronise positions/roles (and bypass the quantizer).
    def _unsupported(self, name: str):
        raise NotImplementedError(f"RoleConditionalCache.{name} would desynchronise positional metadata")

    def crop(self, max_length: int):
        self._unsupported("crop")

    def batch_split(self, full_batch_size: int, split_size: int, num_hidden_layers: int | None = None):
        self._unsupported("batch_split")

    def batch_repeat_interleave(self, repeats: int):
        self._unsupported("batch_repeat_interleave")

    def batch_select_indices(self, indices: torch.Tensor):
        self._unsupported("batch_select_indices")

    def reorder_cache(self, beam_idx: torch.LongTensor):
        self._unsupported("reorder_cache")

    # -- roles / accounting ------------------------------------------------- #
    def set_last_role(self, role_id: int) -> None:
        """Overwrite the role of the most recently appended token in every layer.

        Layers built without role ids (non-role methods) have nothing to update.
        """
        if not 0 <= int(role_id) < NUM_ROLES:
            raise ValueError(f"role_id must be in [0, {NUM_ROLES - 1}], got {role_id}")
        for roles in self.role_ids:
            if roles is not None and roles.numel():
                roles[-1] = int(role_id)

    def quant_metadata_tensors(self) -> list[torch.Tensor]:
        return [] if self._quant is None else self._quant.quant_metadata_tensors()

    def exact_precision_tensors(self) -> list[torch.Tensor]:
        """Tokens kept at full precision inside the quantized span (``exact_roles``)."""
        return [] if self._quant is None else self._quant.exact_tensors()

    def quantized_storage_tensors(self) -> list[torch.Tensor]:
        return [] if self._quant is None else self._quant.quantized_storage_tensors()

    def storage_bytes(self) -> int:
        """Exact KV bytes held: fp tensors, or packed codes + fp16 stats + residual.

        Bookkeeping (positions, roles, scores) is excluded: it is analysis
        metadata, not part of the KV representation being compared.
        """
        if self._quant is not None:
            return self._quant.storage_bytes()
        return sum(t.numel() * t.element_size() for t in list(self.key_cache) + list(self.value_cache))

    def check_alignment(self) -> None:
        """Raise AssertionError unless every per-position tensor matches the physical axis."""
        n = len(self)
        if not (len(self.kept_positions) == len(self.role_ids) == len(self.scores) == n):
            raise AssertionError(
                f"metadata layer counts differ: cache={n} positions={len(self.kept_positions)} "
                f"roles={len(self.role_ids)} scores={len(self.scores)}"
            )
        lengths = set()
        for layer in range(n):
            phys = self.get_seq_length(layer)
            lengths.add(phys)
            if self._quant is None:
                kl, vl = self.key_cache[layer].shape[-2], self.value_cache[layer].shape[-2]
                if kl != phys or vl != phys:
                    raise AssertionError(f"layer {layer}: key/value lengths {kl}/{vl} != {phys}")
            pos = self.kept_positions[layer]
            if pos.ndim != 1 or pos.numel() != phys:
                raise AssertionError(f"layer {layer}: {pos.numel()} kept positions for physical length {phys}")
            if pos.numel() > 1 and not bool((pos[1:] > pos[:-1]).all()):
                raise AssertionError(f"layer {layer}: kept positions not strictly increasing")
            if pos.numel() and int(pos[-1]) >= self.true_length:
                raise AssertionError(
                    f"layer {layer}: kept position {int(pos[-1])} >= true_length {self.true_length}"
                )
            for name, meta in (("role_ids", self.role_ids[layer]), ("scores", self.scores[layer])):
                if meta is not None and (meta.ndim != 1 or meta.numel() != phys):
                    raise AssertionError(f"layer {layer}: {name} has {meta.numel()} entries for length {phys}")
        if len(lengths) > 1:
            raise AssertionError(f"layers hold different physical lengths {sorted(lengths)}")
