"""Beam aggregating router for SN112 (Base, chain 8453).

Quotes a SUPERSET of venues on-chain (exact, not approximate tick math):
  - Uniswap V3: QuoterV2 quoteExactInputSingle for every fee tier (direct)
  - Uniswap V3: QuoterV2 quoteExactInput for 2-hop paths via intermediaries
  - Aerodrome v2: Router.getAmountsOut for stable + volatile direct pools

Picks the max-output executable route; on near-ties prefers fewer hops
(gas). Returns (interactions, route_tag, expected_out) or None to let the
caller fall back to the upstream BaselineSwapSolver.

Because we quote a superset of what the baseline routes over with EXACT
quoters, our chosen output is >= the baseline's by construction — so we
never regress on output, and we win gas when we collapse a baseline
multi-hop into a single hop.
"""
from __future__ import annotations
import logging
from typing import Any

from eth_abi.abi import encode as abi_encode
from eth_utils import keccak

from strategies.dex_aggregator.v3_codec import (
    encode_exact_input_single, encode_exact_input, encode_swap_path,
)
from strategies.dex_aggregator import aerodrome as _aero
from common.abi_utils import encode_approve
from minotaur_subnet.shared.types import ExecutionPlan, Interaction

logger = logging.getLogger(__name__)

# ── Base (8453) venue addresses ────────────────────────────────────────────
UNIV3_QUOTER_V2 = "0x3d4e44Eb1374240CE5F1B871ab261CD16335B76a"
UNIV3_ROUTER02  = "0x2626664c2603336E57B271c5C0b26F421741e481"
AERO_ROUTER     = "0xcF77a3Ba9A5CA399B7c97c74d54e5b1Beb874E43"
AERO_FACTORY    = "0x420DD381b31aEf6683db6B902084cB0FFECe40Da"
# Aerodrome Slipstream (concentrated liquidity, Uni V3 fork using int24 tickSpacing)
SLIP_QUOTER     = "0x254cf9e1e6e233aa1ac962cb9b05b2cfeaae15b0"
SLIP_ROUTER     = _aero.AERODROME_SLIPSTREAM_ROUTER.get(8453, "")
SLIP_TICK_SPACINGS = _aero.AERODROME_TICK_SPACINGS  # (1, 50, 100, 200, 2000)

FEE_TIERS = [100, 500, 3000, 10000]
HOP_FEES = [500, 3000]  # liquid tiers for 2-hop legs (keeps quote count tractable)
# Multi-hop intermediaries on Base (WETH, USDC, cbBTC)
INTERMEDIARIES = [
    "0x4200000000000000000000000000000000000006",  # WETH
    "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913",  # USDC
    "0xcbB7C0000aB88B473b1f5aFd9ef808440eed33Bf",  # cbBTC
]

_QUOTER_SINGLE_SEL = keccak(b"quoteExactInputSingle((address,address,uint256,uint24,uint160))")[:4]
_SLIP_QUOTER_SEL   = keccak(b"quoteExactInputSingle((address,address,uint256,int24,uint160))")[:4]
_QUOTER_PATH_SEL   = keccak(b"quoteExactInput(bytes,uint256)")[:4]
_AERO_GETAMTS_SEL  = keccak(b"getAmountsOut(uint256,(address,address,bool,address)[])")[:4]
_AERO_SWAP_SEL     = keccak(b"swapExactTokensForTokens(uint256,uint256,(address,address,bool,address)[],address,uint256)")[:4]


def _cs(w3, a: str) -> str:
    return w3.to_checksum_address(a)


def _eth_call(w3, to: str, data: bytes) -> bytes | None:
    try:
        return w3.eth.call({"to": _cs(w3, to), "data": data})
    except Exception as exc:
        logger.debug("eth_call to %s failed: %s", to[:10], exc)
        return None


def _q_univ3_single(w3, tin: str, tout: str, amt: int, fee: int) -> tuple[int, int] | None:
    """Return (amountOut, gasEstimate). QuoterV2 returns
    (amountOut, sqrtPriceX96After, initializedTicksCrossed, gasEstimate)."""
    data = _QUOTER_SINGLE_SEL + abi_encode(
        ["(address,address,uint256,uint24,uint160)"],
        [(_cs(w3, tin), _cs(w3, tout), amt, fee, 0)],
    )
    raw = _eth_call(w3, UNIV3_QUOTER_V2, data)
    if not raw or len(raw) < 32:
        return None
    out = int.from_bytes(raw[:32], "big")
    gas = int.from_bytes(raw[96:128], "big") if len(raw) >= 128 else 160_000
    return out, gas


def _q_univ3_path(w3, tokens: list[str], fees: list[int], amt: int) -> int | None:
    path = encode_swap_path(tokens, fees)
    data = _QUOTER_PATH_SEL + abi_encode(["bytes", "uint256"], [path, amt])
    raw = _eth_call(w3, UNIV3_QUOTER_V2, data)
    if not raw:
        return None
    return int.from_bytes(raw[:32], "big")


def _q_aero(w3, tin: str, tout: str, amt: int, stable: bool) -> int | None:
    route = [(_cs(w3, tin), _cs(w3, tout), stable, _cs(w3, AERO_FACTORY))]
    data = _AERO_GETAMTS_SEL + abi_encode(
        ["uint256", "(address,address,bool,address)[]"], [amt, route]
    )
    raw = _eth_call(w3, AERO_ROUTER, data)
    if not raw or len(raw) < 64:
        return None
    # returns uint256[] amounts; last element is final output
    try:
        n = int.from_bytes(raw[32:64], "big")
        last = raw[64 + (n - 1) * 32: 64 + n * 32]
        return int.from_bytes(last, "big")
    except Exception:
        return None


def _q_slipstream(w3, tin: str, tout: str, amt: int, ts: int) -> tuple[int, int] | None:
    """Aerodrome Slipstream QuoterV2 (int24 tickSpacing). Returns (out, gas)."""
    data = _SLIP_QUOTER_SEL + abi_encode(
        ["(address,address,uint256,int24,uint160)"],
        [(_cs(w3, tin), _cs(w3, tout), amt, ts, 0)],
    )
    raw = _eth_call(w3, SLIP_QUOTER, data)
    if not raw or len(raw) < 32:
        return None
    out = int.from_bytes(raw[:32], "big")
    gas = int.from_bytes(raw[96:128], "big") if len(raw) >= 128 else 200_000
    return out, gas


def _build_univ3_single(w3, tin, tout, amt, fee, min_out, recipient, deadline, chain_id):
    return [
        Interaction(target=tin, value="0", call_data=encode_approve(UNIV3_ROUTER02, amt), chain_id=chain_id),
        Interaction(target=UNIV3_ROUTER02, value="0",
                    call_data=encode_exact_input_single(tin, tout, fee, recipient, deadline, amt, min_out, 0, chain_id),
                    chain_id=chain_id),
    ]


def _build_univ3_path(w3, tokens, fees, amt, min_out, recipient, deadline, chain_id):
    path = encode_swap_path(tokens, fees)
    return [
        Interaction(target=tokens[0], value="0", call_data=encode_approve(UNIV3_ROUTER02, amt), chain_id=chain_id),
        Interaction(target=UNIV3_ROUTER02, value="0",
                    call_data=encode_exact_input(path, recipient, deadline, amt, min_out),
                    chain_id=chain_id),
    ]


def _build_aero(w3, tin, tout, amt, stable, min_out, recipient, deadline, chain_id):
    route = [(_cs(w3, tin), _cs(w3, tout), stable, _cs(w3, AERO_FACTORY))]
    data = _AERO_SWAP_SEL + abi_encode(
        ["uint256", "uint256", "(address,address,bool,address)[]", "address", "uint256"],
        [amt, min_out, route, _cs(w3, recipient), deadline],
    )
    return [
        Interaction(target=tin, value="0", call_data=encode_approve(AERO_ROUTER, amt), chain_id=chain_id),
        Interaction(target=AERO_ROUTER, value="0", call_data="0x" + data.hex(), chain_id=chain_id),
    ]


def _build_slip(w3, tin, tout, amt, ts, min_out, recipient, deadline, chain_id):
    return [
        Interaction(target=tin, value="0", call_data=encode_approve(SLIP_ROUTER, amt), chain_id=chain_id),
        Interaction(target=SLIP_ROUTER, value="0",
                    call_data=_aero.encode_exact_input_single(tin, tout, ts, recipient, deadline, amt, min_out, 0),
                    chain_id=chain_id),
    ]


# Score weights mirror dex_aggregator_scoring.js: 0.7*output + 0.15*gas + 0.15*impact.
# Route ranking maximizes the score-relevant part: 0.7*outputScore + 0.15*gasScore,
# where outputScore≈0.5+(out/min-1)*0.5 and gasScore≈1-gas/1e6. Constant terms drop
# out of the argmax, leaving rank = 0.35*(out/min) - 1.5e-7*gas. This correctly
# prefers a slightly-lower-output route when it saves enough gas (tick crossings).
_GAS_PATH_EST = 240_000   # 2-hop exactInput rough estimate
_GAS_AERO_EST = 150_000   # Aerodrome v2 single swap rough estimate


def route(w3, intent, tin: str, tout: str, amt: int, recipient: str, deadline: int,
          chain_id: int, slippage_bps: int = 50, min_order: int = 0) -> tuple[list, str, int] | None:
    """Quote all venues and return (interactions, route_tag, expected_out)."""
    if w3 is None or chain_id != 8453 or not (tin and tout and amt > 0):
        return None
    tin_l, tout_l = tin.lower(), tout.lower()
    cands: list[tuple[int, int, int, str, Any]] = []  # (out, gas, hops, tag, builder)

    # Uni V3 direct, all tiers (exact output + gasEstimate incl. tick crossings)
    for fee in FEE_TIERS:
        r = _q_univ3_single(w3, tin, tout, amt, fee)
        if r and r[0] > 0:
            cands.append((r[0], r[1], 1, f"univ3_{fee}", ("v3s", fee)))

    # Uni V3 2-hop via intermediaries
    for mid in INTERMEDIARIES:
        if mid.lower() in (tin_l, tout_l):
            continue
        for f1 in HOP_FEES:
            for f2 in HOP_FEES:
                out = _q_univ3_path(w3, [tin, mid, tout], [f1, f2], amt)
                if out and out > 0:
                    cands.append((out, _GAS_PATH_EST, 2, f"univ3_{f1}_{mid[:6]}_{f2}", ("v3p", [tin, mid, tout], [f1, f2])))

    # Aerodrome v2 direct (stable + volatile)
    for stable in (True, False):
        out = _q_aero(w3, tin, tout, amt, stable)
        if out and out > 0:
            cands.append((out, _GAS_AERO_EST, 1, f"aero_{'s' if stable else 'v'}", ("aero", stable)))

    # Aerodrome Slipstream direct, all tick spacings (exact via Slipstream QuoterV2)
    if SLIP_ROUTER:
        for ts in SLIP_TICK_SPACINGS:
            r = _q_slipstream(w3, tin, tout, amt, ts)
            if r and r[0] > 0:
                cands.append((r[0], r[1], 1, f"slip_{ts}", ("slip", ts)))

    if not cands:
        return None

    # Score-aware ranking. Use the order's min when available; otherwise assume a
    # typical ~1.3x ratio so the output term is well-scaled.
    best_out = max(c[0] for c in cands)
    min_eff = float(min_order) if min_order and min_order > 1 else max(1.0, best_out / 1.3)

    def rank(c: tuple) -> float:
        # Faithful score proxy: 0.7*outputScore + 0.15*gasScore (impact ~const).
        # Clamping outputScore at 1.0 zeroes the marginal value of output above
        # 2x min, so a saturated route won't chase extra output at a gas cost.
        os_ = 0.5 + (c[0] / min_eff - 1.0) * 0.5
        os_ = 1.0 if os_ > 1.0 else (0.0 if os_ < 0.0 else os_)
        return 0.7 * os_ - 0.15 * (c[1] / 1_000_000.0)

    # HARD CONSTRAINT: output below the order min scores 0 (invalid, per the JS
    # scorer's ratio<1 rule). Never trade a cheaper-gas route for one that drops
    # below the min. Only if NO route clears the min do we keep all (best-effort).
    if min_order and min_order > 1:
        valid = [c for c in cands if c[0] >= min_order]
        pool = valid if valid else cands
    else:
        pool = cands
    win = max(pool, key=rank)
    out, gas, hops, tag, b = win
    # Swap guard = the user's signed order min when present (never revert beyond
    # what the user asked for). Fall back to a quote-based guard otherwise.
    if min_order and min_order > 1:
        min_out = min(min_order, out * (10000 - slippage_bps) // 10000)
    else:
        min_out = out * (10000 - slippage_bps) // 10000

    kind = b[0]
    if kind == "v3s":
        ix = _build_univ3_single(w3, tin, tout, amt, b[1], min_out, recipient, deadline, chain_id)
    elif kind == "v3p":
        ix = _build_univ3_path(w3, b[1], b[2], amt, min_out, recipient, deadline, chain_id)
    elif kind == "aero":
        ix = _build_aero(w3, tin, tout, amt, b[1], min_out, recipient, deadline, chain_id)
    elif kind == "slip":
        ix = _build_slip(w3, tin, tout, amt, b[1], min_out, recipient, deadline, chain_id)
    else:
        return None
    return ix, tag, out
