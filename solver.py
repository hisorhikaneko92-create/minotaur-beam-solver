"""Reference solver for Subnet 112 (Minotaur).

This is the file miners fork to ship their own strategy. The validator
harness imports ``SOLVER_CLASS`` from this module and calls
``generate_plan(intent, state, snapshot)`` on every order.

Default behaviour comes from ``BaselineSwapSolver`` in
``common/baseline_solver.py``, which on Base routes across both
Uniswap V3 and Aerodrome Slipstream pools, picks the best output
across DEXes, and falls back to multi-hop through common intermediary
tokens (WETH, USDC) when no direct pool wins.

To beat that baseline, override ``generate_plan`` (or any other method)
on ``MinerSolver`` below — for example by adding new DEXes, splitting a
trade across pools, learning routes from past orders, or pre-computing
plans on a faster path than RPC discovery allows.

The validator's screening pipeline builds this repo as a Docker image
``FROM ghcr.io/subnet112/solver-base:v1`` and runs the runner harness,
which loads ``SOLVER_CLASS`` from ``/app/solver/solver.py``.
"""

from __future__ import annotations

import logging
import os
import time

from strategies.dex_aggregator.baseline_solver import BaselineSwapSolver
from strategies.dex_aggregator import beam_router
from minotaur_subnet.sdk.intent_solver import SolverMetadata
from minotaur_subnet.shared.types import ExecutionPlan

logger = logging.getLogger(__name__)


SOLVER_NAME = os.environ.get("MINOTAUR_SOLVER_NAME", "beam-aggregator")
SOLVER_VERSION = os.environ.get("MINOTAUR_SOLVER_VERSION", "1.0.0")
SOLVER_AUTHOR = os.environ.get("MINOTAUR_SOLVER_AUTHOR", "miner")


class MinerSolver(BaselineSwapSolver):
    """Reference solver — fork this repo and edit this class to ship
    your own strategy. The default delegates entirely to the upstream
    ``BaselineSwapSolver``, which already does cross-DEX routing
    (Uniswap V3 + Aerodrome Slipstream on Base) and multi-hop fallback.
    """

    def metadata(self) -> SolverMetadata:
        base = super().metadata()
        return SolverMetadata(
            name=SOLVER_NAME,
            version=SOLVER_VERSION,
            author=SOLVER_AUTHOR,
            description="Aggregating router: Uni V3 (all tiers, single+2hop, QuoterV2-exact) + Aerodrome v2",
            supported_chains=base.supported_chains,
            supported_intent_types=base.supported_intent_types,
        )

    def generate_plan(self, intent, state, snapshot=None) -> ExecutionPlan:
        """Beam aggregating router for same-chain Base swaps; baseline otherwise.

        Quotes a superset of venues exactly (QuoterV2 + Aerodrome) and picks
        the best executable route. Any failure or unsupported intent falls
        back to the upstream BaselineSwapSolver so we never regress.
        """
        try:
            chain_id = state.chain_id or (snapshot.chain_id if snapshot else 8453)
            raw = state.raw_params_view() if hasattr(state, "raw_params_view") else (getattr(state, "raw_params", {}) or {})
            # Defer cross-chain / substrate / rebalance intents to the baseline.
            if raw.get("dest_chain_id") or raw.get("alpha_netuid") or raw.get("owner_ss58"):
                return super().generate_plan(intent, state, snapshot)
            params = self._normalized_swap_params(intent, state)
            tin = params.get("input_token")
            tout = params.get("output_token")
            amt = int(params.get("input_amount", 0) or 0)
            in_chain = params.get("_input_chain", chain_id)
            out_chain = params.get("_output_chain", chain_id)
            recipient = state.contract_address or params.get("receiver") or state.owner
            if (chain_id == 8453 and in_chain == out_chain == 8453 and tin and tout and amt > 0):
                w3 = self._get_web3(chain_id)
                slip = self._processor.slippage_bps if self._processor else 50
                deadline = int(time.time()) + 600
                min_order = int(params.get("min_output_amount", 0) or 0)
                r = beam_router.route(w3, intent, tin, tout, amt, recipient, deadline, chain_id,
                                      slippage_bps=slip, min_order=min_order)
                if r is not None:
                    interactions, tag, exp_out = r
                    logger.info("beam route %s exp_out=%s for %s->%s amt=%s", tag, exp_out, tin[:8], tout[:8], amt)
                    return ExecutionPlan(
                        intent_id=intent.app_id, interactions=interactions,
                        deadline=deadline, nonce=state.nonce,
                        metadata={"route": "beam_" + tag, "expected_out": str(exp_out),
                                  "input_token": tin, "output_token": tout,
                                  "input_amount": str(amt), "chain_id": chain_id},
                    )
        except Exception as exc:
            logger.warning("beam router failed (%s) — falling back to baseline", exc)
        return super().generate_plan(intent, state, snapshot)


SOLVER_CLASS = MinerSolver
