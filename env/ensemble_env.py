"""
env/ensemble_env.py
===================
AgentCast RL environment (Gym-style).

Each episode corresponds to an (init_time, lead_h) pair.
The agent may make at most max_tool_steps tool calls;
the final reward is computed when the episode terminates.

Core data structure: EpisodeState — mutable state within an episode.
Core class: EnsembleEnv — the environment driving the 4-agent pipeline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .model_cache import ModelCache, ModelForecast, _STD_LAT, _STD_LON, _STD_H, _STD_W
from .state_encoder import StateEncoder
from .reward import RewardComputer, RewardComponents

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# EpisodeState: all mutable state within an episode
# ------------------------------------------------------------------

class EpisodeState:
    """
    State container for a single episode.

    Created by EnsembleEnv.reset(); modified by tool functions inside step().
    """

    def __init__(
        self,
        init_time: datetime,
        lead_h: int,
        forecasts: Dict[str, ModelForecast],
        era5_gt: Dict[str, np.ndarray],     # {var → (H,W)} standard grid
        climatology: Optional[Dict[str, np.ndarray]],
        reward_computer: RewardComputer,
        max_tool_steps: int = 4,
    ):
        self.init_time = init_time
        self.lead_h = lead_h
        self.forecasts = forecasts           # raw model forecasts
        self.era5_gt = era5_gt
        self.climatology = climatology
        self.reward_computer = reward_computer
        self.max_tool_steps = max_tool_steps

        self.available_models: List[str] = sorted(forecasts.keys())

        # Initial weights: equal weighting
        n = len(self.available_models)
        self.current_weights: Dict[str, float] = {m: 1.0 / n for m in self.available_models}

        # Lead-time-varying weight scheme (optional)
        self.lead_time_weights: Optional[Dict[int, Dict[str, float]]] = None

        # Current blended forecast (always on the standard 721×1440 grid)
        self.blended_forecast: Dict[str, np.ndarray] = {}
        self.blend_forecast()   # initialise with equal-weight blend

        # Equal-weight ensemble mean (baseline, fixed)
        self.emean_forecast: Dict[str, np.ndarray] = dict(self.blended_forecast)

        # Step history
        self.step_history: List[dict] = []
        self.done: bool = False
        self.final_summary: str = ""
        self.final_confidence: float = 1.0

        # Standard grid coordinates (used by tool functions)
        self.std_lat = _STD_LAT
        self.std_lon = _STD_LON

    def blend_forecast(self) -> None:
        """
        Recompute the blended forecast from current_weights and store in blended_forecast.
        Only processes the 8 key variables.
        """
        KEY_VARS = ["z_500", "z_250", "t_850", "t_500", "u_500", "v_500", "t2m", "msl"]

        for var in KEY_VARS:
            valid = {}
            for m, w in self.current_weights.items():
                if w <= 1e-9:
                    continue
                if m not in self.forecasts:
                    continue
                arr = self.forecasts[m].get_std_grid(var)
                if arr is not None:
                    valid[m] = (w, arr.astype(np.float32))

            if not valid:
                continue

            total_w = sum(w for w, _ in valid.values())
            blended = np.zeros((_STD_H, _STD_W), dtype=np.float32)
            for w, arr in valid.values():
                blended += (w / total_w) * arr
            self.blended_forecast[var] = blended

    def compute_intermediate_skill(self) -> float:
        """
        Fast intermediate skill score (1° downsampling, z_500 only).
        Used for immediate feedback after each tool-call step.
        """
        if "z_500" not in self.era5_gt or "z_500" not in self.blended_forecast:
            return 0.0

        step = 4  # approximately 1° resolution
        gt_ds = self.era5_gt["z_500"][::step, ::step].astype(np.float64)
        pred_a_ds = self.blended_forecast["z_500"][::step, ::step].astype(np.float64)
        pred_e_ds = self.emean_forecast["z_500"][::step, ::step].astype(np.float64)
        lat_ds = self.std_lat[::step]

        w1d = np.cos(np.deg2rad(lat_ds))
        w1d = np.clip(w1d, 0.0, None) / (w1d.mean() + 1e-12)
        w2d = w1d[:, None] * np.ones((1, gt_ds.shape[1]))

        def wrmse(p, g):
            return float(np.sqrt(np.sum(w2d * (p - g)**2) / np.sum(w2d)))

        wrmse_a = wrmse(pred_a_ds, gt_ds)
        wrmse_e = wrmse(pred_e_ds, gt_ds)
        if wrmse_e < 1e-9:
            return 0.0
        return (wrmse_e - wrmse_a) / wrmse_e


# ------------------------------------------------------------------
# EnsembleEnv: RL environment
# ------------------------------------------------------------------

class EnsembleEnv:
    """
    AgentCast RL environment.

    Used for GRPO rollout generation:

        env = EnsembleEnv(cfg_root, cache_root, era5_root)
        state = env.reset(init_time, lead_h)
        obs = env.get_observation(state)

        # Planner generates LLM output
        llm_output = planner.generate(obs)
        parsed, tool_result = executor.execute_from_llm_output(llm_output, state)
        _, violations = verifier.verify(state)
        state.step_history.append({...})

        if state.done or len(state.step_history) >= max_tool_steps:
            reward = env.compute_reward(state, violations)
    """

    def __init__(
        self,
        cfg_root: Path,
        cache_root: Path,
        era5_root: Optional[Path] = None,
        bench_root: Optional[Path] = None,
        max_tool_steps: int = 4,
        models: Optional[List[str]] = None,
        reward_cfg: Optional[dict] = None,
    ):
        self.cfg_root = Path(cfg_root)
        self.max_tool_steps = max_tool_steps

        self.model_cache = ModelCache(
            cfg_root=self.cfg_root,
            cache_root=cache_root,
            era5_root=era5_root,
            bench_root=bench_root,
            models=models,
        )
        self.state_encoder = StateEncoder(self.cfg_root)
        self.reward_computer = RewardComputer(**(reward_cfg or {}))

    # ------------------------------------------------------------------
    # Environment interface
    # ------------------------------------------------------------------

    def reset(
        self,
        init_time: datetime,
        lead_h: int,
        models: Optional[List[str]] = None,
        climatology: Optional[Dict[str, np.ndarray]] = None,
    ) -> EpisodeState:
        """
        Reset the environment to start a new episode.

        Parameters
        ----------
        init_time   : forecast initialisation time
        lead_h      : forecast lead time (hours)
        models      : model subset to use (None means all)
        climatology : {var → (H,W)} ERA5 climatology (used for ACC and nudge tools)

        Returns
        -------
        EpisodeState — initial state of the episode
        """
        # Load all model forecasts
        forecasts = self.model_cache.load_forecasts(init_time, lead_h, models)
        if not forecasts:
            raise RuntimeError(
                f"No model forecasts available: init={init_time}, lead={lead_h}h"
            )

        # Load ERA5 ground truth
        era5_gt = self._load_era5_gt(init_time, lead_h)

        state = EpisodeState(
            init_time=init_time,
            lead_h=lead_h,
            forecasts=forecasts,
            era5_gt=era5_gt,
            climatology=climatology,
            reward_computer=self.reward_computer,
            max_tool_steps=self.max_tool_steps,
        )

        logger.info(
            f"[EnsembleEnv] reset: init={init_time.strftime('%Y%m%d%H')}, "
            f"lead={lead_h}h, models={list(forecasts.keys())}"
        )
        return state

    def get_observation(
        self,
        state: EpisodeState,
        current_weights: Optional[Dict[str, float]] = None,
    ) -> str:
        """
        Generate the LLM observation text for the current episode.
        """
        return self.state_encoder.encode(
            init_time=state.init_time,
            lead_h=state.lead_h,
            forecasts=state.forecasts,
            current_weights=current_weights or state.current_weights,
            step_history=state.step_history,
        )

    def compute_reward(
        self,
        state: EpisodeState,
        violations: Optional[List[str]] = None,
    ) -> RewardComponents:
        """
        Compute the reward at episode termination.
        """
        return self.reward_computer.compute(
            agent_forecast=state.blended_forecast,
            emean_forecast=state.emean_forecast,
            era5_gt=state.era5_gt,
            lat=_STD_LAT,
            lead_h=state.lead_h,
            violation_flags=violations or [],
            climatology=state.climatology,
            agent_weights=state.current_weights,
        )

    def is_done(self, state: EpisodeState) -> bool:
        """Return whether the episode has ended."""
        return state.done or len(state.step_history) >= self.max_tool_steps

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _load_era5_gt(
        self, init_time: datetime, lead_h: int
    ) -> Dict[str, np.ndarray]:
        """
        Load ERA5 ground truth (key variables on the standard grid).

        Current implementation: loads from the model_cache era5_gt_{lead} cache file.
        If the cache does not exist, returns an empty dict (reward computation will warn).
        """
        valid_time = init_time + timedelta(hours=lead_h)
        cache_path = (
            self.model_cache.cache_root
            / init_time.strftime("%Y%m%d%H")
            / f"era5_gt_lead{lead_h:03d}.npz"
        )

        if cache_path.exists():
            data = np.load(cache_path, allow_pickle=False)
            KEY_VARS = ["z_500", "z_250", "t_850", "t_500", "u_500", "v_500", "t2m", "msl"]
            result = {}
            for var in KEY_VARS:
                if f"var_{var}" in data:
                    result[var] = data[f"var_{var}"].astype(np.float32)
            return result

        # Online loading (requires the NWP-Benchmark data reader)
        return self._load_era5_gt_online(valid_time)

    def _load_era5_gt_online(self, valid_time: datetime) -> Dict[str, np.ndarray]:
        """
        Read ground truth online from the ERA5 NPY archive (requires NWP-Benchmark path).
        """
        import sys
        bench_root = self.model_cache.bench_root
        if str(bench_root) not in sys.path:
            sys.path.insert(0, str(bench_root))

        try:
            from src.common.data_reader import load_snapshot_by_channel_names
        except ImportError:
            logger.warning("[EnsembleEnv] cannot import NWP-Benchmark data_reader, returning empty ground truth")
            return {}

        era5_root = self.model_cache.era5_root
        ALL_NAMES = ["z_500", "z_250", "t_850", "t_500", "u_500", "v_500", "t2m", "msl"]

        try:
            arr = load_snapshot_by_channel_names(
                valid_time, ALL_NAMES,
                root=era5_root,
                flip_north_south=True,
            )  # (V, H, W)
            return {name: arr[i].astype(np.float32) for i, name in enumerate(ALL_NAMES)}
        except Exception as e:
            logger.warning(f"[EnsembleEnv] ERA5 online read failed for {valid_time}: {e}")
            return {}
