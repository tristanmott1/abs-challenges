import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import PowerNorm
from scipy.ndimage import gaussian_filter, map_coordinates

from config import (
  BATTER_PRIORS, BATTER_VISIONS, CATCHER_PRIORS, CATCHER_VISIONS,
  FILE_PATH, THRESHOLDS,
  BALL_RADIUS as ball_radius, ZONE_HALF_WIDTH as zone_half_width,
  GRID_STEP as grid_step, PRIOR_BANDWIDTH as prior_bandwidth,
  POINTS_PER_CELL as points_per_cell, X_LIMIT as x_limit, Z_LIMIT as z_limit,
)


if __name__ == "__main__":
  os.makedirs(f"{FILE_PATH}data", exist_ok=True)
  os.makedirs(f"{FILE_PATH}figures", exist_ok=True)

  # Read clean play-by-play
  pbp_df = pd.read_csv(f"{FILE_PATH}data/pbp_clean.csv")

  # Calculate average strike zone dimensions
  heights = pbp_df["sz_top"] - pbp_df["sz_bot"]
  centers = (pbp_df["sz_top"] + pbp_df["sz_bot"]) / 2
  zone_height = heights.mean()
  zone_center = centers.mean()
  # Normalize vertical locations and strike zone boundaries
  pbp_df["plate_z"] = zone_center + (pbp_df["plate_z"] - centers) * zone_height / heights
  pbp_df["sz_bot"] = zone_center - zone_height / 2
  pbp_df["sz_top"] = zone_center + zone_height / 2
  # Add signed distance from baseball to standardized strike zone
  dx = np.abs(pbp_df["plate_x"]) - zone_half_width
  dz = np.maximum(pbp_df["sz_bot"] - pbp_df["plate_z"], pbp_df["plate_z"] - pbp_df["sz_top"])
  pbp_df["zone_distance"] = np.sqrt(np.maximum(dx, 0)**2 + np.maximum(dz, 0)**2) + np.minimum(np.maximum(dx, dz), 0) - ball_radius

  # Define pitch outcome indices (index 0 reserved for unsuccessful challenge)
  outcome_map = {"ball": 1, "hit_by_pitch": 2, "called_strike": 3, "swinging_strike": 4,
                 "foul": 5, "no_hit": 6, "single": 7, "double": 8, "triple": 9, "home_run": 10}
  # Determine the original outcome of each pitch
  outcomes = pbp_df["original_pitch_outcome"].where(pbp_df["original_pitch_outcome"] != "hit_into_play", pbp_df["pa_outcome"])
  outcome_indices = outcomes.map(outcome_map)
  count_indices = pbp_df["count_state"]
  # Count observed pitch outcomes for each count state
  baseline = np.zeros((12, 11))
  valid = outcome_indices.notna() & count_indices.between(0, 11)
  np.add.at(baseline, (count_indices[valid].astype(int), outcome_indices[valid].astype(int)), 1)
  # Remove two-strike fouls, which do not change the count
  for count in range(12):
    if count % 3 == 2:
      baseline[count, 5] = 0
  # Normalize to obtain probability distributions
  if np.any(baseline.sum(axis=1) == 0):
    raise ValueError("At least one count state has no valid observations")
  baseline /= baseline.sum(axis=1, keepdims=True)
  # Validate
  assert baseline.shape == (12, 11)
  assert np.allclose(baseline.sum(axis=1), 1)

  # Construct spatial grid centered on the standardized strike zone
  x_grid = np.arange(-x_limit, x_limit + grid_step / 2, grid_step)
  z_grid = np.arange(-z_limit, z_limit + grid_step / 2, grid_step)
  X, Z = np.meshgrid(x_grid, z_grid)
  # Calculate fraction of each grid cell within the expanded strike zone
  strike_mask = np.zeros_like(X, dtype=float)
  for off_x in np.linspace(-0.5 + 0.5 / points_per_cell, 0.5 - 0.5 / points_per_cell, points_per_cell):
    for off_z in np.linspace(-0.5 + 0.5 / points_per_cell, 0.5 - 0.5 / points_per_cell, points_per_cell):
      dx = np.maximum(np.abs(X + off_x * grid_step) - zone_half_width, 0)
      dz = np.maximum(np.abs(Z + off_z * grid_step) - zone_height / 2, 0)
      strike_mask += (dx**2 + dz**2 <= ball_radius**2).astype(float) / points_per_cell ** 2
  # Define histogram bin edges and uniform prior
  x_edges = np.arange(len(x_grid) + 1) * grid_step - x_limit - grid_step / 2
  z_edges = np.arange(len(z_grid) + 1) * grid_step - z_limit - grid_step / 2
  uniform_prior = np.ones_like(X) / X.size
  # Construct empirical spatial priors for both roles using all counts
  empirical_priors = {}
  for role, outcome in [("catcher", "ball"), ("batter", "called_strike")]:
    selected = pbp_df[pbp_df["original_pitch_outcome"] == outcome]
    x = selected["plate_x"].to_numpy(dtype=float)
    z = selected["plate_z"].to_numpy(dtype=float) - zone_center
    valid = np.isfinite(x) & np.isfinite(z)
    # Estimate and smooth empirical spatial prior
    empirical_prior, _, _ = np.histogram2d(z[valid], x[valid], bins=[z_edges, x_edges])
    empirical_prior = (empirical_prior + empirical_prior[:, ::-1]) / 2
    empirical_prior = gaussian_filter(empirical_prior, prior_bandwidth / grid_step,
                                      mode="constant", cval=0)
    if empirical_prior.sum() == 0:
      raise ValueError(f"Cannot estimate {role} prior")
    empirical_prior /= empirical_prior.sum()
    empirical_priors[role] = empirical_prior
  # Validate priors
  assert all(np.isclose(prior.sum(), 1) for prior in empirical_priors.values())

  # Plot empirical spatial priors
  fig, axes = plt.subplots(1, 2, figsize=(8, 5), sharex=True, sharey=True, constrained_layout=True)
  vmax = max(prior.max() for prior in empirical_priors.values()) / grid_step**2
  norm = PowerNorm(gamma=0.4, vmin=0, vmax=vmax)
  for ax, role in zip(axes, ["catcher", "batter"]):
    prior = empirical_priors[role] / grid_step**2
    im = ax.imshow(prior, extent=[x_edges[0], x_edges[-1], z_edges[0] + zone_center, z_edges[-1] + zone_center],
                   origin="lower", cmap="coolwarm", norm=norm)
    ax.plot([-zone_half_width, zone_half_width, zone_half_width, -zone_half_width, -zone_half_width],
            [zone_center - zone_height / 2, zone_center - zone_height / 2,
             zone_center + zone_height / 2, zone_center + zone_height / 2, zone_center - zone_height / 2],
            "k", linewidth=1.5)
    ax.set_title(f"{role.title()} Prior (Called {'Ball' if role == 'catcher' else 'Strike'})")
    ax.set_xlabel("Horizontal Location (ft)")
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(zone_center - 1.75, zone_center + 1.75)
  axes[0].set_ylabel("Vertical Location (ft)")
  plt.savefig(f"{FILE_PATH}figures/priors.png", dpi=300)
  plt.show()
  plt.close()

  # Calculate challenge probabilities for each role, vision, prior, and threshold
  challenge_probs = {}
  for role, outcome, visions, priors in [
    ("catcher", "ball", CATCHER_VISIONS, CATCHER_PRIORS),
    ("batter", "called_strike", BATTER_VISIONS, BATTER_PRIORS)]:
    # Select pitches relevant to this role
    selected = pbp_df[pbp_df["original_pitch_outcome"] == outcome]
    x = selected["plate_x"].to_numpy(dtype=float)
    z = selected["plate_z"].to_numpy(dtype=float) - zone_center
    valid = np.isfinite(x) & np.isfinite(z) & np.isfinite(selected["zone_distance"].to_numpy(dtype=float))
    coords = [(z[valid] + z_limit) / grid_step, (x[valid] + x_limit) / grid_step]
    # Initialize challenge probabilities (pitch, vision, prior, threshold)
    probs = np.full((len(selected), len(visions), len(priors), len(THRESHOLDS)), np.nan)
    for i, vision in enumerate(visions):
      std = vision / 12 / grid_step
      for j, prior_weight in enumerate(priors):
        # Construct spatial prior
        prior = (1 - prior_weight) * uniform_prior + prior_weight * empirical_priors[role]
        # Calculate posterior probability that the pitch was a ball
        denominator = gaussian_filter(prior, std, mode="constant", cval=0)
        numerator = gaussian_filter(prior * (1 - strike_mask), std, mode="constant", cval=0)
        ball_prob = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
        # Calculate probability of challenging for each threshold
        for k, threshold in enumerate(THRESHOLDS):
          challenge_mask = (ball_prob > threshold) if role == "batter" else (1 - ball_prob > threshold)
          challenge_grid = gaussian_filter(challenge_mask.astype(float), std, mode="constant", cval=1 if role == "batter" else 0)
          probs[valid, i, j, k] = map_coordinates(challenge_grid, coords, order=1, mode="constant", cval=1 if role == "batter" else 0)
    challenge_probs[role] = np.clip(probs, 0, 1)

  # Limit to called balls and called strikes
  called_df = pbp_df[pbp_df["original_pitch_outcome"].isin(["ball", "called_strike"])].reset_index(drop=True)
  # Add the actual success
  called_df["possible_success"] = (((called_df["original_pitch_outcome"] == "ball") & (called_df["zone_distance"] <= 0)) |
    ((called_df["original_pitch_outcome"] == "called_strike") & (called_df["zone_distance"] > 0)))
  called_df.loc[called_df["original_pitch_outcome"] != called_df["pitch_outcome"], "possible_success"] = True
  called_df.loc[called_df["is_challenge"] & (called_df["challenge_success"] == False), "possible_success"] = False
  cols = ["pitch_index", "game_type", "inning", "is_top", "score_margin", "outs",
    "on_3b", "on_2b", "on_1b", "balls", "strikes", "count_state",
    "original_pitch_outcome", "home_challenges_remaining", "away_challenges_remaining",
    "challenge_pos", "challenge_player", "player_name",
    "challenge_team", "is_challenge", "challenge_success", "possible_success"]
  called_df = called_df[cols].reset_index(drop=True)
  # Identify which role would challenge each pitch
  called_df["challenge_role"] = np.where(called_df["original_pitch_outcome"] == "ball", "catcher", "batter")
  # Construct challenge probability array (pitch, vision, prior, threshold)
  if len(CATCHER_PRIORS) != len(BATTER_PRIORS) or len(CATCHER_VISIONS) != len(BATTER_VISIONS):
    raise ValueError("Batter and catcher probability grids must have matching dimensions")
  n_visions = len(CATCHER_VISIONS)
  n_priors = len(CATCHER_PRIORS)
  n_thresholds = len(THRESHOLDS)
  prob_array = np.full((len(called_df), n_visions, n_priors, n_thresholds), np.nan, dtype=np.float32)
  # Assign challenge probabilities for each role
  for role in ["catcher", "batter"]:
    selected = (called_df["challenge_role"] == role).to_numpy()
    probs = challenge_probs[role]
    if probs.shape != (selected.sum(), n_visions, n_priors, n_thresholds):
      raise ValueError(f"Challenge probability dimensions do not match for {role}")
    prob_array[selected] = probs
  # Validate probabilities
  assert called_df["pitch_index"].is_unique
  assert np.isfinite(prob_array).all()
  assert np.all((prob_array >= 0) & (prob_array <= 1))

  # Initialize transition arrays (vision, prior, threshold, count, outcome)
  catcher_transitions = np.broadcast_to(baseline, (len(CATCHER_VISIONS), len(CATCHER_PRIORS), len(THRESHOLDS) + 1, 12, 11)).copy()
  batter_transitions = np.broadcast_to(baseline, (len(BATTER_VISIONS), len(BATTER_PRIORS), len(THRESHOLDS) + 1, 12, 11)).copy()
  # Initialize successful challenge probability arrays
  catcher_success_probs = np.zeros_like(catcher_transitions)
  batter_success_probs = np.zeros_like(batter_transitions)
  # Build transitions for each role
  for role, transitions, success_probs, called_index, success_index in [
    ("catcher", catcher_transitions, catcher_success_probs, 1, 3),
    ("batter", batter_transitions, batter_success_probs, 3, 1)]:
    # Extract challenge probabilities, success indicators, and counts
    role_df = called_df[called_df["challenge_role"] == role]
    probs = challenge_probs[role]
    if probs.shape != (len(role_df), transitions.shape[0], transitions.shape[1], len(THRESHOLDS)):
      raise ValueError(f"Challenge probability dimensions do not match for {role}")
    successes = role_df["possible_success"].to_numpy(dtype=bool)
    counts = (3 * role_df["balls"] + role_df["strikes"]).to_numpy()
    # Construct count-specific transitions
    for count in range(12):
      selected = counts == count
      if not selected.any():
        raise ValueError(f"No {role} observations for count {count}")
      # Calculate expected fractions of successful and unsuccessful challenges
      selected_probs = probs[selected]
      selected_successes = successes[selected][:, None, None, None]
      successful = (selected_probs * selected_successes).mean(axis=0)
      unsuccessful = (selected_probs * ~selected_successes).mean(axis=0)
      # Transfer probability mass from original calls to challenge outcomes
      call_mass = baseline[count, called_index]
      successful_mass = call_mass * successful
      unsuccessful_mass = call_mass * unsuccessful
      transitions[:, :, 1:, count, called_index] -= successful_mass + unsuccessful_mass
      transitions[:, :, 1:, count, success_index] += successful_mass
      transitions[:, :, 1:, count, 0] += unsuccessful_mass
      # Calculate fraction of opposite calls resulting from successful challenges
      opposite_mass = transitions[:, :, 1:, count, success_index]
      success_probs[:, :, 1:, count, success_index] = np.divide(successful_mass, opposite_mass, out=np.zeros_like(successful_mass), where=opposite_mass > 0)
  # Validate transition distributions
  assert np.allclose(catcher_transitions.sum(axis=4), 1)
  assert np.allclose(batter_transitions.sum(axis=4), 1)
  assert np.all((catcher_transitions >= -1e-12) & (catcher_transitions <= 1 + 1e-12))
  assert np.all((batter_transitions >= -1e-12) & (batter_transitions <= 1 + 1e-12))

  # Define base-running outcome indices
  base_outcome_map = {"ball": 0, "hit_by_pitch": 0, "called_strike": 1, "swinging_strike": 1,
                      "no_hit": 2, "single": 3, "double": 4, "triple": 5, "home_run": 6}
  base_outcome_names = np.array(["walk_or_hbp", "strikeout", "no_hit", "single", "double", "triple", "home_run"])
  # Keep only the final pitch of each PA
  pa_keys = ["game_pk", "inning", "is_top", "at_bat_number"]
  pa_df = pbp_df.sort_values(pa_keys + ["pitch_number"]).drop_duplicates(pa_keys, keep="last").copy()
  outcomes = pa_df["pitch_outcome"].where(pa_df["pitch_outcome"] != "hit_into_play", pa_df["pa_outcome"])
  pa_df["outcome_index"] = outcomes.map(base_outcome_map)
  # Count observed base-running transitions
  base_runner_transitions = np.zeros((24, 7, 28))
  valid = pa_df["final_state24"].between(0, 23) & pa_df["next_state24"].between(0, 27) & pa_df["outcome_index"].notna()
  valid_df = pa_df.loc[valid]
  np.add.at(base_runner_transitions, (valid_df["final_state24"].astype(int).values,
                          valid_df["outcome_index"].astype(int).values,
                          valid_df["next_state24"].astype(int).values), 1)
  # Normalize observed distributions and fill missing combinations
  for state24 in range(24):
    outs = state24 // 8
    on_3b = (state24 // 4) % 2
    on_2b = (state24 // 2) % 2
    on_1b = state24 % 2
    for outcome in range(7):
      total = base_runner_transitions[state24, outcome].sum()
      if total > 0:
        base_runner_transitions[state24, outcome] /= total
        continue
      # Approximate unobserved outcomes using standard baseball transitions
      new_outs = outs
      new_on_3b = on_3b
      new_on_2b = on_2b
      new_on_1b = on_1b
      runs = 0
      if outcome == 0:
        runs = int(on_1b and on_2b and on_3b)
        new_on_3b = int(on_3b or (on_1b and on_2b))
        new_on_2b = int(on_2b or on_1b)
        new_on_1b = 1
      elif outcome in [1, 2]:
        new_outs += 1
      elif outcome == 3:
        runs = on_3b
        new_on_3b = on_2b
        new_on_2b = on_1b
        new_on_1b = 1
      elif outcome == 4:
        runs = on_3b + on_2b
        new_on_3b = on_1b
        new_on_2b = 1
        new_on_1b = 0
      elif outcome == 5:
        runs = on_1b + on_2b + on_3b
        new_on_3b = 1
        new_on_2b = 0
        new_on_1b = 0
      elif outcome == 6:
        runs = on_1b + on_2b + on_3b + 1
        new_on_3b = 0
        new_on_2b = 0
        new_on_1b = 0
      next_state24 = 24 + runs if new_outs == 3 else new_outs * 8 + new_on_3b * 4 + new_on_2b * 2 + new_on_1b
      base_runner_transitions[state24, outcome, next_state24] = 1
  # Validate possible transitions and inferred run counts
  valid_next = np.zeros((24, 28), dtype=bool)
  for state24 in range(24):
    init_outs = state24 // 8
    init_runners = (state24 // 4) % 2 + (state24 // 2) % 2 + state24 % 2
    for next_state24 in range(28):
      if next_state24 >= 24:
        runs = next_state24 - 24
        valid_next[state24, next_state24] = init_runners + 1 >= 3 - init_outs + runs
      else:
        next_outs = next_state24 // 8
        next_runners = (next_state24 // 4) % 2 + (next_state24 // 2) % 2 + next_state24 % 2
        runs = init_runners + 1 - next_runners - (next_outs - init_outs)
        valid_next[state24, next_state24] = next_outs >= init_outs and 0 <= runs <= 4
  assert base_runner_transitions.shape == (24, 7, 28)
  assert np.allclose(base_runner_transitions.sum(axis=2), 1)
  assert not np.any((base_runner_transitions > 0) & ~valid_next[:, None, :])

  # Define transition metadata
  thresholds = np.concatenate(([1.0], THRESHOLDS))
  outcome_names = np.array(["unsuccessful_challenge"] + list(outcome_map.keys()))
  # Save catcher transitions
  np.savez_compressed(f"{FILE_PATH}data/catcher_transitions.npz",
    transitions=catcher_transitions,
    success_probs=catcher_success_probs,
    visions=np.array(CATCHER_VISIONS),
    vision_errors=np.array(CATCHER_VISIONS),
    prior_weights=np.array(CATCHER_PRIORS),
    thresholds=thresholds,
    outcome_names=outcome_names)
  # Save batter transitions
  np.savez_compressed(f"{FILE_PATH}data/batter_transitions.npz",
    transitions=batter_transitions,
    success_probs=batter_success_probs,
    visions=np.array(BATTER_VISIONS),
    vision_errors=np.array(BATTER_VISIONS),
    prior_weights=np.array(BATTER_PRIORS),
    thresholds=thresholds,
    outcome_names=outcome_names)
  # Save base-running transitions
  np.savez_compressed(f"{FILE_PATH}data/base_runner_transitions.npz",
    transitions=base_runner_transitions,
    outcome_names=base_outcome_names)
  # Save called pitch metadata and challenge probability array
  called_df.to_csv(f"{FILE_PATH}data/pbp_called.csv", index=False)
  np.savez_compressed(f"{FILE_PATH}data/challenge_probs.npz",
    probs=prob_array,
    pitch_index=called_df["pitch_index"].to_numpy(),
    batter_visions=BATTER_VISIONS,
    catcher_visions=CATCHER_VISIONS,
    batter_priors=BATTER_PRIORS,
    catcher_priors=CATCHER_PRIORS,
    thresholds=THRESHOLDS)

  # Define posterior visualization parameters
  PRIOR_WEIGHTS = [0, 0.5, 1]
  VISION_ERRORS = [2.0, 2.5, 3.0]
  PITCH_X = 0.9
  PITCH_Z = 3.2
  GAMMA = 0.2
  # Convert pitch location to centered coordinates
  pitch_x = PITCH_X
  pitch_z = PITCH_Z - zone_center
  # Calculate posterior distributions
  posterior_grids = {}
  posterior_ball_probs = {}
  for prior_weight in PRIOR_WEIGHTS:
    prior = (1 - prior_weight) * uniform_prior + prior_weight * empirical_priors["batter"]
    for vision in VISION_ERRORS:
      std = vision / 12
      likelihood = np.exp(-((X - pitch_x)**2 + (Z - pitch_z)**2) / (2 * std**2))
      posterior = prior * likelihood
      posterior /= posterior.sum()
      posterior_grids[(prior_weight, vision)] = posterior / grid_step**2
      posterior_ball_probs[(prior_weight, vision)] = 100 * np.sum(posterior * (1 - strike_mask))
  # Plot posterior distributions
  fig, axes = plt.subplots(3, 3, figsize=(12, 12), sharex=True, sharey=True, constrained_layout=True)
  fig.suptitle("Batter Posterior Given Called Strike Observation\n(with 95% confidence contours)", fontsize=16)
  fig.supxlabel("Horizontal Location (ft)")
  fig.supylabel("Vertical Location (ft)")
  vmax = max(grid.max() for grid in posterior_grids.values())
  norm = PowerNorm(gamma=GAMMA, vmin=0, vmax=vmax)
  for i, prior_weight in enumerate(PRIOR_WEIGHTS):
    for j, vision in enumerate(VISION_ERRORS):
      ax = axes[i, j]
      posterior_density = posterior_grids[(prior_weight, vision)]
      posterior_ball_prob = posterior_ball_probs[(prior_weight, vision)]
      im = ax.imshow(posterior_density, extent=[x_edges[0], x_edges[-1], z_edges[0] + zone_center, z_edges[-1] + zone_center],
                     origin="lower", cmap="coolwarm", norm=norm)
      # Calculate 95% highest-posterior-density contour
      sorted_density = np.sort(posterior_density.ravel())[::-1]
      cumulative_mass = np.cumsum(sorted_density * grid_step**2)
      level_95 = sorted_density[np.searchsorted(cumulative_mass, 0.95)]
      ax.contour(X, Z + zone_center, posterior_density, levels=[level_95], colors="k", linestyles="--", linewidths=1.5)
      ax.plot([-zone_half_width, zone_half_width, zone_half_width, -zone_half_width, -zone_half_width],
              [zone_center - zone_height / 2, zone_center - zone_height / 2,
               zone_center + zone_height / 2, zone_center + zone_height / 2, zone_center - zone_height / 2],
              "k", linewidth=1.5)
      ax.plot(PITCH_X, PITCH_Z, "kx", markersize=11, markeredgewidth=2.5)
      ax.set_xlim(-1, 1.6)
      ax.set_ylim(1.5, 4)
      ax.set_aspect("equal")
      ax.set_title(f"Vision = {vision:g}\", Prior = {prior_weight:g}, P(Ball) = {posterior_ball_prob:.0f}%", fontsize=11)
  plt.savefig(f"{FILE_PATH}figures/batter_posteriors.png", dpi=300)
  plt.show()
  plt.close()

  # Define posterior visualization parameters
  PRIOR_WEIGHTS = [0, 0.5, 1]
  VISION_ERRORS = [1.2, 1.6, 2.0]
  PITCH_X = 0.9
  PITCH_Z = 3.2
  GAMMA = 0.2
  # Convert pitch location to centered coordinates
  pitch_x = PITCH_X
  pitch_z = PITCH_Z - zone_center
  # Calculate posterior distributions
  posterior_grids = {}
  posterior_strike_probs = {}
  for prior_weight in PRIOR_WEIGHTS:
    prior = (1 - prior_weight) * uniform_prior + prior_weight * empirical_priors["catcher"]
    for vision in VISION_ERRORS:
      std = vision / 12
      likelihood = np.exp(-((X - pitch_x)**2 + (Z - pitch_z)**2) / (2 * std**2))
      posterior = prior * likelihood
      posterior /= posterior.sum()
      posterior_grids[(prior_weight, vision)] = posterior / grid_step**2
      posterior_strike_probs[(prior_weight, vision)] = 100 * np.sum(posterior * strike_mask)
  # Plot posterior distributions
  fig, axes = plt.subplots(3, 3, figsize=(12, 12), sharex=True, sharey=True, constrained_layout=True)
  fig.suptitle("Catcher Posterior Given Called Ball Observation\n(with 95% confidence contours)", fontsize=16)
  fig.supxlabel("Horizontal Location (ft)")
  fig.supylabel("Vertical Location (ft)")
  vmax = max(grid.max() for grid in posterior_grids.values())
  norm = PowerNorm(gamma=GAMMA, vmin=0, vmax=vmax)
  for i, prior_weight in enumerate(PRIOR_WEIGHTS):
    for j, vision in enumerate(VISION_ERRORS):
      ax = axes[i, j]
      posterior_density = posterior_grids[(prior_weight, vision)]
      posterior_strike_prob = posterior_strike_probs[(prior_weight, vision)]
      im = ax.imshow(posterior_density, extent=[x_edges[0], x_edges[-1], z_edges[0] + zone_center, z_edges[-1] + zone_center],
                     origin="lower", cmap="coolwarm", norm=norm)
      # Calculate 95% highest-posterior-density contour
      sorted_density = np.sort(posterior_density.ravel())[::-1]
      cumulative_mass = np.cumsum(sorted_density * grid_step**2)
      level_95 = sorted_density[np.searchsorted(cumulative_mass, 0.95)]
      ax.contour(X, Z + zone_center, posterior_density, levels=[level_95], colors="k", linestyles="--", linewidths=1.5)
      ax.plot([-zone_half_width, zone_half_width, zone_half_width, -zone_half_width, -zone_half_width],
              [zone_center - zone_height / 2, zone_center - zone_height / 2,
               zone_center + zone_height / 2, zone_center + zone_height / 2, zone_center - zone_height / 2],
              "k", linewidth=1.5)
      ax.plot(PITCH_X, PITCH_Z, "kx", markersize=11, markeredgewidth=2.5)
      ax.set_xlim(-1, 1.6)
      ax.set_ylim(1.5, 4)
      ax.set_aspect("equal")
      ax.set_title(f"Vision = {vision:g}\", Prior = {prior_weight:g}, P(Strike) = {posterior_strike_prob:.0f}%", fontsize=11)
  plt.savefig(f"{FILE_PATH}figures/catcher_posteriors.png", dpi=300)
  plt.show()
  plt.close()

  # Define challenge probability visualization parameters
  VISION_ERROR = 2.5
  PRIOR_WEIGHT = 0.5
  THRESHOLDS_PLOT = [0.2, 0.4, 0.6, 0.8]
  GAMMA = 1
  # Select called strikes and their actual outcomes
  called_strikes = pbp_df[pbp_df["original_pitch_outcome"] == "called_strike"]
  called_strikes = called_strikes.merge(called_df[["pitch_index", "possible_success"]], on="pitch_index", how="inner")
  valid = np.isfinite(called_strikes["plate_x"]) & np.isfinite(called_strikes["plate_z"]) & np.isfinite(called_strikes["zone_distance"])
  called_strikes = called_strikes.loc[valid]
  coords = [(called_strikes["plate_z"].to_numpy() - zone_center + z_limit) / grid_step,
            (called_strikes["plate_x"].to_numpy() + x_limit) / grid_step]
  successes = called_strikes["possible_success"].to_numpy(dtype=float)
  # Construct spatial prior and calculate posterior ball probabilities
  prior = (1 - PRIOR_WEIGHT) * uniform_prior + PRIOR_WEIGHT * empirical_priors["batter"]
  std = VISION_ERROR / 12 / grid_step
  denominator = gaussian_filter(prior, std, mode="constant", cval=0)
  numerator = gaussian_filter(prior * (1 - strike_mask), std, mode="constant", cval=0)
  ball_prob = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
  # Calculate challenge probabilities and statistics for each threshold
  challenge_grids = {}
  challenge_stats = {}
  for threshold in THRESHOLDS_PLOT:
    challenge_mask = (ball_prob > threshold)
    challenge_grids[threshold] = gaussian_filter(challenge_mask.astype(float), std, mode="constant", cval=1)
    pitch_probs = map_coordinates(challenge_grids[threshold], coords, order=1, mode="constant", cval=1)
    rate = 100 * pitch_probs.mean()
    success = 100 * np.sum(pitch_probs * successes) / np.sum(pitch_probs)
    challenge_stats[threshold] = (rate, success)
  # Plot challenge probabilities
  fig, axes = plt.subplots(1, 4, figsize=(18, 6), sharex=True, sharey=True, constrained_layout=True)
  fig.suptitle("Batter Challenge Probability for Called Strike Locations\n(Vision = 2.5\", Prior = 0.5)", fontsize=16)
  fig.supxlabel("Horizontal Location (ft)")
  fig.supylabel("Vertical Location (ft)")
  norm = PowerNorm(gamma=GAMMA, vmin=0, vmax=1)
  for ax, threshold in zip(axes.flat, THRESHOLDS_PLOT):
    im = ax.imshow(challenge_grids[threshold],
                   extent=[x_edges[0], x_edges[-1], z_edges[0] + zone_center, z_edges[-1] + zone_center],
                   origin="lower", cmap="coolwarm", norm=norm)
    ax.plot([-zone_half_width, zone_half_width, zone_half_width, -zone_half_width, -zone_half_width],
            [zone_center - zone_height / 2, zone_center - zone_height / 2,
             zone_center + zone_height / 2, zone_center + zone_height / 2, zone_center - zone_height / 2],
            "k", linewidth=1.5)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(zone_center - 1.75, zone_center + 1.75)
    ax.set_aspect("equal")
    rate, success = challenge_stats[threshold]
    ax.set_title(f"{threshold:.0%} Challenge Threshold", fontsize=12, pad=20)
    ax.text(0.5, 1.01, f"Rate = {rate:.1f}%, Success = {int(np.round(success))}%",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=10)
  fig.colorbar(im, ax=axes, shrink=0.92, label="Challenge Probability", ticks=np.linspace(0, 1, 6))
  plt.savefig(f"{FILE_PATH}figures/batter_challenge_probabilities.png", dpi=300)
  plt.show()
  plt.close()

  # Define challenge probability visualization parameters
  VISION_ERROR = 1.6
  PRIOR_WEIGHT = 0.5
  THRESHOLDS_PLOT = [0.2, 0.4, 0.6, 0.8]
  GAMMA = 1
  # Select called balls and their actual outcomes
  called_balls = pbp_df[pbp_df["original_pitch_outcome"] == "ball"]
  called_balls = called_balls.merge(called_df[["pitch_index", "possible_success"]], on="pitch_index", how="inner")
  valid = np.isfinite(called_balls["plate_x"]) & np.isfinite(called_balls["plate_z"]) & np.isfinite(called_balls["zone_distance"])
  called_balls = called_balls.loc[valid]
  coords = [(called_balls["plate_z"].to_numpy() - zone_center + z_limit) / grid_step,
            (called_balls["plate_x"].to_numpy() + x_limit) / grid_step]
  successes = called_balls["possible_success"].to_numpy(dtype=float)
  # Construct spatial prior and calculate posterior strike probabilities
  prior = (1 - PRIOR_WEIGHT) * uniform_prior + PRIOR_WEIGHT * empirical_priors["catcher"]
  std = VISION_ERROR / 12 / grid_step
  denominator = gaussian_filter(prior, std, mode="constant", cval=0)
  numerator = gaussian_filter(prior * strike_mask, std, mode="constant", cval=0)
  strike_prob = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
  # Calculate challenge probabilities and statistics for each threshold
  challenge_grids = {}
  challenge_stats = {}
  for threshold in THRESHOLDS_PLOT:
    challenge_mask = (strike_prob > threshold)
    challenge_grids[threshold] = gaussian_filter(challenge_mask.astype(float), std, mode="constant", cval=0)
    pitch_probs = map_coordinates(challenge_grids[threshold], coords, order=1, mode="constant", cval=0)
    rate = 100 * pitch_probs.mean()
    success = 100 * np.sum(pitch_probs * successes) / np.sum(pitch_probs)
    challenge_stats[threshold] = (rate, success)
  # Plot challenge probabilities
  fig, axes = plt.subplots(1, 4, figsize=(18, 6), sharex=True, sharey=True, constrained_layout=True)
  fig.suptitle(f"Catcher Challenge Probability for Called Ball Locations\n(Vision = {VISION_ERROR:g}\", Prior = {PRIOR_WEIGHT:g})", fontsize=16)
  fig.supxlabel("Horizontal Location (ft)")
  fig.supylabel("Vertical Location (ft)")
  norm = PowerNorm(gamma=GAMMA, vmin=0, vmax=1)
  for ax, threshold in zip(axes.flat, THRESHOLDS_PLOT):
    im = ax.imshow(challenge_grids[threshold],
                   extent=[x_edges[0], x_edges[-1], z_edges[0] + zone_center, z_edges[-1] + zone_center],
                   origin="lower", cmap="coolwarm", norm=norm)
    ax.plot([-zone_half_width, zone_half_width, zone_half_width, -zone_half_width, -zone_half_width],
            [zone_center - zone_height / 2, zone_center - zone_height / 2,
             zone_center + zone_height / 2, zone_center + zone_height / 2, zone_center - zone_height / 2],
            "k", linewidth=1.5)
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(zone_center - 1.75, zone_center + 1.75)
    ax.set_aspect("equal")
    rate, success = challenge_stats[threshold]
    ax.set_title(f"{threshold:.0%} Challenge Threshold", fontsize=12, pad=20)
    ax.text(0.5, 1.01, f"Rate = {rate:.1f}%, Success = {int(np.round(success))}%",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=10)
  fig.colorbar(im, ax=axes, shrink=0.92, label="Challenge Probability", ticks=np.linspace(0, 1, 6))
  plt.savefig(f"{FILE_PATH}figures/catcher_challenge_probabilities.png", dpi=300)
  plt.show()
  plt.close()
