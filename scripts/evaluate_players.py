import gc
import os

import arviz as az
import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit, ndtr

from config import FILE_PATH, MIN_BATTER_SAMPLES, MIN_CATCHER_SAMPLES, PREDICTION_DRAWS
from optimize_thresholds import build_player_transitions, get_pa_win_prob, solve_half_inning


# Convert physical parameters into continuous grid indices
def physical_to_index(values, grid):
  values = np.asarray(values, dtype=float)
  indices = (values - grid[0]) * (len(grid) - 1) / (grid[-1] - grid[0])
  return np.clip(indices, 0, len(grid) - 1)


# Calculate challenge probabilities using bilinear interpolation
def interpolate_challenge_probs(q, vision_index, prior_index, strategy_weights):
  n = len(q)
  rows = np.arange(n)
  v = np.broadcast_to(vision_index, (n,))
  p = np.broadcast_to(prior_index, (n,))
  v0 = np.clip(np.floor(v).astype(int), 0, q.shape[1] - 2)
  p0 = np.clip(np.floor(p).astype(int), 0, q.shape[2] - 2)
  vw = v - v0
  pw = p - p0
  q00 = np.sum(q[rows, v0, p0] * strategy_weights, axis=1)
  q01 = np.sum(q[rows, v0, p0 + 1] * strategy_weights, axis=1)
  q10 = np.sum(q[rows, v0 + 1, p0] * strategy_weights, axis=1)
  q11 = np.sum(q[rows, v0 + 1, p0 + 1] * strategy_weights, axis=1)
  q0 = (1 - pw) * q00 + pw * q01
  q1 = (1 - pw) * q10 + pw * q11
  return (1 - vw) * q0 + vw * q1


# Calculate Gaussian-smoothed strategy probabilities
def smooth_strategy_probs(aggression):
  cutpoints = np.arange(0.5, n_strategies - 1, 1.0)
  cdf = ndtr((cutpoints[None, :] - aggression[:, None]) / float(learned["rounding_sd"]))
  return np.concatenate([cdf[:, :1], np.diff(cdf, axis=1), 1 - cdf[:, -1:]], axis=1)


# Predict learned behavior by integrating over posterior draws
def predict_learned(row_indices, role, average=False):
  sub = plays.iloc[row_indices]
  q = q_all[row_indices]
  samples = posterior_samples[role]
  vision_grid, prior_grid = role_grids[role]
  player = sub["posterior_player_index"].to_numpy(dtype=int)
  team = sub["posterior_team_index"].to_numpy(dtype=int)
  count = sub["count_idx"].to_numpy(dtype=int)
  bases = sub["bases_idx"].to_numpy(dtype=int)
  outs = sub["outs"].to_numpy(dtype=int)
  remaining = sub["challenges_remaining"].to_numpy(dtype=int) - 1
  optimal = sub["default_policy_index"].to_numpy(dtype=float) - 1
  midpoint = (n_strategies - 1) / 2
  predictions = np.zeros(len(sub), dtype=float)
  n_draws = len(samples["league"])
  for d in range(n_draws):
    # Calculate shared role-level prior index
    prior_index = physical_to_index(samples["prior_weight"][d], prior_grid)
    # Calculate average or player-specific vision index
    if average:
      v_mean = samples["vision_mean_latent"][d]
      v_sd = samples["vision_sd_latent"][d]
      vision_index = (len(vision_grid) - 1) * np.sum(expit(v_mean + np.sqrt(2) * v_sd * gh_nodes) * gh_weights)
    else:
      vision_index = (len(vision_grid) - 1) * expit(
        samples["vision_mean_latent"][d] +
        samples["vision_sd_latent"][d] * samples["vision_raw"][d][player])
    # Calculate league and state aggression
    aggression = (midpoint + samples["beta"][d] * (optimal - midpoint) + samples["league"][d] +
                  samples["count_aggression"][d][count] +
                  samples["bases_aggression"][d][bases] +
                  samples["outs_aggression"][d][outs] +
                  samples["remaining_aggression"][d][remaining])
    # Include player and team aggression for current players
    if not average:
      aggression = aggression + samples["player_aggression"][d][player] + samples["team_aggression"][d][team]
    strategy_weights = smooth_strategy_probs(aggression)
    predictions += interpolate_challenge_probs(q, vision_index, prior_index, strategy_weights) / n_draws
  return np.clip(predictions, 0, 1)


# Predict challenge probability for a fixed optimal policy
def predict_optimal(row_indices, role, strategy_indices, average=False):
  sub = plays.iloc[row_indices]
  q = q_all[row_indices]
  vision_grid, prior_grid = role_grids[role]
  if average:
    vision = average_configs[role][0]
    prior = average_configs[role][1]
  else:
    player_lookup = rosters.loc[rosters["role"] == role].set_index(["team", "player_id"])[["vision", "prior"]]
    keys = pd.MultiIndex.from_arrays([sub["assigned_team"], sub["challenge_player"]])
    player_values = player_lookup.loc[keys].to_numpy()
    vision = player_values[:, 0]
    prior = player_values[:, 1]
  vision_index = physical_to_index(vision, vision_grid)
  prior_index = physical_to_index(prior, prior_grid)
  strategy_indices = np.asarray(strategy_indices, dtype=int)
  if np.any((strategy_indices < 1) | (strategy_indices > n_strategies)):
    raise ValueError("Optimal predictions require an ordinary threshold strategy")
  strategy_weights = np.eye(n_strategies)[strategy_indices - 1]
  return interpolate_challenge_probs(q, vision_index, prior_index, strategy_weights)


# Build custom transition matrices for one team's roster
def get_team_transitions(team):
  team_roster = rosters[rosters["team"] == team]
  batters = team_roster[team_roster["role"] == "batter"].sort_values("roster_index")
  catchers = team_roster[team_roster["role"] == "catcher"].sort_values("roster_index")
  batter_players = list(batters[["vision", "prior", "probability"]].itertuples(index=False, name=None))
  catcher_players = list(catchers[["vision", "prior", "probability"]].itertuples(index=False, name=None))
  custom_batter_transitions, batter_probs = build_player_transitions(
    batter_transitions, batter_visions, batter_priors, batter_players)
  custom_catcher_transitions, catcher_probs = build_player_transitions(
    catcher_transitions, catcher_visions, catcher_priors, catcher_players)
  return (np.ascontiguousarray(custom_catcher_transitions),
          np.ascontiguousarray(custom_batter_transitions),
          np.ascontiguousarray(catcher_probs),
          np.ascontiguousarray(batter_probs))


# Get win probability after accepting a specified ball or strike
@njit
def get_called_pitch_wp(win_values, next_pa_values, base_runner_transitions,
                        inning, is_top, score_margin, state24, count, challenges,
                        player, is_ball, max_innings, max_score_margin, is_playoffs, is_home):
  balls = count // 3
  strikes = count % 3
  if is_ball:
    if balls == 3:
      return get_pa_win_prob(next_pa_values, base_runner_transitions,
                             inning, is_top, score_margin, state24, 0, challenges,
                             max_innings, max_score_margin, is_playoffs, is_home)
    next_count = count + 3
  else:
    if strikes == 2:
      return get_pa_win_prob(next_pa_values, base_runner_transitions,
                             inning, is_top, score_margin, state24, 1, challenges,
                             max_innings, max_score_margin, is_playoffs, is_home)
    next_count = count + 1
  return win_values[inning - 1, is_top, score_margin + max_score_margin,
                    state24, next_count, challenges, player]


# Evaluate original call, successful challenge, and unsuccessful challenge
@njit
def evaluate_pitch_wps(win_values, next_pa_values, base_runner_transitions,
                       innings, is_tops, margins, states, counts, challenges, players,
                       original_balls, max_innings, max_score_margin, is_playoffs, is_home):
  n = len(innings)
  wp_no = np.empty(n, dtype=np.float64)
  wp_success = np.empty(n, dtype=np.float64)
  wp_unsuccessful = np.empty(n, dtype=np.float64)
  for i in range(n):
    inning = innings[i]
    is_top = is_tops[i]
    margin = margins[i]
    state24 = states[i]
    count = counts[i]
    remaining = challenges[i]
    player = players[i]
    original_ball = original_balls[i]
    wp_no[i] = get_called_pitch_wp(
      win_values, next_pa_values, base_runner_transitions, inning, is_top,
      margin, state24, count, remaining, player, original_ball,
      max_innings, max_score_margin, is_playoffs, is_home)
    wp_success[i] = get_called_pitch_wp(
      win_values, next_pa_values, base_runner_transitions, inning, is_top,
      margin, state24, count, remaining, player, not original_ball,
      max_innings, max_score_margin, is_playoffs, is_home)
    wp_unsuccessful[i] = get_called_pitch_wp(
      win_values, next_pa_values, base_runner_transitions, inning, is_top,
      margin, state24, count, remaining - 1, player, original_ball,
      max_innings, max_score_margin, is_playoffs, is_home)
  return wp_no, wp_success, wp_unsuccessful


# Solve one configuration using the existing backward induction function
def solve_team_configuration(catcher_player_transitions, batter_player_transitions,
                             catcher_probs, batter_probs, is_playoffs, is_home):
  challenge_capacity = max(abs_challenges, 1) if max_innings >= 10 else abs_challenges
  n_players = max(len(catcher_probs), len(batter_probs))
  state_shape = (max_innings, 2, 2 * max_score_margin + 1, 24, 12,
                 challenge_capacity + 1, n_players)
  next_pa_shape = (max_innings, 2, 2 * max_score_margin + 1, 24,
                   challenge_capacity + 1)
  win_values = np.zeros(state_shape, dtype=np.float64)
  next_pa_values = np.zeros(next_pa_shape, dtype=np.float64)
  policy = np.zeros(state_shape, dtype=np.uint8)
  for inning in range(max_innings, 0, -1):
    for is_top in [0, 1]:
      solve_half_inning(win_values, next_pa_values, policy,
                        catcher_player_transitions, batter_player_transitions,
                        catcher_probs, batter_probs, base_runner_transitions,
                        max_innings, max_score_margin, is_playoffs, is_home,
                        inning, is_top)
  return win_values, next_pa_values, policy


if __name__ == "__main__":
  os.makedirs(f"{FILE_PATH}data", exist_ok=True)
  os.makedirs(f"{FILE_PATH}results", exist_ok=True)
  pd.set_option("display.max_columns", None)
  pd.set_option("display.max_rows", None)

  # Load learned parameter summaries
  with np.load(f"{FILE_PATH}distributions/player_parameters.npz", allow_pickle=True) as data:
    learned = {key: data[key] for key in data.files}
  # Load posterior distributions
  posteriors = {
    "batter": az.from_netcdf(f"{FILE_PATH}distributions/batter_parameters.nc").posterior,
    "catcher": az.from_netcdf(f"{FILE_PATH}distributions/catcher_parameters.nc").posterior
  }
  # Load original average-player optimal policies
  with np.load(f"{FILE_PATH}data/optimal_thresholds.npz") as data:
    default_policies = {
      f"{season}_{side}_{role}": data[f"{season}_{side}_{role}_policy"]
      for season in ["regular", "playoffs"]
      for side in ["home", "away"]
      for role in ["batter", "catcher"]
    }
    default_batters = data["batter_players"]
    default_catchers = data["catcher_players"]
    thresholds = data["thresholds"]
    max_innings = int(data["max_innings"])
    max_score_margin = int(data["max_score_margin"])
    abs_challenges = int(data["abs_challenges"])
  # Load precomputed pitch transitions
  with np.load(f"{FILE_PATH}data/batter_transitions.npz") as data:
    batter_transitions = data["transitions"]
    batter_visions = data["vision_errors"]
    batter_priors = data["prior_weights"]
    assert np.allclose(data["thresholds"], thresholds)
  with np.load(f"{FILE_PATH}data/catcher_transitions.npz") as data:
    catcher_transitions = data["transitions"]
    catcher_visions = data["vision_errors"]
    catcher_priors = data["prior_weights"]
    assert np.allclose(data["thresholds"], thresholds)
  with np.load(f"{FILE_PATH}data/base_runner_transitions.npz") as data:
    base_runner_transitions = np.ascontiguousarray(data["transitions"], dtype=np.float64)
  # Define original average-player configurations
  average_configs = {
    "batter": np.asarray(default_batters)[0, :2],
    "catcher": np.asarray(default_catchers)[0, :2]
  }
  role_grids = {
    "batter": (batter_visions, batter_priors),
    "catcher": (catcher_visions, catcher_priors)
  }
  # Validate learned and original configurations
  for role in ["batter", "catcher"]:
    vision_grid, prior_grid = role_grids[role]
    assert np.allclose(vision_grid, learned[f"{role}_vision_grid"])
    assert np.allclose(prior_grid, learned[f"{role}_prior_grid"])
    assert np.allclose(thresholds, learned["thresholds"])
  print("Inputs loaded successfully")

  # Load play-by-play for 2026 plate appearance counts
  pa_columns = ["game_pk", "inning", "is_top", "at_bat_number", "pitch_number",
                "batter", "catcher", "home_team", "away_team"]
  pa_df = pd.read_csv(f"{FILE_PATH}data/pbp_clean.csv", usecols=pa_columns)
  pa_df = pa_df.sort_values(["game_pk", "inning", "is_top", "at_bat_number", "pitch_number"])
  pa_df = pa_df.drop_duplicates(["game_pk", "inning", "is_top", "at_bat_number"])
  # Identify batting and defensive teams
  batting_team = np.where(pa_df["is_top"] == 1, pa_df["away_team"], pa_df["home_team"])
  fielding_team = np.where(pa_df["is_top"] == 1, pa_df["home_team"], pa_df["away_team"])
  batter_pa = pd.DataFrame({"role": "batter", "player_id": pa_df["batter"], "team": batting_team})
  catcher_pa = pd.DataFrame({"role": "catcher", "player_id": pa_df["catcher"], "team": fielding_team})
  pa_counts = pd.concat([batter_pa, catcher_pa], ignore_index=True).dropna()
  pa_counts["player_id"] = pa_counts["player_id"].astype(int)
  pa_counts = pa_counts.groupby(["role", "player_id", "team"]).size().reset_index(name="n_pa")
  # Keep only players with learned parameters
  eligible_players = pd.concat([
    pd.DataFrame({"role": role, "player_id": learned[f"{role}_player_ids"]})
    for role in ["batter", "catcher"]
  ], ignore_index=True)
  pa_counts = pa_counts.merge(eligible_players, on=["role", "player_id"], how="inner")
  # Assign each player to the team with the most plate appearances
  pa_counts = pa_counts.sort_values(["role", "player_id", "n_pa", "team"],
                                     ascending=[True, True, False, True])
  rosters = pa_counts.drop_duplicates(["role", "player_id"]).copy()
  # Attach learned vision and prior-weight posterior means
  for role in ["batter", "catcher"]:
    selected = rosters["role"] == role
    ids = learned[f"{role}_player_ids"].astype(int)
    visions = learned[f"{role}_player_vision_mean"]
    priors = learned[f"{role}_player_prior_mean"]
    vision_lookup = dict(zip(ids, visions))
    prior_lookup = dict(zip(ids, priors))
    rosters.loc[selected, "vision"] = rosters.loc[selected, "player_id"].map(vision_lookup)
    rosters.loc[selected, "prior"] = rosters.loc[selected, "player_id"].map(prior_lookup)
  # Normalize usage probabilities within each team and role
  rosters["probability"] = rosters["n_pa"] / rosters.groupby(["team", "role"])["n_pa"].transform("sum")
  rosters = rosters.sort_values(["team", "role", "player_id"]).reset_index(drop=True)
  rosters["roster_index"] = rosters.groupby(["team", "role"]).cumcount()
  teams = np.sort(rosters["team"].unique())
  # Validate roster assignments
  assert len(teams) == 30
  assert rosters[["vision", "prior", "probability"]].notna().all().all()
  assert np.allclose(rosters.groupby(["team", "role"])["probability"].sum(), 1)
  assert rosters.groupby("team")["role"].nunique().eq(2).all()
  print(f"Assigned {len(rosters)} player-role combinations to {len(teams)} teams")
  print(rosters.groupby(["team", "role"]).agg(players=("player_id", "size"),
                                               plate_appearances=("n_pa", "sum")).reset_index())

  # Define play-by-play columns
  play_columns = ["pitch_index", "game_type", "inning", "is_top", "score_margin",
                  "outs", "on_3b", "on_2b", "on_1b", "balls", "strikes",
                  "original_pitch_outcome", "home_challenges_remaining",
                  "away_challenges_remaining", "challenge_pos", "challenge_role",
                  "challenge_player", "player_name", "challenge_team",
                  "is_challenge", "possible_success"]
  n_visions = len(batter_visions)
  n_priors = len(batter_priors)
  n_strategies = len(thresholds) - 1
  # Read called pitch metadata
  plays = pd.read_csv(f"{FILE_PATH}data/pbp_called.csv", usecols=play_columns)
  # Restrict to eligible batter and catcher challenge opportunities
  plays["challenge_pos"] = plays["challenge_pos"].str.lower()
  plays["challenge_role"] = plays["challenge_role"].str.lower()
  valid = (plays["challenge_pos"].isin(["batter", "catcher"]) &
           (plays["challenge_pos"] == plays["challenge_role"]) &
           plays["challenge_player"].notna())
  plays = plays.loc[valid].copy()
  plays["challenge_player"] = plays["challenge_player"].astype(int)
  # Assign the player to their primary team and roster position
  roster_lookup = rosters[["role", "player_id", "team", "roster_index"]].rename(
    columns={"role": "challenge_role", "player_id": "challenge_player", "team": "assigned_team"})
  plays = plays.merge(roster_lookup, on=["challenge_role", "challenge_player"], how="inner")
  # Identify the actual challenging team's game situation
  plays["is_home"] = np.where(plays["challenge_role"] == "batter",
                              plays["is_top"] == 0, plays["is_top"] == 1)
  plays["challenges_remaining"] = np.where(plays["is_home"],
                                            plays["home_challenges_remaining"],
                                            plays["away_challenges_remaining"])
  valid = plays["challenges_remaining"].between(1, abs_challenges).to_numpy()
  plays = plays.loc[valid].reset_index(drop=True)
  # Match pitch IDs and load aligned probability arrays
  with np.load(f"{FILE_PATH}data/challenge_probs.npz") as data:
    prob_lookup = pd.Index(data["pitch_index"])
    assert prob_lookup.is_unique
    assert np.allclose(data["thresholds"], thresholds[1:])
    assert np.allclose(data["batter_visions"], batter_visions)
    assert np.allclose(data["catcher_visions"], catcher_visions)
    assert np.allclose(data["batter_priors"], batter_priors)
    assert np.allclose(data["catcher_priors"], catcher_priors)
    indices = prob_lookup.get_indexer(plays["pitch_index"])
    if np.any(indices < 0):
      raise ValueError("Some evaluation pitches are missing from challenge_probs.npz")
    probs = data["probs"]
    if probs.shape[1:] != (n_visions, n_priors, n_strategies):
      raise ValueError("Saved challenge probability dimensions do not match")
    q_all = np.ascontiguousarray(probs[indices])
  plays["season"] = np.where(plays["game_type"] == "R", "regular", "playoffs")
  plays["side"] = np.where(plays["is_home"], "home", "away")
  plays["inning_idx"] = np.minimum(plays["inning"], max_innings).astype(int) - 1
  plays["count_idx"] = 3 * plays["balls"] + plays["strikes"]
  plays["bases_idx"] = 4 * plays["on_3b"] + 2 * plays["on_2b"] + plays["on_1b"]
  plays["state24"] = 8 * plays["outs"] + plays["bases_idx"]
  margin = np.where(plays["is_home"], plays["score_margin"], -plays["score_margin"])
  plays["relative_margin"] = np.clip(margin, -max_score_margin + 1, max_score_margin - 1).astype(int)
  plays["margin_idx"] = plays["relative_margin"] + max_score_margin
  # Match each pitch to the original average-player optimal policy
  plays["default_policy_index"] = 0
  for season in ["regular", "playoffs"]:
    for side in ["home", "away"]:
      for role in ["batter", "catcher"]:
        selected = ((plays["season"] == season) & (plays["side"] == side) &
                    (plays["challenge_role"] == role)).to_numpy()
        sub = plays.loc[selected]
        policy = default_policies[f"{season}_{side}_{role}"]
        plays.loc[selected, "default_policy_index"] = policy[
          sub["inning_idx"].to_numpy(dtype=int),
          sub["margin_idx"].to_numpy(dtype=int),
          sub["state24"].to_numpy(dtype=int),
          sub["count_idx"].to_numpy(dtype=int),
          sub["challenges_remaining"].to_numpy(dtype=int),
          0]
  plays["default_policy_index"] = plays["default_policy_index"].astype(int)
  if not plays["default_policy_index"].between(1, n_strategies).all():
    raise ValueError("Evaluation pitches must have an ordinary threshold strategy")
  plays["default_optimal_threshold"] = thresholds[plays["default_policy_index"]]
  # Construct posterior player and actual team indices
  plays["posterior_player_index"] = -1
  plays["posterior_team_index"] = -1
  for role in ["batter", "catcher"]:
    selected = plays["challenge_role"] == role
    player_lookup = {int(value): i for i, value in enumerate(learned[f"{role}_player_ids"])}
    team_lookup = {str(value): i for i, value in enumerate(learned[f"{role}_teams"])}
    plays.loc[selected, "posterior_player_index"] = plays.loc[selected, "challenge_player"].map(player_lookup)
    plays.loc[selected, "posterior_team_index"] = plays.loc[selected, "challenge_team"].map(team_lookup)
  # Validate
  assert plays[["posterior_player_index", "posterior_team_index"]].ge(0).all().all()
  assert np.isfinite(q_all).all()
  assert q_all.shape == (len(plays), n_visions, n_priors, n_strategies)
  assert plays["pitch_index"].is_unique
  print(f"Prepared {len(plays):,} challengeable pitches")

  # Extract posterior draws needed for learned predictions
  posterior_samples = {}
  sample_names = ["vision_mean_latent", "vision_sd_latent", "vision_raw", "prior_weight",
                  "beta", "league", "count_aggression", "bases_aggression", "outs_aggression",
                  "remaining_aggression", "player_aggression", "team_aggression"]
  for role in ["batter", "catcher"]:
    posterior = posteriors[role]
    samples = {name: np.asarray(posterior[name]).reshape((-1,) + posterior[name].shape[2:]) for name in sample_names}
    draw_indices = np.linspace(0, len(samples["league"]) - 1, min(PREDICTION_DRAWS, len(samples["league"])), dtype=int)
    posterior_samples[role] = {name: value[draw_indices] for name, value in samples.items()}
  # Define quadrature for league-average vision
  gh_nodes, gh_weights = np.polynomial.hermite.hermgauss(20)
  gh_weights = gh_weights / np.sqrt(np.pi)

  # Initialize evaluation columns
  evaluation_columns = [
    "wp_no_challenge", "wp_successful_challenge", "wp_unsuccessful_challenge",
    "challenge_wpa", "custom_optimal_threshold",
    "prob_current_learned", "prob_average_learned",
    "prob_average_optimal", "prob_current_optimal",
    "expected_wpa_current_learned", "expected_wpa_average_learned",
    "expected_wpa_average_optimal", "expected_wpa_current_optimal",
    "actual_wpa"
  ]
  results = {column: np.full(len(plays), np.nan) for column in evaluation_columns}
  # Optimize and evaluate all teams
  for team_number, team in enumerate(teams, start=1):
    print(f"Team {team_number}/{len(teams)}: {team}", flush=True)
    catcher_player_transitions, batter_player_transitions, catcher_probs, batter_probs = get_team_transitions(team)
    team_mask = (plays["assigned_team"] == team).to_numpy()
    for season in ["regular", "playoffs"]:
      for side in ["home", "away"]:
        selected = (team_mask & (plays["season"] == season).to_numpy() &
                    (plays["side"] == side).to_numpy())
        row_indices = np.flatnonzero(selected)
        if len(row_indices) == 0:
          continue
        is_playoffs = season == "playoffs"
        is_home = side == "home"
        # Solve one game configuration
        win_values, next_pa_values, policy = solve_team_configuration(
          catcher_player_transitions, batter_player_transitions,
          catcher_probs, batter_probs, is_playoffs, is_home)
        sub = plays.iloc[row_indices]
        innings = sub["inning_idx"].to_numpy(dtype=np.int64) + 1
        is_tops = sub["is_top"].to_numpy(dtype=np.int64)
        margins = sub["relative_margin"].to_numpy(dtype=np.int64)
        states = sub["state24"].to_numpy(dtype=np.int64)
        counts = sub["count_idx"].to_numpy(dtype=np.int64)
        challenges = sub["challenges_remaining"].to_numpy(dtype=np.int64)
        players = sub["roster_index"].to_numpy(dtype=np.int64)
        original_balls = (sub["original_pitch_outcome"] == "ball").to_numpy()
        # Evaluate counterfactual win probabilities
        wp_no, wp_success, wp_unsuccessful = evaluate_pitch_wps(
          win_values, next_pa_values, base_runner_transitions,
          innings, is_tops, margins, states, counts, challenges,
          players, original_balls, max_innings, max_score_margin,
          is_playoffs, is_home)
        results["wp_no_challenge"][row_indices] = wp_no
        results["wp_successful_challenge"][row_indices] = wp_success
        results["wp_unsuccessful_challenge"][row_indices] = wp_unsuccessful
        # Retrieve custom optimal strategies for current players
        custom_indices = policy[
          sub["inning_idx"].to_numpy(dtype=int),
          is_tops,
          sub["margin_idx"].to_numpy(dtype=int),
          states, counts, challenges, players]
        results["custom_optimal_threshold"][row_indices] = thresholds[custom_indices]
        # Calculate realized value of challenging
        successes = sub["possible_success"].to_numpy(dtype=bool)
        challenge_wpa = np.where(successes, wp_success, wp_unsuccessful) - wp_no
        results["challenge_wpa"][row_indices] = challenge_wpa
        # Calculate all four challenge probabilities
        for role in ["batter", "catcher"]:
          role_indices = row_indices[(sub["challenge_role"] == role).to_numpy()]
          if len(role_indices) == 0:
            continue
          role_sub = plays.iloc[role_indices]
          role_custom_indices = policy[
            role_sub["inning_idx"].to_numpy(dtype=int),
            role_sub["is_top"].to_numpy(dtype=int),
            role_sub["margin_idx"].to_numpy(dtype=int),
            role_sub["state24"].to_numpy(dtype=int),
            role_sub["count_idx"].to_numpy(dtype=int),
            role_sub["challenges_remaining"].to_numpy(dtype=int),
            role_sub["roster_index"].to_numpy(dtype=int)]
          results["prob_current_learned"][role_indices] = predict_learned(role_indices, role)
          results["prob_average_learned"][role_indices] = predict_learned(role_indices, role, average=True)
          results["prob_average_optimal"][role_indices] = predict_optimal(
            role_indices, role, role_sub["default_policy_index"].to_numpy(), average=True)
          results["prob_current_optimal"][role_indices] = predict_optimal(
            role_indices, role, role_custom_indices)
        # Calculate expected and actual WPA
        for label in ["current_learned", "average_learned", "average_optimal", "current_optimal"]:
          results[f"expected_wpa_{label}"][row_indices] = (
            results[f"prob_{label}"][row_indices] * challenge_wpa)
        results["actual_wpa"][row_indices] = (
          sub["is_challenge"].to_numpy(dtype=bool) * challenge_wpa)
        # Discard this configuration's solution
        print(f"  {season} {side}: evaluated {len(row_indices):,} pitches", flush=True)
        del win_values, next_pa_values, policy
        gc.collect()
    # Discard this team's transitions
    del catcher_player_transitions, batter_player_transitions, catcher_probs, batter_probs
    gc.collect()
  print("Finished evaluating all teams")

  # Add evaluated columns to the play-by-play
  for column, values in results.items():
    plays[column] = values
  # Validate all pitches were evaluated
  assert plays[evaluation_columns].notna().all().all()
  # Validate challenge and win probabilities
  probability_columns = ["wp_no_challenge", "wp_successful_challenge",
                         "wp_unsuccessful_challenge", "prob_current_learned",
                         "prob_average_learned", "prob_average_optimal",
                         "prob_current_optimal"]
  for column in probability_columns:
    assert plays[column].between(-1e-8, 1 + 1e-8).all(), f"Invalid probabilities: {column}"
  # Validate WPA calculations
  expected_challenge_wpa = np.where(
    plays["possible_success"], plays["wp_successful_challenge"],
    plays["wp_unsuccessful_challenge"]) - plays["wp_no_challenge"]
  assert np.allclose(plays["challenge_wpa"], expected_challenge_wpa)
  for label in ["current_learned", "average_learned", "average_optimal", "current_optimal"]:
    assert np.allclose(plays[f"expected_wpa_{label}"],
                       plays[f"prob_{label}"] * plays["challenge_wpa"])
  assert np.allclose(plays["actual_wpa"], plays["is_challenge"] * plays["challenge_wpa"])
  # Select final columns
  output_columns = [
    "pitch_index", "game_type", "challenge_team", "challenge_pos",
    "player_name", "challenge_player", "is_challenge", "possible_success",
    "wp_no_challenge", "wp_successful_challenge", "wp_unsuccessful_challenge",
    "challenge_wpa", "default_optimal_threshold", "custom_optimal_threshold",
    "prob_current_learned", "prob_average_learned",
    "prob_average_optimal", "prob_current_optimal",
    "expected_wpa_current_learned", "expected_wpa_average_learned",
    "expected_wpa_average_optimal", "expected_wpa_current_optimal",
    "actual_wpa"
  ]
  evaluation_df = plays[output_columns].sort_values("pitch_index").reset_index(drop=True)
  # Save evaluated play-by-play
  evaluation_df.to_csv(f"{FILE_PATH}data/challenge_evaluation.csv", index=False)
  # Display evaluation summary
  print(f"Evaluated pitches: {len(evaluation_df):,}")
  print(f"Teams: {len(teams)}")
  print(f"Batters: {len(rosters[rosters['role'] == 'batter'])}")
  print(f"Catchers: {len(rosters[rosters['role'] == 'catcher'])}")
  print(f"Actual challenges: {evaluation_df['is_challenge'].sum():,}")
  print(f"Saved: {FILE_PATH}data/challenge_evaluation.csv")
  print(evaluation_df.head())

  team_df = evaluation_df.groupby("challenge_team").agg(actual_wpa=("actual_wpa", "sum"),
                                                        average_expected_wpa=("expected_wpa_average_learned", "sum"),
                                                        team_expected_wpa=("expected_wpa_current_learned", "sum"),
                                                        average_optimal_wpa=("expected_wpa_average_optimal", "sum"),
                                                        team_optimal_wpa=("expected_wpa_current_optimal", "sum")).reset_index()
  team_df["abs+"] = (100 * (team_df["actual_wpa"] / team_df["average_optimal_wpa"])).round().astype(int)
  team_df["potential_abs+"] = (100 * (team_df["team_optimal_wpa"] / team_df["average_optimal_wpa"])).round().astype(int)
  team_df["efficiency"] = team_df["actual_wpa"] / team_df["team_optimal_wpa"]
  team_df["wins_added"] = team_df["actual_wpa"]
  team_df["wins_below_potential"] = -(team_df["wins_added"] - team_df["team_optimal_wpa"])
  team_df.rename(columns={"challenge_team":"team"}, inplace=True)
  cols = ["team", "efficiency", "abs+", "potential_abs+", "wins_added", "wins_below_potential"]
  team_df = team_df[cols].sort_values("efficiency", ascending=False).reset_index(drop=True)
  team_df.insert(0, "rank", np.arange(len(team_df)) + 1)
  team_df["efficiency"] = team_df["efficiency"].round(2)
  team_df["wins_added"] = team_df["wins_added"].round(2)
  team_df["wins_below_potential"] = team_df["wins_below_potential"].round(2)
  team_df.to_csv(f"{FILE_PATH}results/team_stats.csv", index=False)

  catcher_df = evaluation_df[evaluation_df["challenge_pos"] == "catcher"].groupby("player_name").agg(samples=("player_name", "count"),
                                                        actual_wpa=("actual_wpa", "sum"),
                                                        average_expected_wpa=("expected_wpa_average_learned", "sum"),
                                                        player_expected_wpa=("expected_wpa_current_learned", "sum"),
                                                        average_optimal_wpa=("expected_wpa_average_optimal", "sum"),
                                                        player_optimal_wpa=("expected_wpa_current_optimal", "sum")).reset_index()
  catcher_df["wins_added"] = catcher_df["actual_wpa"]
  catcher_df["potential_wins_added"] = catcher_df["player_optimal_wpa"]
  catcher_df["wins_below_potential"] = -(catcher_df["wins_added"] - catcher_df["player_optimal_wpa"])
  cols = ["player_name", "samples", "wins_added", "potential_wins_added", "wins_below_potential"]
  catcher_df = catcher_df[catcher_df["samples"] >= MIN_CATCHER_SAMPLES][cols].sort_values("wins_below_potential", ascending=True).reset_index(drop=True)
  catcher_df.insert(0, "rank", np.arange(len(catcher_df)) + 1)
  catcher_df["wins_added"] = catcher_df["wins_added"].round(3)
  catcher_df["potential_wins_added"] = catcher_df["potential_wins_added"].round(3)
  catcher_df["wins_below_potential"] = catcher_df["wins_below_potential"].round(3)
  catcher_df.to_csv(f"{FILE_PATH}results/catcher_stats.csv", index=False)

  batter_df = evaluation_df[evaluation_df["challenge_pos"] == "batter"].groupby("player_name").agg(samples=("player_name", "count"),
                                                        actual_wpa=("actual_wpa", "sum"),
                                                        average_expected_wpa=("expected_wpa_average_learned", "sum"),
                                                        player_expected_wpa=("expected_wpa_current_learned", "sum"),
                                                        average_optimal_wpa=("expected_wpa_average_optimal", "sum"),
                                                        player_optimal_wpa=("expected_wpa_current_optimal", "sum")).reset_index()
  batter_df["wins_added"] = batter_df["actual_wpa"]
  batter_df["potential_wins_added"] = batter_df["player_optimal_wpa"]
  batter_df["wins_below_potential"] = -(batter_df["wins_added"] - batter_df["player_optimal_wpa"])
  cols = ["player_name", "samples", "wins_added", "potential_wins_added", "wins_below_potential"]
  batter_df = batter_df[batter_df["samples"] >= MIN_BATTER_SAMPLES][cols].sort_values("wins_below_potential", ascending=True).reset_index(drop=True)
  batter_df.insert(0, "rank", np.arange(len(batter_df)) + 1)
  batter_df["wins_added"] = batter_df["wins_added"].round(3)
  batter_df["potential_wins_added"] = batter_df["potential_wins_added"].round(3)
  batter_df["wins_below_potential"] = batter_df["wins_below_potential"].round(3)
  batter_df.to_csv(f"{FILE_PATH}results/batter_stats.csv", index=False)
