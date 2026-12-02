import os

import arviz as az
import jax
import numpy as np
import pandas as pd
import pymc as pm
import pymc.sampling.jax as pmjax
import pytensor.tensor as pt
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
from scipy.special import expit, ndtr
from scipy.stats import rankdata
from sklearn.metrics import brier_score_loss, log_loss
from tqdm.auto import tqdm

from config import (
  AGGRESSION_SDS, FILE_PATH, MIN_TEST_SAMPLES, N_CHAINS, N_SAMPLES,
  PREDICTION_DRAWS, Q_CUTOFF, ROUNDING_SD, SEED, TARGET_ACCEPT,
  TEST_SIZE, THRESHOLDS, TUNE, VISION_HYPERS,
)


# Prepare data for the Bayesian model
def prepare_learning_data(df, n_visions, n_priors):
  indices = prob_lookup.get_indexer(df["pitch_index"])
  if np.any(indices < 0):
    raise ValueError("Some learning pitches are missing from challenge_probs.npz")
  probs = prob_array[indices]
  if probs.shape != (len(df), n_visions, n_priors, len(thresholds) - 1):
    raise ValueError("Saved challenge probability dimensions do not match")
  optimal = df["optimal_aggression"].to_numpy(dtype=float)
  if np.any((optimal < 1) | (optimal >= len(thresholds))):
    raise ValueError("Learning pitches must have an ordinary threshold strategy")
  return {"q": np.ascontiguousarray(probs),
          "y": df["is_challenge"].to_numpy(dtype=int),
          "player": df["player_idx"].to_numpy(dtype=int),
          "team": df["team_idx"].to_numpy(dtype=int),
          "optimal": optimal - 1,
          "count": df["count_idx"].to_numpy(dtype=int),
          "bases": df["bases_idx"].to_numpy(dtype=int),
          "outs": df["outs"].to_numpy(dtype=int),
          "remaining": df["remaining_idx"].to_numpy(dtype=int)}


# Build Bayesian model for one role with shared league prior weighting
def build_player_model(data, vision_hyper, prior_bounds, aggression_prior, rounding_sd):
  train = data["train"]
  n_players = len(data["players"])
  n_teams = len(data["teams"])
  n_visions = train["q"].shape[1]
  n_priors = train["q"].shape[2]
  n_strategies = train["q"].shape[3]
  midpoint = (n_strategies - 1) / 2
  prior_grid = data["prior_grid"]
  prior_lower = float(prior_bounds["lower"])
  prior_upper = float(prior_bounds["upper"])
  if n_priors < 2 or prior_lower >= prior_upper:
    raise ValueError("Learning prior weighting requires at least two distinct prior grid values")
  if prior_lower < prior_grid[0] or prior_upper > prior_grid[-1]:
    raise ValueError("Prior-weight bounds must lie within the saved prior grid")
  with pm.Model() as model:
    # Learn one shared prior weight for this role
    prior_weight = pm.Uniform("prior_weight", lower=prior_lower, upper=prior_upper)
    prior_index = (n_priors - 1) * (prior_weight - prior_grid[0]) / (prior_grid[-1] - prior_grid[0])
    # Learn league vision distribution and player-specific vision
    vision_mean_latent = pm.Normal("vision_mean_latent", mu=vision_hyper["mean_loc"], sigma=vision_hyper["mean_sd"])
    vision_sd_latent = pm.HalfNormal("vision_sd_latent", sigma=vision_hyper["sd_scale"])
    vision_raw = pm.Normal("vision_raw", mu=0, sigma=1, shape=n_players)
    vision_index = (n_visions - 1) * pm.math.sigmoid(vision_mean_latent + vision_sd_latent * vision_raw)
    # Learn sensitivity to the optimal strategy
    beta = pm.LogNormal("beta", mu=0, sigma=aggression_prior["beta"])
    # Learn league and state aggression adjustments
    league = pm.Normal("league", mu=0, sigma=aggression_prior["league"])
    count_raw = pm.Normal("count_raw", mu=0, sigma=aggression_prior["count"], shape=12)
    count_aggression = pm.Deterministic("count_aggression", count_raw - pt.mean(count_raw))
    bases_raw = pm.Normal("bases_raw", mu=0, sigma=aggression_prior["bases"], shape=8)
    bases_aggression = pm.Deterministic("bases_aggression", bases_raw - pt.mean(bases_raw))
    outs_raw = pm.Normal("outs_raw", mu=0, sigma=aggression_prior["outs"], shape=3)
    outs_aggression = pm.Deterministic("outs_aggression", outs_raw - pt.mean(outs_raw))
    remaining_raw = pm.Normal("remaining_raw", mu=0, sigma=aggression_prior["challenges"], shape=2)
    remaining_aggression = pm.Deterministic("remaining_aggression", remaining_raw - pt.mean(remaining_raw))
    # Learn player aggression hierarchy
    player_sd = pm.HalfNormal("player_sd", sigma=aggression_prior["player"])
    player_raw = pm.Normal("player_raw", mu=0, sigma=1, shape=n_players)
    player_aggression = pm.Deterministic("player_aggression", player_sd * player_raw)
    # Learn centered team aggression hierarchy
    team_sd = pm.HalfNormal("team_sd", sigma=aggression_prior["team"])
    team_raw = pm.Normal("team_raw", mu=0, sigma=1, shape=n_teams)
    team_aggression = pm.Deterministic("team_aggression", team_sd * (team_raw - pt.mean(team_raw)))
    # Calculate pitch-level aggression
    aggression = (midpoint + beta * (train["optimal"] - midpoint) + league +
                  count_aggression[train["count"]] +
                  bases_aggression[train["bases"]] +
                  outs_aggression[train["outs"]] +
                  remaining_aggression[train["remaining"]] +
                  player_aggression[train["player"]] +
                  team_aggression[train["team"]])
    # Smooth aggression across strategies
    cutpoints = np.arange(0.5, n_strategies - 1, 1.0)
    cdf = 0.5 * (1 + pt.erf((cutpoints[None, :] - aggression[:, None]) / (rounding_sd * np.sqrt(2))))
    strategy_probs = pt.concatenate([cdf[:, :1], cdf[:, 1:] - cdf[:, :-1], 1 - cdf[:, -1:]], axis=1)
    # Find neighboring vision and prior indices
    v0 = pt.cast(pt.clip(pt.floor(vision_index), 0, n_visions - 2), "int64")
    p0 = pt.cast(pt.clip(pt.floor(prior_index), 0, n_priors - 2), "int64")
    vw = vision_index - v0
    pw = prior_index - p0
    # Gather four neighboring configurations and all strategies
    players = train["player"]
    n_pitches = len(players)
    q_flat = pt.as_tensor_variable(train["q"].reshape(n_pitches, -1))
    base = (v0[players] * n_priors + p0) * n_strategies
    offsets = np.array([0, n_strategies, n_priors * n_strategies, (n_priors + 1) * n_strategies])
    indices = (base[:, None, None] + offsets[None, :, None] +
               pt.arange(n_strategies)[None, None, :]).reshape((n_pitches, 4 * n_strategies))
    corners = pt.take_along_axis(q_flat, indices, axis=1).reshape((n_pitches, 4, n_strategies))
    # Average over strategies, then interpolate prior and vision
    rates = pt.sum(corners * strategy_probs[:, None, :], axis=2)
    q0 = (1 - pw) * rates[:, 0] + pw * rates[:, 1]
    q1 = (1 - pw) * rates[:, 2] + pw * rates[:, 3]
    challenge_prob = (1 - vw[players]) * q0 + vw[players] * q1
    # Bernoulli likelihood for observed decisions
    challenge_prob = pt.clip(challenge_prob, 1e-8, 1 - 1e-8)
    y = pt.as_tensor_variable(train["y"])
    pm.Potential("challenge_likelihood", pt.sum(y * pt.log(challenge_prob) + (1 - y) * pt.log1p(-challenge_prob)))
  return model


# Calculate held-out challenge predictions
def predict_player_parameters(data, trace, rounding_sd, n_draws=200):
  test = data["test"]
  posterior = trace.posterior
  n_visions = len(data["vision_grid"])
  n_priors = len(data["prior_grid"])
  n_strategies = test["q"].shape[3]
  midpoint = (n_strategies - 1) / 2
  names = ["vision_mean_latent", "vision_sd_latent", "vision_raw",
           "prior_weight", "beta", "league", "count_aggression", "bases_aggression",
           "outs_aggression", "remaining_aggression",
           "player_aggression", "team_aggression"]
  samples = {name: np.asarray(posterior[name]).reshape((-1,) + posterior[name].shape[2:])
             for name in names}
  draws = np.linspace(0, len(samples["league"]) - 1,
                      min(n_draws, len(samples["league"])), dtype=int)
  predictions = np.zeros(len(test["y"]))
  rows = np.arange(len(test["y"]))
  cutpoints = np.arange(0.5, n_strategies - 1, 1.0)
  q = test["q"]
  prior_grid = data["prior_grid"]
  # Process posterior draws one at a time
  for d in draws:
    # Calculate continuous player vision and shared prior index
    vision_index = (n_visions - 1) * expit(
        samples["vision_mean_latent"][d] + samples["vision_sd_latent"][d] * samples["vision_raw"][d])
    prior_index = (n_priors - 1) * (samples["prior_weight"][d] - prior_grid[0]) / (prior_grid[-1] - prior_grid[0])
    # Calculate continuous aggression for each held-out pitch
    aggression = (midpoint + samples["beta"][d] * (test["optimal"] - midpoint) + samples["league"][d] +
                  samples["count_aggression"][d][test["count"]] +
                  samples["bases_aggression"][d][test["bases"]] +
                  samples["outs_aggression"][d][test["outs"]] +
                  samples["remaining_aggression"][d][test["remaining"]] +
                  samples["player_aggression"][d][test["player"]] +
                  samples["team_aggression"][d][test["team"]])
    # Calculate smooth strategy probabilities
    cdf = ndtr((cutpoints[None, :] - aggression[:, None]) / rounding_sd)
    strategy_probs = np.concatenate([cdf[:, :1], np.diff(cdf, axis=1),
                                     1 - cdf[:, -1:]], axis=1)
    # Calculate neighboring vision and prior indices
    v = vision_index[test["player"]]
    p = np.full(len(test["y"]), prior_index)
    v0 = np.clip(np.floor(v).astype(int), 0, n_visions - 2)
    p0 = np.clip(np.floor(p).astype(int), 0, n_priors - 2)
    vw = v - v0
    pw = p - p0
    # Average over strategies, then interpolate prior and vision
    q00 = np.sum(q[rows, v0, p0] * strategy_probs, axis=1)
    q01 = np.sum(q[rows, v0, p0 + 1] * strategy_probs, axis=1)
    q10 = np.sum(q[rows, v0 + 1, p0] * strategy_probs, axis=1)
    q11 = np.sum(q[rows, v0 + 1, p0 + 1] * strategy_probs, axis=1)
    q0 = (1 - pw) * q00 + pw * q01
    q1 = (1 - pw) * q10 + pw * q11
    predictions += ((1 - vw) * q0 + vw * q1) / len(draws)
  return np.clip(predictions, 1e-8, 1 - 1e-8)


# Calculate league population moments under logistic-Normal distributions
def population_moments(mean_draws, sd_draws, grid):
  nodes, weights = np.polynomial.hermite.hermgauss(20)
  weights = weights / np.sqrt(np.pi)
  indices = (len(grid) - 1) * expit(mean_draws[:, :, None] +
            np.sqrt(2) * sd_draws[:, :, None] * nodes)
  mean_indices = np.sum(indices * weights, axis=2)
  variance_indices = np.maximum(np.sum(indices**2 * weights, axis=2) - mean_indices**2, 0)
  step = (grid[-1] - grid[0]) / (len(grid) - 1)
  return np.mean(grid[0] + step * mean_indices), np.mean(abs(step) * np.sqrt(variance_indices))


# Calculate exact predictive interval for a group of probabilities
def get_calibration_interval(probs, confidence):
  distribution = np.array([1.0])
  for p in probs:
    distribution = np.convolve(distribution, [1 - p, p])
  cdf = np.cumsum(distribution)
  cdf[-1] = 1
  tail = (1 - confidence) / 2
  lower = np.searchsorted(cdf, tail) / len(probs)
  upper = np.searchsorted(cdf, 1 - tail) / len(probs)
  return lower, upper


# Interpolate the precomputed mean threshold
def get_effective_threshold(aggression):
  index = np.clip((aggression - threshold_indices[0]) / threshold_step,
                  0, len(threshold_values) - 1)
  lower = np.minimum(index.astype(int), len(threshold_values) - 2)
  weight = index - lower
  return threshold_values[lower] + weight * (threshold_values[lower + 1] - threshold_values[lower])


# Calculate posterior parameter summaries for each role
def build_parameter_df(role):
  ids = learned[f"{role}_player_ids"].astype(int)
  names = learned[f"{role}_player_names"]
  vision_grid = learned[f"{role}_vision_grid"]
  # Load full posterior
  posterior = az.from_netcdf(f"{FILE_PATH}distributions/{role}_parameters.nc").posterior
  vision_mean = np.asarray(posterior["vision_mean_latent"]).reshape(-1, 1)
  vision_sd = np.asarray(posterior["vision_sd_latent"]).reshape(-1, 1)
  vision_raw = np.asarray(posterior["vision_raw"]).reshape(-1, len(ids))
  prior_draws = 100 * np.asarray(posterior["prior_weight"]).reshape(-1)
  # Convert vision indices to physical units
  vision_indices = (len(vision_grid) - 1) * expit(vision_mean + vision_sd * vision_raw)
  vision_draws = vision_grid[0] + (vision_grid[-1] - vision_grid[0]) * vision_indices / (len(vision_grid) - 1)
  # Group the shared opportunity distribution for this role
  columns = ["optimal_aggression", "count_idx", "bases_idx", "outs", "remaining_idx"]
  opportunities = (learning_df.loc[learning_df["challenge_role"] == role]
                   .groupby(columns).size().reset_index(name="n"))
  optimal = opportunities["optimal_aggression"].to_numpy(dtype=int) - 1
  if np.any((optimal < 0) | (optimal >= len(THRESHOLDS))):
    raise ValueError("Aggression summaries require an ordinary threshold strategy")
  weights = opportunities["n"].to_numpy(dtype=float)
  weights /= weights.sum()
  optimal_thresholds = THRESHOLDS[optimal]
  count = opportunities["count_idx"].to_numpy(dtype=int)
  bases = opportunities["bases_idx"].to_numpy(dtype=int)
  outs = opportunities["outs"].to_numpy(dtype=int)
  remaining = opportunities["remaining_idx"].to_numpy(dtype=int)
  # Calculate league and state aggression for every posterior draw
  beta = np.asarray(posterior["beta"]).reshape(-1, 1)
  league = np.asarray(posterior["league"]).reshape(-1, 1)
  count_aggression = np.asarray(posterior["count_aggression"]).reshape(-1, 12)
  bases_aggression = np.asarray(posterior["bases_aggression"]).reshape(-1, 8)
  outs_aggression = np.asarray(posterior["outs_aggression"]).reshape(-1, 3)
  remaining_aggression = np.asarray(posterior["remaining_aggression"]).reshape(-1, 2)
  player_aggression = np.asarray(posterior["player_aggression"]).reshape(-1, len(ids))
  midpoint = (len(THRESHOLDS) - 1) / 2
  state_aggression = (midpoint + beta * (optimal[None, :] - midpoint) + league +
                      count_aggression[:, count] + bases_aggression[:, bases] +
                      outs_aggression[:, outs] + remaining_aggression[:, remaining])
  # Save neutral-player threshold decreases for the league heatmaps
  effective = get_effective_threshold(state_aggression)
  opportunities["aggression"] = (100 * (optimal_thresholds[None, :] - effective)).mean(axis=0)
  aggression_opportunities[role] = opportunities
  # Average each player's threshold decrease over the same opportunities
  aggression_draws = np.empty_like(player_aggression)
  for i in tqdm(range(len(ids)), desc=f"{role.title()} aggression"):
    effective = get_effective_threshold(state_aggression + player_aggression[:, i:i + 1])
    aggression_draws[:, i] = 100 * (optimal_thresholds @ weights - effective @ weights)
  aggression_samples[role] = aggression_draws
  # Calculate percentile ranks separately for every posterior draw
  vision_percentiles = 100 * (rankdata(-vision_draws, axis=1, method="average") - 1) / (len(ids) - 1)
  aggression_percentiles = 100 * (rankdata(aggression_draws, axis=1, method="average") - 1) / (len(ids) - 1)
  # Construct player parameter dataframe
  return pd.DataFrame({
    "player": ids,
    "player_name": names,
    "vision_mu": vision_draws.mean(axis=0),
    "vision_sigma": vision_draws.std(axis=0),
    "vision_percentile": vision_percentiles.mean(axis=0),
    "prior_mu": np.full(len(ids), prior_draws.mean()),
    "prior_sigma": np.full(len(ids), prior_draws.std()),
    "prior_percentile": np.full(len(ids), 50.0),
    "aggression_mu": aggression_draws.mean(axis=0),
    "aggression_sigma": aggression_draws.std(axis=0),
    "aggression_percentile": aggression_percentiles.mean(axis=0)
  })


if __name__ == "__main__":
  os.makedirs(f"{FILE_PATH}distributions", exist_ok=True)
  os.makedirs(f"{FILE_PATH}figures", exist_ok=True)
  pd.set_option("display.max_columns", None)
  pd.set_option("display.max_rows", None)

  print("JAX:", jax.__version__)
  print("Backend:", jax.default_backend())

  # Load called pitch data
  learning_df = pd.read_csv(f"{FILE_PATH}data/pbp_called.csv")
  # Load optimal policies and metadata
  with np.load(f"{FILE_PATH}data/optimal_thresholds.npz") as data:
    policies = {f"{season}_{side}_{role}": data[f"{season}_{side}_{role}_policy"]
                for season in ["regular", "playoffs"] for side in ["home", "away"]
                for role in ["batter", "catcher"]}
    catcher_visions = data["catcher_visions"]
    batter_visions = data["batter_visions"]
    catcher_priors = data["catcher_priors"]
    batter_priors = data["batter_priors"]
    thresholds = data["thresholds"]
    max_score_margin = int(data["max_score_margin"])
    max_innings = int(data["max_innings"])
  # Limit to batter and catcher observations
  learning_df["challenge_pos"] = learning_df["challenge_pos"].str.lower()
  learning_df = learning_df[learning_df["challenge_pos"].isin(["batter", "catcher"])].copy()
  learning_df = learning_df[learning_df["challenge_pos"] == learning_df["challenge_role"]].copy()
  # Identify the challenging team and remaining challenges
  learning_df["is_home"] = np.where(learning_df["challenge_role"] == "batter",
                                    learning_df["is_top"] == 0, learning_df["is_top"] == 1)
  learning_df["challenges_remaining"] = np.where(learning_df["is_home"],
                                                  learning_df["home_challenges_remaining"],
                                                  learning_df["away_challenges_remaining"])
  learning_df = learning_df[learning_df["challenges_remaining"] > 0].reset_index(drop=True)
  # Construct game state indices
  learning_df["inning_idx"] = np.minimum(learning_df["inning"], max_innings) - 1
  learning_df["count_idx"] = 3 * learning_df["balls"] + learning_df["strikes"]
  learning_df["bases_idx"] = 4 * learning_df["on_3b"] + 2 * learning_df["on_2b"] + learning_df["on_1b"]
  learning_df["state24"] = 8 * learning_df["outs"] + learning_df["bases_idx"]
  learning_df["remaining_idx"] = learning_df["challenges_remaining"] - 1
  margin = np.where(learning_df["is_home"], learning_df["score_margin"], -learning_df["score_margin"])
  learning_df["margin_idx"] = np.clip(margin, -max_score_margin + 1, max_score_margin - 1) + max_score_margin
  # Assign the optimal aggression index for each pitch
  learning_df["season"] = np.where(learning_df["game_type"] == "R", "regular", "playoffs")
  optimal_aggression = np.zeros(len(learning_df), dtype=np.int8)
  for season in ["regular", "playoffs"]:
    for side in ["home", "away"]:
      for role in ["batter", "catcher"]:
        selected = ((learning_df["season"] == season) &
                    (learning_df["is_home"] == (side == "home")) &
                    (learning_df["challenge_role"] == role)).to_numpy()
        sub = learning_df.loc[selected]
        policy = policies[f"{season}_{side}_{role}"]
        optimal_aggression[selected] = policy[
          sub["inning_idx"].to_numpy(dtype=int),
          sub["margin_idx"].to_numpy(dtype=int),
          sub["state24"].to_numpy(dtype=int),
          sub["count_idx"].to_numpy(dtype=int),
          sub["challenges_remaining"].to_numpy(dtype=int),
          0]
  learning_df["optimal_aggression"] = optimal_aggression
  print(f"Eligible observations: {len(learning_df):,}")

  # Load precomputed pitch challenge probabilities
  with np.load(f"{FILE_PATH}data/challenge_probs.npz") as data:
    prob_array = data["probs"]
    prob_pitch_ids = data["pitch_index"]
    assert np.allclose(data["thresholds"], thresholds[1:])
    assert np.allclose(data["batter_visions"], batter_visions)
    assert np.allclose(data["catcher_visions"], catcher_visions)
    assert np.allclose(data["batter_priors"], batter_priors)
    assert np.allclose(data["catcher_priors"], catcher_priors)
  prob_lookup = pd.Index(prob_pitch_ids)
  assert prob_lookup.is_unique
  # Identify the 30 teams
  teams = np.sort(learning_df["challenge_team"].dropna().unique())
  if len(teams) != 30 or learning_df["challenge_team"].isna().any():
    raise ValueError("Expected 30 teams with no missing team abbreviations")
  # Index players and split observations separately by role
  rng = np.random.default_rng(SEED)
  learning_data = {}
  for role, visions, priors in [
    ("batter", batter_visions, batter_priors),
    ("catcher", catcher_visions, catcher_priors)]:
    sub = learning_df[learning_df["challenge_role"] == role].copy().reset_index(drop=True)
    players = np.sort(sub["challenge_player"].unique().astype(int))
    sub["player_idx"] = pd.Categorical(sub["challenge_player"], categories=players).codes
    sub["team_idx"] = pd.Categorical(sub["challenge_team"], categories=teams).codes
    vision_grid = np.asarray(visions)
    prior_grid = np.asarray(priors)
    # Randomly hold out 10% for each player with at least 10 observations
    train_mask = np.ones(len(sub), dtype=bool)
    for indices in sub.groupby("player_idx").indices.values():
      if len(indices) >= MIN_TEST_SAMPLES:
        n_test = max(1, round(len(indices) * TEST_SIZE))
        train_mask[rng.choice(indices, size=n_test, replace=False)] = False
    # Prepare training and testing observations
    train = prepare_learning_data(sub[train_mask], len(vision_grid), len(prior_grid))
    test = prepare_learning_data(sub[~train_mask], len(vision_grid), len(prior_grid))
    # Remove training pitches with very low maximum challenge probability
    keep = train["q"][..., :-1].max(axis=(1, 2, 3)) >= Q_CUTOFF
    removed = (~keep).sum()
    removed_challenges = train["y"][~keep].sum()
    train = {key: values[keep] for key, values in train.items()}
    # Store training and testing observations
    learning_data[role] = {
      "players": players,
      "teams": teams,
      "vision_grid": vision_grid,
      "prior_grid": prior_grid,
      "train": train,
      "test": test,
      "test_rows": sub.loc[~train_mask, ["pitch_index", "challenge_player", "challenge_team", "is_challenge"]].reset_index(drop=True)
    }
    print(f"{role.title()}: {len(players)} players, {len(teams)} teams, {len(train['y']):,} train, {len(test['y']):,} test")
    print(f"Removed: {removed:,} pitches ({removed / (len(train['y']) + removed):.1%}), including {removed_challenges:,} challenges")

  # Define role-specific prior-weight bounds from saved grids
  PRIOR_BOUNDS = {
    role: {
      "lower": float(data["prior_grid"].min()),
      "upper": float(data["prior_grid"].max())
    }
    for role, data in learning_data.items()
  }
  # Fit and save each role independently
  role_traces = {}
  for i, role in enumerate(["batter", "catcher"]):
    bounds = PRIOR_BOUNDS[role]
    print(f"Fitting {role}: prior weight Uniform({bounds['lower']:.3f}, {bounds['upper']:.3f})")
    model = build_player_model(learning_data[role], VISION_HYPERS[role], bounds,
                               AGGRESSION_SDS[role], ROUNDING_SD)
    with model:
      trace = pmjax.sample_numpyro_nuts(draws=N_SAMPLES, tune=TUNE, chains=N_CHAINS,
                                        target_accept=TARGET_ACCEPT, random_seed=SEED + i)
    trace.to_netcdf(f"{FILE_PATH}distributions/{role}_parameters.nc")
    role_traces[role] = trace
    prior_samples = np.asarray(trace.posterior["prior_weight"])
    print(f"{role.title()} prior weight: {prior_samples.mean():.4f} ± {prior_samples.std():.4f}")
    beta_samples = np.asarray(trace.posterior["beta"])
    print(f"{role.title()} beta: {beta_samples.mean():.4f} ± {beta_samples.std():.4f}")
  batter_trace = role_traces["batter"]
  catcher_trace = role_traces["catcher"]
  print("Saved independent batter and catcher posterior distributions")

  # Evaluate held-out predictions for both roles
  validation_rows = []
  validation_metrics = []
  parameter_summaries = {}
  for role, trace in [("batter", batter_trace), ("catcher", catcher_trace)]:
    data = learning_data[role]
    predictions = predict_player_parameters(data, trace, ROUNDING_SD, PREDICTION_DRAWS)
    y = data["test"]["y"]
    # Store held-out predictions and evaluation metrics
    test_df = data["test_rows"].copy()
    test_df["challenge_role"] = role
    test_df["predicted_challenge_prob"] = predictions
    validation_rows.append(test_df)
    validation_metrics.append({"role": role, "test_pitches": len(y),
                               "log_loss": log_loss(y, predictions, labels=[0, 1]),
                               "brier_score": brier_score_loss(y, predictions)})
    # Match player names to player IDs
    name_lookup = (learning_df.loc[learning_df["challenge_pos"] == role,
                                  ["challenge_player", "player_name"]]
                   .drop_duplicates(subset="challenge_player")
                   .set_index("challenge_player")["player_name"])
    player_names = name_lookup.reindex(data["players"]).fillna("").to_numpy(dtype=str)
    # Extract posterior samples
    posterior = trace.posterior
    vision_grid = data["vision_grid"]
    prior_grid = data["prior_grid"]
    vision_mean_draws = np.asarray(posterior["vision_mean_latent"])
    vision_sd_draws = np.asarray(posterior["vision_sd_latent"])
    prior_draws = np.asarray(posterior["prior_weight"])
    vision_index_draws = (len(vision_grid) - 1) * expit(
        vision_mean_draws[:, :, None] + vision_sd_draws[:, :, None] * np.asarray(posterior["vision_raw"]))
    prior_index_draws = (len(prior_grid) - 1) * (prior_draws - prior_grid[0]) / (prior_grid[-1] - prior_grid[0])
    aggression_draws = np.asarray(posterior["player_aggression"])
    team_aggression_draws = np.asarray(posterior["team_aggression"])
    # Convert vision indices to physical values
    vision_step = (vision_grid[-1] - vision_grid[0]) / (len(vision_grid) - 1)
    vision_draws = vision_grid[0] + vision_step * vision_index_draws
    n_players = len(data["players"])
    shared_prior_mean = prior_draws.mean()
    shared_prior_sd = prior_draws.std()
    # Calculate league population moments
    league_vision_mean, league_vision_sd = population_moments(vision_mean_draws, vision_sd_draws, vision_grid)
    # Store player, team, and league posterior summaries
    parameter_summaries[role] = {
      "player_ids": data["players"],
      "player_names": player_names,
      "teams": data["teams"],
      "player_vision_mean": vision_draws.mean(axis=(0, 1)),
      "player_vision_sd": vision_draws.std(axis=(0, 1)),
      "player_prior_mean": np.full(n_players, shared_prior_mean),
      "player_prior_sd": np.full(n_players, shared_prior_sd),
      "player_aggression_mean": aggression_draws.mean(axis=(0, 1)),
      "player_aggression_sd": aggression_draws.std(axis=(0, 1)),
      "team_aggression_mean": team_aggression_draws.mean(axis=(0, 1)),
      "team_aggression_sd": team_aggression_draws.std(axis=(0, 1)),
      "player_vision_index_mean": vision_index_draws.mean(axis=(0, 1)),
      "player_vision_index_sd": vision_index_draws.std(axis=(0, 1)),
      "player_prior_index_mean": np.full(n_players, prior_index_draws.mean()),
      "player_prior_index_sd": np.full(n_players, prior_index_draws.std()),
      "league_vision_mean": league_vision_mean,
      "league_vision_sd": league_vision_sd,
      "league_prior_mean": shared_prior_mean,
      "league_prior_sd": 0.0,
      "league_prior_posterior_sd": shared_prior_sd,
      "league_vision_latent_mean": vision_mean_draws.mean(),
      "league_vision_latent_sd": vision_sd_draws.mean(),
      "player_aggression_population_sd": np.asarray(posterior["player_sd"]).mean(),
      "team_aggression_population_sd": np.asarray(posterior["team_sd"]).mean(),
      "beta_mean": np.asarray(posterior["beta"]).mean(),
      "beta_sd": np.asarray(posterior["beta"]).std(),
      "league_aggression": np.asarray(posterior["league"]).mean(),
      "count_aggression": np.asarray(posterior["count_aggression"]).mean(axis=(0, 1)),
      "bases_aggression": np.asarray(posterior["bases_aggression"]).mean(axis=(0, 1)),
      "outs_aggression": np.asarray(posterior["outs_aggression"]).mean(axis=(0, 1)),
      "remaining_aggression": np.asarray(posterior["remaining_aggression"]).mean(axis=(0, 1)),
      "visions": batter_visions if role == "batter" else catcher_visions,
      "vision_grid": vision_grid,
      "prior_grid": prior_grid
    }
  # Display held-out performance
  validation_stats = pd.DataFrame(validation_metrics)
  print(validation_stats.round(6))
  # Save compact player, team, and league parameter estimates
  save_data = {}
  for role in ["batter", "catcher"]:
    save_data.update({f"{role}_{name}": value for name, value in parameter_summaries[role].items()})
  np.savez_compressed(f"{FILE_PATH}distributions/player_parameters.npz", **save_data,
                      thresholds=thresholds, rounding_sd=ROUNDING_SD)
  # Save held-out predictions and evaluation
  pd.concat(validation_rows, ignore_index=True).to_csv(f"{FILE_PATH}distributions/player_validation.csv", index=False)
  validation_stats.to_csv(f"{FILE_PATH}distributions/player_validation_metrics.csv", index=False)

  # Compare Bayesian predictions against constant league challenge rates
  for role in ["batter", "catcher"]:
    train = learning_data[role]["train"]["y"]
    test = learning_data[role]["test"]["y"]
    baseline_prob = train.mean()
    baseline_preds = np.full(len(test), baseline_prob)
    baseline_loss = log_loss(test, baseline_preds, labels=[0, 1])
    baseline_brier = brier_score_loss(test, baseline_preds)
    model = validation_stats[validation_stats["role"] == role].iloc[0]
    print(f"{role.title()}:")
    print(f"  Observed challenge rate: {test.mean():.4f}")
    print(f"  Baseline log loss: {baseline_loss:.4f}")
    print(f"  Bayesian log loss: {model['log_loss']:.4f}")
    print(f"  Log loss improvement: {100 * (baseline_loss - model['log_loss']) / baseline_loss:.1f}%")
    print(f"  Baseline Brier score: {baseline_brier:.4f}")
    print(f"  Bayesian Brier score: {model['brier_score']:.4f}")

  # Define calibration parameters
  GROUP_SIZE = 100
  CONFIDENCE = 0.95
  BATCH_SIZE = 10000
  # Calculate training predictions using the fitted posterior
  training_rows = []
  for role, trace in [("batter", batter_trace), ("catcher", catcher_trace)]:
    data = learning_data[role]
    train = data["train"]
    predictions = np.zeros(len(train["y"]))
    # Process training observations in batches
    for start in range(0, len(predictions), BATCH_SIZE):
      end = min(start + BATCH_SIZE, len(predictions))
      batch = {key: values[start:end] for key, values in train.items()}
      batch_data = {**data, "test": batch}
      predictions[start:end] = predict_player_parameters(batch_data, trace, ROUNDING_SD, PREDICTION_DRAWS)
    training_rows.append(pd.DataFrame({
      "challenge_role": role,
      "is_challenge": train["y"],
      "predicted_challenge_prob": predictions
    }))
    print(f"{role.title()}: calculated {len(predictions):,} training predictions")
  # Combine training and test predictions
  calibration_dfs = {
    "training": pd.concat(training_rows, ignore_index=True),
    "test": pd.concat(validation_rows, ignore_index=True)
  }
  # Calculate calibration statistics
  calibration_results = {}
  for split, calibration_df in calibration_dfs.items():
    calibration_results[split] = {}
    for role in ["batter", "catcher"]:
      # Sort observations by predicted challenge probability
      sub = calibration_df[calibration_df["challenge_role"] == role].sort_values("predicted_challenge_prob")
      preds = sub["predicted_challenge_prob"].to_numpy()
      actuals = sub["is_challenge"].to_numpy()
      # Divide observations into approximately equal-sized groups
      numgroups = max(1, round(len(preds) / GROUP_SIZE))
      groups = np.array_split(np.arange(len(preds)), numgroups)
      predicted, actual, lower_confidence, upper_confidence = [], [], [], []
      for rows in groups:
        group_preds = preds[rows]
        group_actuals = actuals[rows]
        predicted.append(group_preds.mean())
        actual.append(group_actuals.mean())
        lower, upper = get_calibration_interval(group_preds, CONFIDENCE)
        lower_confidence.append(lower)
        upper_confidence.append(upper)
      predicted = np.array(predicted)
      actual = np.array(actual)
      lower_confidence = np.array(lower_confidence)
      upper_confidence = np.array(upper_confidence)
      # Calculate percentage of groups within the predictive interval
      pct_in_interval = int(np.round(100 * np.mean((actual >= lower_confidence) & (actual <= upper_confidence))))
      calibration_results[split][role] = {
        "predicted": predicted,
        "actual": actual,
        "lower": lower_confidence,
        "upper": upper_confidence,
        "pct_in_interval": pct_in_interval
      }
  # Define consistent axis limits across training and test figures
  role_limits = {}
  for role in ["batter", "catcher"]:
    role_limits[role] = min(1, 1.05 * max(calibration_results[split][role][key].max() for split in ["training", "test"] for key in ["predicted", "actual", "upper"]))
  # Plot training and test calibration
  for split in ["training", "test"]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    fig.suptitle(f"{split.title()} Challenge Probability Calibration", fontsize=16)
    for role, ax in zip(["batter", "catcher"], axes):
      results = calibration_results[split][role]
      predicted = results["predicted"]
      actual = results["actual"]
      lower_confidence = results["lower"]
      upper_confidence = results["upper"]
      pct_in_interval = results["pct_in_interval"]
      vmax = role_limits[role]
      # Plot calibration
      ax.fill_between(predicted, lower_confidence, upper_confidence, alpha=0.2, color="blue", zorder=1, label=f"{CONFIDENCE:.0%} Predictive Interval")
      ax.plot([0, vmax], [0, vmax], "b-", zorder=2)
      ax.plot(predicted, actual, "k.", zorder=3, alpha=0.7, markersize=5, label=f"~{GROUP_SIZE} Samples")
      ax.set_xlabel("Predicted Challenge Rate")
      ax.set_ylabel("Actual Challenge Rate")
      ax.set_title(f"{role.title()}\n({pct_in_interval}% in Interval)")
      ax.set_xlim(0, vmax)
      ax.set_ylim(0, vmax)
      ax.set_aspect("equal")
      ax.xaxis.set_major_formatter(PercentFormatter(1))
      ax.yaxis.set_major_formatter(PercentFormatter(1))
      ax.legend(loc="upper left")
    plt.savefig(f"{FILE_PATH}figures/{split}_challenge_calibration.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close()

  # Calculate calibration statistics
  calibration_results = {}
  for split, calibration_df in calibration_dfs.items():
    # Sort batter and catcher observations together by predicted challenge probability
    sub = calibration_df.sort_values("predicted_challenge_prob")
    preds = sub["predicted_challenge_prob"].to_numpy()
    actuals = sub["is_challenge"].to_numpy()
    # Divide observations into approximately equal-sized groups
    numgroups = max(1, round(len(preds) / GROUP_SIZE))
    groups = np.array_split(np.arange(len(preds)), numgroups)
    predicted, actual, lower_confidence, upper_confidence = [], [], [], []
    for rows in groups:
      group_preds = preds[rows]
      group_actuals = actuals[rows]
      predicted.append(group_preds.mean())
      actual.append(group_actuals.mean())
      lower, upper = get_calibration_interval(group_preds, CONFIDENCE)
      lower_confidence.append(lower)
      upper_confidence.append(upper)
    predicted = np.array(predicted)
    actual = np.array(actual)
    lower_confidence = np.array(lower_confidence)
    upper_confidence = np.array(upper_confidence)
    # Calculate percentage of groups within the predictive interval
    pct_in_interval = int(np.round(100 * np.mean((actual >= lower_confidence) & (actual <= upper_confidence))))
    calibration_results[split] = {
      "predicted": predicted,
      "actual": actual,
      "lower": lower_confidence,
      "upper": upper_confidence,
      "pct_in_interval": pct_in_interval
    }
  # Define consistent axis limits across training and test panels
  vmax = min(1, 1.05 * max(calibration_results[split][key].max() for split in ["training", "test"] for key in ["predicted", "actual", "upper"]))
  # Plot training and test calibration
  fig, axes = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
  fig.suptitle("Challenge Probability Calibration", fontsize=16)
  for split, ax in zip(["training", "test"], axes):
    results = calibration_results[split]
    predicted = results["predicted"]
    actual = results["actual"]
    lower_confidence = results["lower"]
    upper_confidence = results["upper"]
    pct_in_interval = results["pct_in_interval"]
    # Plot calibration
    ax.fill_between(predicted, lower_confidence, upper_confidence, alpha=0.2, color="blue", zorder=1, label=f"{CONFIDENCE:.0%} Predictive Interval")
    ax.plot([0, vmax], [0, vmax], "b-", zorder=2)
    ax.plot(predicted, actual, "k.", zorder=3, alpha=0.7, markersize=5, label=f"~{GROUP_SIZE} Samples")
    ax.set_xlabel("Predicted Challenge Rate")
    ax.set_ylabel("Actual Challenge Rate")
    ax.set_title(f"{split.title()}\n({pct_in_interval}% in Interval)")
    ax.set_xlim(0, vmax)
    ax.set_ylim(0, vmax)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left")
  plt.savefig(f"{FILE_PATH}figures/combined_challenge_calibration.png", dpi=300, bbox_inches="tight", facecolor="white")
  plt.show()
  plt.close()

  # Load player metadata and parameter grids
  with np.load(f"{FILE_PATH}distributions/player_parameters.npz", allow_pickle=True) as data:
    learned = {key: data[key] for key in data.files}
  assert np.allclose(learned["thresholds"][1:], THRESHOLDS)
  aggression_samples = {}
  aggression_opportunities = {}
  # Precompute the mean threshold under Gaussian strategy smoothing
  threshold_step = 0.001
  rounding_sd = float(learned["rounding_sd"])
  threshold_indices = np.arange(-8 * rounding_sd,
                                len(THRESHOLDS) - 1 + 8 * rounding_sd + threshold_step / 2,
                                threshold_step)
  threshold_values = np.full_like(threshold_indices, THRESHOLDS[-1])
  for k in range(len(THRESHOLDS) - 1):
    cdf = ndtr((k + 0.5 - threshold_indices) / rounding_sd)
    threshold_values += (THRESHOLDS[k] - THRESHOLDS[k + 1]) * cdf
  # Create batter and catcher dataframes
  batter_df = build_parameter_df("batter")
  catcher_df = build_parameter_df("catcher")
  # Save results
  batter_df.to_csv(f"{FILE_PATH}distributions/batter_parameters.csv", index=False)
  catcher_df.to_csv(f"{FILE_PATH}distributions/catcher_parameters.csv", index=False)
  # Display results
  print(batter_df.sort_values("aggression_percentile", ascending=False).head(10).round(3))
  print(catcher_df.sort_values("aggression_percentile", ascending=False).head(10).round(3))

  # Load saved parameter metadata
  with np.load(f"{FILE_PATH}distributions/player_parameters.npz", allow_pickle=True) as data:
    learned = {key: data[key] for key in data.files}
  assert np.allclose(learned["thresholds"][1:], THRESHOLDS)
  visual_draws = {}
  plot_posteriors = {}
  role_colors = {"batter": "C0", "catcher": "C1"}
  # Calculate player-level posterior distributions
  for role in ["batter", "catcher"]:
    posterior = az.from_netcdf(f"{FILE_PATH}distributions/{role}_parameters.nc").posterior
    plot_posteriors[role] = posterior
    vision_grid = learned[f"{role}_vision_grid"]
    n_players = len(learned[f"{role}_player_ids"])
    vision_mean = np.asarray(posterior["vision_mean_latent"]).reshape(-1, 1)
    vision_sd = np.asarray(posterior["vision_sd_latent"]).reshape(-1, 1)
    vision_raw = np.asarray(posterior["vision_raw"]).reshape(-1, n_players)
    vision_index = (len(vision_grid) - 1) * expit(vision_mean + vision_sd * vision_raw)
    vision_draws = vision_grid[0] + (vision_grid[-1] - vision_grid[0]) * vision_index / (len(vision_grid) - 1)
    aggression_draws = aggression_samples[role]
    visual_draws[role] = {"vision": vision_draws, "aggression": aggression_draws}
  # Define figure settings
  settings = {
    "vision": ("Vision Mean (inches)", "Vision SD (inches)"),
    "aggression": ("Mean Threshold Decrease (percentage points)",
                   "Threshold Decrease SD (percentage points)")
  }
  # Plot player posterior means and standard deviations
  fig, axes = plt.subplots(2, 2, figsize=(15, 9))
  fig.subplots_adjust(top=0.89, bottom=0.09, left=0.07, right=0.97, hspace=0.40, wspace=0.23)
  for i, (parameter, (mean_label, sd_label)) in enumerate(settings.items()):
    means = {role: visual_draws[role][parameter].mean(axis=0) for role in ["batter", "catcher"]}
    sds = {role: visual_draws[role][parameter].std(axis=0) for role in ["batter", "catcher"]}
    mean_bins = np.histogram_bin_edges(np.concatenate(list(means.values())), bins=25)
    sd_bins = np.histogram_bin_edges(np.concatenate(list(sds.values())), bins=25)
    for role in ["batter", "catcher"]:
      axes[i, 0].hist(means[role], bins=mean_bins, density=True, color=role_colors[role],
                      alpha=0.5, label=role.title())
      axes[i, 1].hist(sds[role], bins=sd_bins, density=True, color=role_colors[role],
                      alpha=0.5, label=role.title())
    axes[i, 0].set_xlabel(mean_label)
    axes[i, 1].set_xlabel(sd_label)
    for ax in axes[i]:
      ax.set_ylabel("Density")
      ax.legend()
  # Add shared row titles
  fig.text(0.52, axes[0, 0].get_position().y1 + 0.04,
           "Player Vision Posterior Statistics", ha="center", fontsize=16)
  fig.text(0.52, axes[1, 0].get_position().y1 + 0.035,
           "Player Aggression Posterior Statistics", ha="center", fontsize=16)
  plt.savefig(f"{FILE_PATH}figures/posterior_statistics.png", dpi=300)
  plt.show()
  plt.close()

  # Calculate within-player posterior correlations
  player_correlations = {}
  for role in ["batter", "catcher"]:
    vision = visual_draws[role]["vision"]
    aggression = visual_draws[role]["aggression"]
    vision_z = (vision - vision.mean(axis=0)) / np.maximum(vision.std(axis=0), 1e-10)
    aggression_z = (aggression - aggression.mean(axis=0)) / np.maximum(aggression.std(axis=0), 1e-10)
    player_correlations[role] = np.mean(vision_z * aggression_z, axis=0) ** 2
  # Plot distributions of within-player correlations
  fig, axes = plt.subplots(1, 2, figsize=(12, 5))
  fig.subplots_adjust(top=0.82, bottom=0.15, left=0.07, right=0.97, wspace=0.20)
  fig.suptitle("Vision-Aggression Posterior Correlations by Player", fontsize=16)
  for ax, role in zip(axes, ["batter", "catcher"]):
    correlations = player_correlations[role]
    bins = np.histogram_bin_edges(correlations, bins=25)
    ax.hist(correlations, bins=bins, density=True, color=role_colors[role],
            alpha=0.7, edgecolor="white")
    ax.set_title(role.title(), fontsize=14)
    ax.set_xlabel("Within-Player Posterior Correlation ($r^2$)")
    ax.set_ylabel("Density")
  plt.savefig(f"{FILE_PATH}figures/posterior_correlations.png", dpi=300)
  plt.show()
  plt.close()

  # Define labels
  base_labels = ["Empty", "1st", "2nd", "1st & 2nd", "3rd", "1st & 3rd", "2nd & 3rd", "Loaded"]
  count_labels = [f"{balls}-{strikes}" for balls in range(4) for strikes in range(3)]
  # Load optimal policies for the current threshold grid
  with np.load(f"{FILE_PATH}data/optimal_thresholds.npz") as data:
    assert np.allclose(data["thresholds"][1:], THRESHOLDS)
    policies = {f"{season}_{side}_{role}": data[f"{season}_{side}_{role}_policy"]
                for season in ["regular", "playoffs"] for side in ["home", "away"]
                for role in ["batter", "catcher"]}
  # Average effective threshold decreases over shared game contexts
  league_state_grids = {}
  for role in ["batter", "catcher"]:
    columns = ["season", "is_home", "inning_idx", "margin_idx"]
    contexts = (learning_df.loc[learning_df["challenge_role"] == role]
                .groupby(columns).size().reset_index(name="n"))
    context_weights = contexts["n"].to_numpy(dtype=float)
    context_weights /= context_weights.sum()
    # Look up all displayed states for each observed game context
    optimal = np.empty((len(contexts), 24, 12, 2), dtype=int)
    for (season, is_home), sub in contexts.groupby(["season", "is_home"]):
      side = "home" if is_home else "away"
      policy = policies[f"{season}_{side}_{role}"]
      optimal[sub.index.to_numpy(dtype=int)] = policy[
        sub["inning_idx"].to_numpy(dtype=int),
        sub["margin_idx"].to_numpy(dtype=int),
        :, :, 1:3, 0]
    optimal -= 1
    if np.any((optimal < 0) | (optimal >= len(THRESHOLDS))):
      raise ValueError("Heatmap contexts must have an ordinary threshold strategy")
    # Calculate league and state aggression for every posterior draw
    posterior = plot_posteriors[role]
    beta = np.asarray(posterior["beta"]).reshape(-1, 1)
    league = np.asarray(posterior["league"]).reshape(-1, 1)
    count_aggression = np.asarray(posterior["count_aggression"]).reshape(-1, 12)
    bases_aggression = np.asarray(posterior["bases_aggression"]).reshape(-1, 8)
    outs_aggression = np.asarray(posterior["outs_aggression"]).reshape(-1, 3)
    remaining_aggression = np.asarray(posterior["remaining_aggression"]).reshape(-1, 2)
    midpoint = (len(THRESHOLDS) - 1) / 2
    optimal_aggression = midpoint + beta * (np.arange(len(THRESHOLDS))[None, :] - midpoint) + league
    league_state_grids[role] = {}
    for challenges in [2, 1]:
      grid = np.empty((24, 12))
      for state24 in range(24):
        outs = state24 // 8
        bases = state24 % 8
        for count in range(12):
          # Weight optimal strategies using the same contexts for every square
          weights = np.bincount(optimal[:, state24, count, challenges - 1],
                                weights=context_weights, minlength=len(THRESHOLDS))
          aggression = (optimal_aggression + count_aggression[:, count:count + 1] +
                        bases_aggression[:, bases:bases + 1] + outs_aggression[:, outs:outs + 1] +
                        remaining_aggression[:, challenges - 1:challenges])
          effective = get_effective_threshold(aggression)
          grid[state24, count] = (100 * (THRESHOLDS[None, :] - effective) @ weights).mean()
      league_state_grids[role][challenges] = grid
  # Use one symmetric color scale for both roles and challenge levels
  vmax = max(max(np.abs(grid).max() for grids in league_state_grids.values() for grid in grids.values()), 1e-6)
  norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
  cmap = plt.get_cmap("bwr")
  # Plot league aggression heatmaps
  for role in ["batter", "catcher"]:
    fig, axes = plt.subplots(2, 1, figsize=(13, 11))
    fig.subplots_adjust(top=0.85, bottom=0.06, left=0.18, right=0.88, hspace=0.18)
    # Center overall title over heatmaps
    title_x = (fig.subplotpars.left + fig.subplotpars.right) / 2
    fig.suptitle(f"{role.title()} League Aggression by Game State", fontsize=17, x=title_x, y=0.93)
    for ax, challenges in zip(axes, [2, 1]):
      grid = league_state_grids[role][challenges]
      im = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
      ax.set_title(f"{challenges} Challenge{'s' if challenges != 1 else ''} Remaining", fontsize=14, pad=10, loc="center")
      # Label counts
      ax.set_xticks(np.arange(12))
      ax.set_xticklabels(count_labels, fontsize=10)
      ax.xaxis.tick_top()
      # Label baserunner configurations
      ax.set_yticks(np.arange(24))
      ax.set_yticklabels(base_labels * 3, fontsize=9)
      # Label outs groups
      for outs in range(3):
        ax.text(-0.10, outs * 8 + 3.5, f"{outs} Out{'s' if outs != 1 else ''}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11, fontweight="bold")
      # Separate outs groups, extending through labels
      for boundary in [7.5, 15.5]:
        ax.axhline(boundary, xmin=-0.17, xmax=1, color="black", linewidth=1.3, alpha=0.7, clip_on=False)
      # Remove tick marks and borders
      ax.tick_params(axis="both", length=0, pad=5)
      for spine in ax.spines.values():
        spine.set_visible(False)
    # Add shared vertical colorbar
    cax = fig.add_axes([0.90, 0.06, 0.022, 0.79])
    cbar = fig.colorbar(im, cax=cax, orientation="vertical")
    cbar.set_label("Mean Threshold Decrease (percentage points)", fontsize=11, labelpad=10)
    cbar.ax.tick_params(labelsize=10)
    # Save figure
    plt.savefig(f"{FILE_PATH}figures/{role}_league_aggression.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close()
