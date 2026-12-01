import os
import unicodedata

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle

from config import BALL_RADIUS, FILE_PATH, SEED, ZONE_HALF_WIDTH


# Calculate optimal predictive intervals
def get_optimal_intervals(player_df, n_simulations=10000, confidence=0.90):
  probs = player_df["prob_current_optimal"].to_numpy()
  successes = player_df["possible_success"].to_numpy(dtype=bool)
  wpa = player_df["challenge_wpa"].to_numpy()
  n_opportunities = len(player_df)
  n_good = successes.sum()
  n_bad = (~successes).sum()
  rng = np.random.default_rng(SEED)
  simulations = np.full((n_simulations, 5), np.nan)
  # Simulate in batches to limit memory usage
  for start in range(0, n_simulations, 100):
    end = min(start + 100, n_simulations)
    challenges = rng.random((end - start, n_opportunities)) < probs
    n_challenges = challenges.sum(axis=1)
    n_overturns = challenges[:, successes].sum(axis=1)
    n_confirmed = n_challenges - n_overturns
    simulations[start:end, 0] = n_challenges / n_opportunities
    simulations[start:end, 1] = np.divide(n_overturns, n_challenges, out=np.full(end - start, np.nan), where=n_challenges > 0)
    simulations[start:end, 2] = n_overturns / n_good if n_good > 0 else np.nan
    simulations[start:end, 3] = n_confirmed / n_bad if n_bad > 0 else np.nan
    simulations[start:end, 4] = challenges @ wpa
  # Calculate central predictive intervals
  tail = 100 * (1 - confidence) / 2
  return np.nanpercentile(simulations, [tail, 100 - tail], axis=0).T


# Format percentage intervals
def format_rate_interval(interval):
  return f"{100 * interval[0]:.1f}–{100 * interval[1]:.1f}%"


# Plots balls to a particular player
def plot_player(player_name, player_position, max_alpha=0.5, savefig=False):
  # Limit to the specified player
  player_df = evaluation_df[(evaluation_df["player_name"] == player_name) & (evaluation_df["challenge_pos"] == player_position)].copy()
  # Get wins added
  wp_added = player_df["actual_wpa"].sum()
  # Get parameters
  if player_position == "batter":
    row = batter_params[batter_params["player_name"] == player_name].iloc[0]
  elif player_position == "catcher":
    row = catcher_params[catcher_params["player_name"] == player_name].iloc[0]
  vision_mu, vision_sd, vision_percentile = row["vision_mu"], row["vision_sigma"], int(np.round(row["vision_percentile"]))
  aggression_mu, aggression_sd, aggression_percentile = row["aggression_mu"], row["aggression_sigma"], int(np.round(row["aggression_percentile"]))
  # Calculate WPA relative to average in percentage points
  player_df["relative_wpa"] = 100 * (player_df["actual_wpa"] - player_df["expected_wpa_average_learned"])
  league_relative_wpa = 100 * (evaluation_df["actual_wpa"] - evaluation_df["expected_wpa_average_learned"])
  vmax = np.percentile(np.abs(league_relative_wpa[league_relative_wpa != 0]), 99)
  norm = Normalize(vmin=-vmax, vmax=vmax, clip=True)
  cmap = LinearSegmentedColormap.from_list("faded_bwr", [(1 - max_alpha, 1 - max_alpha, 1), (1, 1, 1), (1, 1 - max_alpha, 1 - max_alpha)])
  # Separate pitches by potential challenge outcome
  good_df = player_df[player_df["possible_success"]].copy()
  bad_df = player_df[~player_df["possible_success"]].copy()
  # Get actual challenge statistics
  challenge_rate = player_df["is_challenge"].mean()
  n_challenges = player_df["is_challenge"].sum()
  n_overturns = good_df["is_challenge"].sum()
  overturn_rate = n_overturns / n_challenges if n_challenges > 0 else np.nan
  overturns_taken = good_df["is_challenge"].mean()
  incorrect_challenge_rate = bad_df["is_challenge"].mean()
  # Get optimal predictive intervals
  challenge_interval, overturn_interval, taken_interval, incorrect_interval, wins_interval = get_optimal_intervals(player_df)
  # Define consistent plot boundaries
  ball_radius = BALL_RADIUS
  border = 0.75
  x_min = sz_left - border
  x_max = sz_right + border
  z_min = sz_bot - border
  z_max = sz_top + border
  # Create figure
  fig, axes = plt.subplots(1, 2, figsize=(12, 10), sharex=True, sharey=True)
  fig.subplots_adjust(top=0.785, bottom=0.14, left=0.08, right=0.95, wspace=0.10)
  # Add overall title and player statistics
  title_x = (fig.subplotpars.left + fig.subplotpars.right) / 2
  fig.suptitle(f"{player_name} ({player_position.title()})", fontsize=22, fontweight="bold", x=title_x, y=0.97)
  fig.text(title_x, 0.92, f"Vision: {vision_mu:.2f}\" ± {vision_sd:.2f}\" ({vision_percentile} Percentile)", ha="center", fontsize=12)
  fig.text(title_x, 0.895, f"Aggression: {aggression_mu:+.1f} ± {aggression_sd:.1f} pp ({aggression_percentile} Percentile)", ha="center", fontsize=12)
  fig.text(title_x, 0.870, f"Challenge Rate: {100 * challenge_rate:.1f}% Actual | {format_rate_interval(challenge_interval)} Optimal", ha="center", fontsize=12)
  fig.text(title_x, 0.845, f"Overturn Rate: {100 * overturn_rate:.1f}% Actual | {format_rate_interval(overturn_interval)} Optimal", ha="center", fontsize=12)
  fig.text(title_x, 0.820, f"Wins Added: {wp_added:.2f} Actual | {wins_interval[0]:.2f}–{wins_interval[1]:.2f} Optimal", ha="center", fontsize=12)
  # Plot overturnable and confirmable pitches separately
  plot_configs = [
    (good_df, "Would Be Overturned", "Overturns Taken", overturns_taken, taken_interval),
    (bad_df, "Would Be Confirmed", "Incorrect Challenge Rate", incorrect_challenge_rate, incorrect_interval)
  ]
  for ax, (pitch_df, title, rate_label, actual_rate, optimal_interval) in zip(axes, plot_configs):
    # Add subplot title and challenge rates
    ax.set_title(title, fontsize=16, fontweight="bold", pad=42)
    ax.text(0.5, 1.065, rate_label, transform=ax.transAxes, ha="center", va="bottom", fontsize=11)
    ax.text(0.5, 1.025, f"{100 * actual_rate:.1f}% Actual | {format_rate_interval(optimal_interval)} Optimal", transform=ax.transAxes, ha="center", va="bottom", fontsize=11)
    # Plot strike zone
    ax.plot([sz_left, sz_left, sz_right, sz_right, sz_left], [sz_bot, sz_top, sz_top, sz_bot, sz_bot], color="black", alpha=0.5, linewidth=1.5, zorder=3)
    # Sort pitches so the most consequential pitches appear on top
    pitch_df = pitch_df.sort_values("relative_wpa", key=np.abs).reset_index(drop=True)
    # Calculate pitch colors and opacities
    values = pitch_df["relative_wpa"].to_numpy()
    alphas = max_alpha * np.clip(np.abs(values) / vmax, 0, 1)
    colors = np.zeros((len(pitch_df), 4))
    colors[:, 0] = values > 0
    colors[:, 2] = values < 0
    colors[:, 3] = alphas
    # Draw baseballs to scale
    balls = [Circle((x, z), radius=ball_radius) for x, z in zip(pitch_df["plate_x"], pitch_df["plate_z"])]
    collection = PatchCollection(balls, facecolors=colors, edgecolors="none", zorder=2)
    ax.add_collection(collection)
    # Format axes
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(z_min, z_max)
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.set_xlabel("Plate X", fontsize=11)
    ax.tick_params(axis="both", labelsize=10)
  axes[0].set_ylabel("Plate Z", fontsize=11)
  # Add shared colorbar
  cax = fig.add_axes([title_x - 0.30, 0.095, 0.60, 0.022])
  cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", extend="both")
  cbar.set_label("Win Probability Added Relative to Average (percentage points)", fontsize=11, labelpad=7)
  cbar.ax.tick_params(labelsize=10)
  # Save
  if savefig:
    plt.savefig(f"{FILE_PATH}figures/players/{player_position}_{player_name.lower().replace(' ', '_')}.png", dpi=300)
  # Display
  plt.show()
  plt.close()


if __name__ == "__main__":
  os.makedirs(f"{FILE_PATH}figures/players", exist_ok=True)

  # Read in the player parameters
  batter_params = pd.read_csv(f"{FILE_PATH}distributions/batter_parameters.csv")
  catcher_params = pd.read_csv(f"{FILE_PATH}distributions/catcher_parameters.csv")
  batter_leaderboard = pd.read_csv(f"{FILE_PATH}results/batter_stats.csv")
  catcher_leaderboard = pd.read_csv(f"{FILE_PATH}results/catcher_stats.csv")
  # Read in the full challenge evaluation dataframe
  evaluation_df = pd.read_csv(f"{FILE_PATH}data/challenge_evaluation.csv")
  # Read in clean pbp
  pbp_clean = pd.read_csv(f"{FILE_PATH}data/pbp_clean.csv")
  # Add zone locations to evaluation
  evaluation_df = evaluation_df.merge(pbp_clean[["pitch_index", "sz_top", "sz_bot", "plate_x", "plate_z"]], on="pitch_index", how="left")
  # Normalize the plate z
  evaluation_df["sz_center"] = (evaluation_df["sz_top"] + evaluation_df["sz_bot"]) / 2
  evaluation_df["zone_height"] = evaluation_df["sz_top"] - evaluation_df["sz_bot"]
  evaluation_df["zone_factor"] = evaluation_df["zone_height"].mean() / evaluation_df["zone_height"]
  evaluation_df["plate_z"] = (evaluation_df["plate_z"] - evaluation_df["sz_center"]) * evaluation_df["zone_factor"] + evaluation_df["sz_center"].mean()
  evaluation_df["plate_x"] *= -1
  sz_left = -ZONE_HALF_WIDTH
  sz_right = ZONE_HALF_WIDTH
  sz_top = evaluation_df["sz_top"].mean()
  sz_bot = evaluation_df["sz_bot"].mean()
  evaluation_df.drop(columns=["zone_height", "zone_factor", "sz_center", "sz_bot", "sz_top"], inplace=True)
  # Remove special characters from player names
  for df in [batter_params, catcher_params, batter_leaderboard, catcher_leaderboard, evaluation_df]:
    df["player_name"] = df["player_name"].apply(
      lambda x: unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode("ascii").replace(".", "").replace("-", "") if pd.notna(x) else x)
    df["player_name"] = df["player_name"].str.replace(r"[^a-zA-Z0-9 ]", "", regex=True).str.strip()

  player_name = "Bryce Harper"
  player_position = "batter"
  plot_player(player_name, player_position, max_alpha=0.75, savefig=True)

  player_name = "Willson Contreras"
  player_position = "batter"
  plot_player(player_name, player_position, max_alpha=0.75, savefig=True)

  player_name = "Mike Trout"
  player_position = "batter"
  plot_player(player_name, player_position, max_alpha=0.75, savefig=True)

  player_name = "Jose Altuve"
  player_position = "batter"
  plot_player(player_name, player_position, max_alpha=0.75, savefig=True)

  player_name = "Hunter Goodman"
  player_position = "catcher"
  plot_player(player_name, player_position, max_alpha=0.50, savefig=True)

  player_name = "J T Realmuto"
  player_position = "catcher"
  plot_player(player_name, player_position, max_alpha=0.50, savefig=True)

  player_name = "Edgar Quero"
  player_position = "catcher"
  plot_player(player_name, player_position, max_alpha=0.50, savefig=True)

  player_name = "William Contreras"
  player_position = "catcher"
  plot_player(player_name, player_position, max_alpha=0.50, savefig=True)
