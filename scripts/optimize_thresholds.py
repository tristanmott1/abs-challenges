import os

import numpy as np
from matplotlib import pyplot as plt
from numba import njit
from tqdm.auto import tqdm

from config import (
  BATTERS, CATCHERS, FILE_PATH,
  ABS_CHALLENGES as abs_challenges, MAX_INNINGS as max_innings,
  MAX_SCORE_MARGIN as max_score_margin,
)


# Returns the next game state after a completed PA
@njit
def get_new_state(inning, is_top, score_margin, next_state24, runs_scored, challenges, max_innings, max_score_margin, is_playoffs, is_home):
  # Update score margin
  is_offense = (is_top == 0) if is_home else (is_top == 1)
  new_score_margin = score_margin + runs_scored if is_offense else score_margin - runs_scored
  home_margin = new_score_margin if is_home else -new_score_margin
  # Check if the score margin bound was exceeded
  if new_score_margin < -max_score_margin:
    return 0.0, -1, -1, -1, -1, -1
  if new_score_margin > max_score_margin:
    return 1.0, -1, -1, -1, -1, -1
  # Check for a walk-off
  if is_top == 0 and inning >= 9 and home_margin > 0:
    return (1.0 if is_home else 0.0), -1, -1, -1, -1, -1
  # Check if the inning is still going
  if next_state24 < 24:
    return -1.0, inning, is_top, new_score_margin, next_state24, challenges
  # Check if the top half ended
  if is_top == 1:
    if inning >= 9 and home_margin > 0:
      return (1.0 if is_home else 0.0), -1, -1, -1, -1, -1
    start_state24 = 2 if inning >= 10 and not is_playoffs else 0
    return -1.0, inning, 0, new_score_margin, start_state24, challenges
  # Check if the bottom half ended
  if inning >= 9 and home_margin < 0:
    return (0.0 if is_home else 1.0), -1, -1, -1, -1, -1
  if inning == max_innings:
    return 0.5, -1, -1, -1, -1, -1
  start_state24 = 2 if inning + 1 >= 10 and not is_playoffs else 0
  # Restore one challenge if exhausted at the start of an extra inning
  if inning + 1 >= 10 and challenges == 0:
    challenges = 1
  return -1.0, inning + 1, 1, new_score_margin, start_state24, challenges


# Calculate expected win probability after a PA-ending outcome
@njit
def get_pa_win_prob(next_pa_values, base_runner_transitions, inning, is_top, score_margin, state24, pa_outcome, challenges, max_innings, max_score_margin, is_playoffs, is_home):
  win_prob = 0.0
  init_outs = state24 // 8
  init_runners = (state24 // 4) % 2 + (state24 // 2) % 2 + state24 % 2
  # Iterate through possible next base-out states
  for next_state24 in range(28):
    prob = base_runner_transitions[state24, pa_outcome, next_state24]
    if prob == 0:
      continue
    # Infer runs scored from the base-out transition
    if next_state24 >= 24:
      runs_scored = next_state24 - 24
    else:
      next_outs = next_state24 // 8
      next_runners = (next_state24 // 4) % 2 + (next_state24 // 2) % 2 + next_state24 % 2
      runs_scored = init_runners + 1 - next_runners - (next_outs - init_outs)
    # Update the state and obtain future win probability
    terminal_value, next_inning, next_is_top, next_margin, next_state, next_challenges = get_new_state(
        inning, is_top, score_margin, next_state24, runs_scored, challenges,
        max_innings, max_score_margin, is_playoffs, is_home)
    if terminal_value >= 0:
      value = terminal_value
    else:
      value = next_pa_values[next_inning - 1, next_is_top, next_margin + max_score_margin,
                             next_state, next_challenges]
    win_prob += prob * value
  return win_prob


# Solve win probabilities and optimal thresholds for one half-inning
@njit
def solve_half_inning(win_values, next_pa_values, policy, catcher_player_transitions, batter_player_transitions,
                      catcher_probs, batter_probs, base_runner_transitions, max_innings, max_score_margin,
                      is_playoffs, is_home, inning, is_top):
  n_strategies = catcher_player_transitions.shape[1] - 1
  is_offense = (is_top == 0) if is_home else (is_top == 1)
  # Select the appropriate player transitions and sampling probabilities
  if is_offense:
    player_transitions = batter_player_transitions
    player_probs = batter_probs
  else:
    player_transitions = catcher_player_transitions
    player_probs = catcher_probs
  # Solve score margins in the direction opposite to scoring
  for margin_index in range(2 * max_score_margin + 1):
    score_margin = max_score_margin - margin_index if is_offense else margin_index - max_score_margin
    score_index = score_margin + max_score_margin
    # If home leads in the bottom of the ninth or later, the game is already over
    if is_top == 0 and inning >= 9 and (score_margin if is_home else -score_margin) > 0:
      value = 1.0 if is_home else 0.0
      win_values[inning - 1, 0, score_index] = value
      next_pa_values[inning - 1, 0, score_index] = value
      policy[inning - 1, 0, score_index] = 0
      continue
    # Solve fewer challenges first
    for challenges in range(win_values.shape[5]):
      # Solve more outs first, then more occupied bases
      for outs in range(2, -1, -1):
        for n_runners in range(3, -1, -1):
          for bases in range(7, -1, -1):
            if bases // 4 + (bases // 2) % 2 + bases % 2 != n_runners:
              continue
            state24 = outs * 8 + bases
            # Precompute PA-ending outcome values
            pa_values = np.empty(7, dtype=np.float64)
            for pa_outcome in range(7):
              pa_values[pa_outcome] = get_pa_win_prob(
                  next_pa_values, base_runner_transitions, inning, is_top, score_margin,
                  state24, pa_outcome, challenges, max_innings, max_score_margin, is_playoffs, is_home)
            # Precompute PA-ending value of an unsuccessful challenge
            lost_pa_value = 0.0
            if challenges > 0:
              lost_pa_outcome = 1 if is_offense else 0
              lost_pa_value = get_pa_win_prob(
                  next_pa_values, base_runner_transitions, inning, is_top, score_margin,
                  state24, lost_pa_outcome, challenges - 1, max_innings, max_score_margin, is_playoffs, is_home)
            # Solve every possible active player
            for player in range(len(player_probs)):
              pitch_transitions = player_transitions[player]
              # Solve higher counts first
              for count in range(11, -1, -1):
                balls = count // 3
                strikes = count % 3
                best_value = -1.0
                best_action = 0
                min_action = 0 if challenges == 0 else 1
                max_action = 0 if challenges == 0 else n_strategies
                # Evaluate each available threshold strategy
                for action in range(min_action, max_action + 1):
                  action_value = 0.0
                  for outcome in range(11):
                    prob = pitch_transitions[action, count, outcome]
                    if prob == 0:
                      continue
                    lost_challenge = outcome == 0
                    next_challenges = challenges - 1 if lost_challenge else challenges
                    # Determine whether the outcome is a ball or strike
                    if lost_challenge:
                      is_ball = not is_offense
                      is_strike = is_offense
                    else:
                      is_ball = outcome == 1
                      is_strike = outcome == 3 or outcome == 4
                    # Handle balls
                    if is_ball:
                      if balls == 3:
                        future_value = lost_pa_value if lost_challenge else pa_values[0]
                      else:
                        future_value = win_values[inning - 1, is_top, score_index, state24,
                                                  count + 3, next_challenges, player]
                    # Handle strikes
                    elif is_strike:
                      if strikes == 2:
                        future_value = lost_pa_value if lost_challenge else pa_values[1]
                      else:
                        future_value = win_values[inning - 1, is_top, score_index, state24,
                                                  count + 1, next_challenges, player]
                    # Handle foul balls
                    elif outcome == 5:
                      next_count = count if strikes == 2 else count + 1
                      future_value = win_values[inning - 1, is_top, score_index, state24,
                                                next_count, challenges, player]
                    # Handle hit by pitch
                    elif outcome == 2:
                      future_value = pa_values[0]
                    # Handle balls hit into play
                    else:
                      future_value = pa_values[outcome - 4]
                    action_value += prob * future_value
                  # Keep the most conservative strategy in an exact tie
                  if action_value > best_value:
                    best_value = action_value
                    best_action = action
                # Store optimal win probability and threshold index
                win_values[inning - 1, is_top, score_index, state24, count, challenges, player] = best_value
                policy[inning - 1, is_top, score_index, state24, count, challenges, player] = best_action
            # Average over players for the next plate appearance
            expected = 0.0
            for player in range(len(player_probs)):
              expected += player_probs[player] * win_values[inning - 1, is_top, score_index,
                                                           state24, 0, challenges, player]
            next_pa_values[inning - 1, is_top, score_index, state24, challenges] = expected


# Construct custom transitions for each player
def build_player_transitions(transitions, vision_grid, prior_grid, players):
  players = np.asarray(players, dtype=np.float64)
  if players.ndim != 2 or players.shape[1] != 3 or len(players) == 0:
    raise ValueError("Players must contain (vision, prior, probability) triples")
  if not np.isfinite(players).all() or np.any(players[:, 2] < 0) or not np.isclose(players[:, 2].sum(), 1):
    raise ValueError("Player probabilities must be nonnegative and sum to one")
  if transitions.shape[:2] != (len(vision_grid), len(prior_grid)):
    raise ValueError("Transition dimensions do not match vision and prior grids")
  if np.any((players[:, 0] < min(vision_grid)) | (players[:, 0] > max(vision_grid))):
    raise ValueError("Player vision is outside the precomputed range")
  if np.any((players[:, 1] < min(prior_grid)) | (players[:, 1] > max(prior_grid))):
    raise ValueError("Player prior is outside the precomputed range")
  # Interpolate vision and prior dimensions
  result = np.empty((len(players),) + transitions.shape[2:])
  for i, (vision, prior, probability) in enumerate(players):
    vi = (vision - vision_grid[0]) / (vision_grid[-1] - vision_grid[0]) * (len(vision_grid) - 1)
    pi = (prior - prior_grid[0]) / (prior_grid[-1] - prior_grid[0]) * (len(prior_grid) - 1)
    v0 = int(np.clip(np.floor(vi), 0, len(vision_grid) - 2))
    p0 = int(np.clip(np.floor(pi), 0, len(prior_grid) - 2))
    wv = vi - v0
    wp = pi - p0
    result[i] = (
      (1 - wv) * (1 - wp) * transitions[v0, p0] +
      (1 - wv) * wp * transitions[v0, p0 + 1] +
      wv * (1 - wp) * transitions[v0 + 1, p0] +
      wv * wp * transitions[v0 + 1, p0 + 1])
  return np.ascontiguousarray(result), np.ascontiguousarray(players[:, 2])


# Optimize challenge thresholds for all four game configurations
def optimize_thresholds(catcher_player_transitions, batter_player_transitions, catcher_probs, batter_probs,
                        base_runner_transitions, max_innings=12, max_score_margin=12, abs_challenges=2):
  if catcher_player_transitions.shape[1:] != batter_player_transitions.shape[1:]:
    raise ValueError("Batter and catcher transition dimensions must agree")
  if catcher_player_transitions.shape[2:] != (12, 11):
    raise ValueError("Invalid pitch transition dimensions")
  if base_runner_transitions.shape != (24, 7, 28):
    raise ValueError("Invalid base-running transition dimensions")
  if max_innings < 9 or max_score_margin < 1 or abs_challenges < 0:
    raise ValueError("Invalid game parameters")
  # Ensure Numba receives consistent arrays
  catcher_player_transitions = np.ascontiguousarray(catcher_player_transitions, dtype=np.float64)
  batter_player_transitions = np.ascontiguousarray(batter_player_transitions, dtype=np.float64)
  base_runner_transitions = np.ascontiguousarray(base_runner_transitions, dtype=np.float64)
  catcher_probs = np.ascontiguousarray(catcher_probs, dtype=np.float64)
  batter_probs = np.ascontiguousarray(batter_probs, dtype=np.float64)
  # Define state dimensions (inning, is_top, margin, state24, count, challenges, player)
  challenge_capacity = max(abs_challenges, 1) if max_innings >= 10 else abs_challenges
  n_players = max(len(batter_probs), len(catcher_probs))
  state_shape = (max_innings, 2, 2 * max_score_margin + 1, 24, 12, challenge_capacity + 1, n_players)
  # Solve all four game configurations
  results = {}
  for is_playoffs in [False, True]:
    season = "playoffs" if is_playoffs else "regular"
    for is_home in [True, False]:
      side = "home" if is_home else "away"
      win_values = np.zeros(state_shape, dtype=np.float64)
      next_pa_values = np.zeros((max_innings, 2, 2 * max_score_margin + 1, 24, challenge_capacity + 1))
      policy = np.zeros(state_shape, dtype=np.uint8)
      # Solve backward by inning and half-inning
      for inning in tqdm(range(max_innings, 0, -1), desc=f"Solving {season} {side}"):
        for is_top in [0, 1]:
          solve_half_inning(win_values, next_pa_values, policy, catcher_player_transitions,
                            batter_player_transitions, catcher_probs, batter_probs,
                            base_runner_transitions, max_innings, max_score_margin,
                            is_playoffs, is_home, inning, is_top)
      # Report initial win probability
      initial_win_prob = next_pa_values[0, 1, max_score_margin, 0, abs_challenges]
      print(f"Initial {season} {side} win probability: {initial_win_prob:.6f}")
      # Save only actual-player states for each role
      batter_top = 0 if is_home else 1
      catcher_top = 1 - batter_top
      results[f"{season}_{side}_batter_policy"] = policy[:, batter_top, :, :, :, :, :len(batter_probs)].copy()
      results[f"{season}_{side}_catcher_policy"] = policy[:, catcher_top, :, :, :, :, :len(catcher_probs)].copy()
      results[f"{season}_{side}_batter_win_probs"] = win_values[:, batter_top, :, :, :, :, :len(batter_probs)].copy()
      results[f"{season}_{side}_catcher_win_probs"] = win_values[:, catcher_top, :, :, :, :, :len(catcher_probs)].copy()
  return results


# Define inning suffix
def inning_suffix(inning):
  return "th" if 10 <= inning % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(inning % 10, "th")


if __name__ == "__main__":
  os.makedirs(f"{FILE_PATH}data", exist_ok=True)
  os.makedirs(f"{FILE_PATH}figures", exist_ok=True)

  # Load precomputed transition arrays
  with np.load(f"{FILE_PATH}data/catcher_transitions.npz") as data:
    catcher_transitions = data["transitions"]
    catcher_visions = data["vision_errors"]
    catcher_priors = data["prior_weights"]
    thresholds = data["thresholds"]
  with np.load(f"{FILE_PATH}data/batter_transitions.npz") as data:
    batter_transitions = data["transitions"]
    batter_visions = data["vision_errors"]
    batter_priors = data["prior_weights"]
    assert np.array_equal(thresholds, data["thresholds"])
  with np.load(f"{FILE_PATH}data/base_runner_transitions.npz") as data:
    base_runner_transitions = data["transitions"]
  # Construct custom player transitions
  catcher_player_transitions, catcher_probs = build_player_transitions(
      catcher_transitions, catcher_visions, catcher_priors, CATCHERS)
  batter_player_transitions, batter_probs = build_player_transitions(
      batter_transitions, batter_visions, batter_priors, BATTERS)
  # Optimize thresholds for all game configurations
  optimal_results = optimize_thresholds(
      catcher_player_transitions, batter_player_transitions, catcher_probs, batter_probs,
      base_runner_transitions, max_innings, max_score_margin, abs_challenges)
  # Save optimal policies, win probabilities, and metadata
  np.savez_compressed(f"{FILE_PATH}data/optimal_thresholds.npz",
                      **optimal_results,
                      batter_players=np.array(BATTERS),
                      catcher_players=np.array(CATCHERS),
                      batter_visions=batter_visions,
                      catcher_visions=catcher_visions,
                      batter_priors=batter_priors,
                      catcher_priors=catcher_priors,
                      thresholds=thresholds,
                      max_innings=max_innings,
                      max_score_margin=max_score_margin,
                      abs_challenges=abs_challenges)

  # Load saved optimal policies
  with np.load(f"{FILE_PATH}data/optimal_thresholds.npz") as data:
    thresholds = data["thresholds"]
    max_score_margin = int(data["max_score_margin"])
    policies = {
      team_side: {role: data[f"regular_{team_side}_{role}_policy"] for role in ["batter", "catcher"]}
      for team_side in ["home", "away"]
    }
    players = {role: data[f"{role}_players"][0] for role in ["batter", "catcher"]}
  # Define row and column labels
  base_labels = ["Bases Empty", "1st", "2nd", "1st & 2nd", "3rd", "1st & 3rd", "2nd & 3rd", "Bases Loaded"]
  count_labels = [f"{balls}-{strikes}" for balls in range(4) for strikes in range(3)]
  # Define consistent strategy colors
  cmap = plt.get_cmap("bwr")
  strategy_colors = [cmap(i / (len(thresholds) - 1)) for i in range(len(thresholds))]
  # Create output folders
  for team_side in ["home", "away"]:
    os.makedirs(f"{FILE_PATH}figures/thresholds/{team_side}", exist_ok=True)
  # Plot optimal threshold tables
  for team_side in ["home", "away"]:
    for inning in tqdm(range(1, 11)):
      suffix = inning_suffix(inning)
      for role in ["batter", "catcher"]:
        policy = policies[team_side][role]
        vision, prior = players[role][:2]
        half = ("Bot" if team_side == "home" else "Top") if role == "batter" else ("Top" if team_side == "home" else "Bot")
        fig, axes = plt.subplots(2, 3, figsize=(26, 9.5))
        fig.subplots_adjust(top=0.87, bottom=0.04, left=0.025, right=0.975, hspace=0.18, wspace=0.08)
        title_x = (fig.subplotpars.left + fig.subplotpars.right) / 2
        fig.suptitle(f"{role.title()} Thresholds for {half} {inning}{suffix}", fontsize=17, x=title_x, y=0.98)
        fig.text(title_x, 0.935, f'{vision:.1f}" Vision, {prior:.1f} Prior Weighting', ha="center", va="center", fontsize=14)
        for row, challenges in enumerate([2, 1]):
          for col, outs in enumerate([0, 1, 2]):
            ax = axes[row, col]
            # Extract optimal strategy indices for all baserunner and count states
            grid = np.array([[policy[inning - 1, max_score_margin, 8 * outs + bases, count, challenges, 0] for count in range(12)] for bases in range(8)], dtype=int)
            # Construct cell text and colors including baserunner labels
            cell_text = [[base_labels[b]] + ["None" if action == 0 else f"{100 * thresholds[action]:.0f}%" for action in grid[b]] for b in range(8)]
            cell_colors = [["white"] + [strategy_colors[action] for action in grid[b]] for b in range(8)]
            # Create table
            ax.axis("off")
            ax.set_title(f"{challenges} Challenge{'s' if challenges != 1 else ''}, {outs} Out{'s' if outs != 1 else ''}", fontsize=14, pad=8)
            table = ax.table(cellText=cell_text, colLabels=[""] + count_labels, cellColours=cell_colors, cellLoc="center", colWidths=[0.20] + [0.80 / 12] * 12, bbox=[0, 0, 1, 1])
            # Format table
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            for (table_row, table_col), cell in table.get_celld().items():
              cell.set_edgecolor("black")
              cell.set_linewidth(0.7)
              cell.get_text().set_weight("bold")
              if table_row == 0 or table_col == 0:
                cell.set_facecolor("white")
                cell.get_text().set_color("black")
              else:
                r, g, b, a = cell.get_facecolor()
                brightness = 0.299 * r + 0.587 * g + 0.114 * b
                cell.get_text().set_color("white" if brightness < 0.55 else "black")
            # Remove empty upper-left cell border
            table[(0, 0)].visible_edges = ""
        # Save figure
        plt.savefig(f"{FILE_PATH}figures/thresholds/{team_side}/{role}_thresholds_{inning:02d}.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()
  print("Saved threshold figures for innings 01-10, both roles, and both home/away sides.")
