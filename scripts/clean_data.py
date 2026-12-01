import os
import warnings

import numpy as np
import pandas as pd
from pybaseball import playerid_reverse_lookup, statcast

from config import FILE_PATH, STATCAST_END_DATE, STATCAST_START_DATE


# Checks if a count transition is valid
def is_valid_count(init_count, next_count):
  if init_count not in range(12):
    return False
  if next_count not in range(13):
    return False
  if next_count == 12:
    return True
  init_balls = init_count // 3
  init_strikes = init_count % 3
  next_balls = next_count // 3
  next_strikes = next_count % 3
  if init_count == next_count:
    return init_strikes == 2
  if init_strikes == next_strikes:
    return init_balls + 1 == next_balls
  elif init_balls == next_balls:
    return init_strikes + 1 == next_strikes
  else:
    return False


# Check if state24 transition is valid
def is_valid_state24(init_state24, next_state24):
  if init_state24 not in range(24):
    return False
  if next_state24 not in range(28):
    return False
  init_outs = init_state24 // 8
  init_on_3b = (init_state24 // 4) % 2
  init_on_2b = (init_state24 // 2) % 2
  init_on_1b = init_state24 % 2
  init_runners = init_on_3b + init_on_2b + init_on_1b
  if next_state24 >= 24:
    return init_runners + 1 >= 3 - init_outs + next_state24 - 24
  next_outs = next_state24 // 8
  next_on_3b = (next_state24 // 4) % 2
  next_on_2b = (next_state24 // 2) % 2
  next_on_1b = next_state24 % 2
  next_runners = next_on_3b + next_on_2b + next_on_1b
  if next_outs < init_outs:
    return False
  if next_runners + next_outs - init_outs > init_runners + 1:
    return False
  if init_state24 % 8 == 4 and next_state24 % 8 == 3:
    return False
  return True


if __name__ == "__main__":
  os.makedirs(f"{FILE_PATH}data", exist_ok=True)

  warnings.filterwarnings("ignore", category=FutureWarning, module="pybaseball.*")
  warnings.filterwarnings("ignore", message="datetime.datetime.utcnow\\(\\) is deprecated",
                          category=DeprecationWarning)

  # Raw 2026 play-by-play
  pbp_raw = statcast(start_dt=STATCAST_START_DATE, end_dt=STATCAST_END_DATE)

  # Read in the challenge data
  all_challenge_df = []
  for pos in ["batter", "catcher", "pitcher"]:
    for challenge_type in ["confirmed", "overturned"]:
      df = pd.read_csv(f"{FILE_PATH}data/{pos}_{challenge_type}.csv")
      df = df[["game_pk", "inning", "inning_topbot", "at_bat_number", "pitch_number",
               "batter", "pitcher", "fielder_2"]].reset_index()
      df["is_challenge"] = True
      df["challenge_success"] = (challenge_type == "overturned")
      df["challenge_pos"] = pos
      if pos == "batter":
        df["challenge_player"] = df["batter"]
      elif pos == "catcher":
        df["challenge_player"] = df["fielder_2"]
      else:
        df["challenge_player"] = df["pitcher"]
      df.drop(["batter", "pitcher", "fielder_2"], axis=1, inplace=True)
      all_challenge_df.append(df)
  challenge_df = pd.concat(all_challenge_df).reset_index(drop=True)
  # Merge onto the main play by play
  pbp_raw = pbp_raw.merge(challenge_df, on=["game_pk", "inning", "inning_topbot", "at_bat_number", "pitch_number"], how="left")
  pbp_raw["is_challenge"] = pbp_raw["is_challenge"].astype("boolean").fillna(False)
  pbp_raw["challenge_success"] = pbp_raw["challenge_success"].astype("boolean").fillna(False)
  pbp_raw["challenge_pos"] = pbp_raw["challenge_pos"].fillna("Invalid")
  pbp_raw["challenge_player"] = pbp_raw["challenge_player"].fillna(0).astype(int)

  # Reduce columns and sort
  cols = ["game_date", "game_pk", "home_team", "away_team", "game_type", "at_bat_number", "inning", "inning_topbot",
          "outs_when_up", "on_3b", "on_2b", "on_1b", "batter", "pitcher", "stand", "p_throws",
          "sz_top", "sz_bot", "pitch_number", "balls", "strikes", "plate_x", "plate_z",
          "pitch_name", "events", "description", "bat_score", "post_bat_score", "home_score", "away_score",
          "is_challenge", "challenge_success", "challenge_pos", "challenge_player", "fielder_2"]
  pbp_clean = pbp_raw[cols].sort_values(["game_date", "game_pk", "inning", "inning_topbot", "at_bat_number", "pitch_number"],
                                        ascending=[True, True, True, False, True, True]).reset_index(drop=True)
  # Rename and clean up columns
  pbp_clean.rename(columns={"inning_topbot":"is_top", "outs_when_up":"outs",
                            "stand":"bat_hand_r", "p_throws":"pit_hand_r", "fielder_2":"catcher"}, inplace=True)
  pbp_clean["is_top"] = (pbp_clean["is_top"] == "Top").astype(int)
  for col in ["on_3b", "on_2b", "on_1b"]:
    pbp_clean[col] = (pbp_clean[col].notna()).astype(int)
  pbp_clean["bat_hand_r"] = pbp_clean["bat_hand_r"].map({"R":1, "L":0})
  pbp_clean["pit_hand_r"] = pbp_clean["pit_hand_r"].map({"R":1, "L":0})
  # Add runs scored and score margin
  pbp_clean["runs_scored"] = pbp_clean["post_bat_score"] - pbp_clean["bat_score"]
  pbp_clean.drop(columns=["bat_score", "post_bat_score"], inplace=True)
  pbp_clean["score_margin"] = pbp_clean["home_score"] - pbp_clean["away_score"]
  # Mark the first and last pitches of each PA
  pitches_df = pbp_clean.groupby(["game_pk", "inning", "is_top", "at_bat_number"])["pitch_number"].agg(["min", "max"]).reset_index()
  pbp_clean = pbp_clean.merge(pitches_df, on=["game_pk", "inning", "is_top", "at_bat_number"], how="left")
  pbp_clean["first_pitch"] = (pbp_clean["pitch_number"] == pbp_clean["min"])
  pbp_clean["last_pitch"] = (pbp_clean["pitch_number"] == pbp_clean["max"])
  pbp_clean.drop(columns=["min", "max"], inplace=True)
  # Mark the first and last PA of each inning
  pas_df = pbp_clean.groupby(["game_pk", "inning", "is_top"])["at_bat_number"].agg(["min", "max"]).reset_index()
  pbp_clean = pbp_clean.merge(pas_df, on=["game_pk", "inning", "is_top"], how="left")
  pbp_clean["first_pa"] = (pbp_clean["at_bat_number"] == pbp_clean["min"])
  pbp_clean["last_pa"] = (pbp_clean["at_bat_number"] == pbp_clean["max"])
  pbp_clean.drop(columns=["min", "max"], inplace=True)
  # Mark the last PA of each game
  games_df = pbp_clean.groupby(["game_pk"])["at_bat_number"].agg(["max"]).reset_index()
  pbp_clean = pbp_clean.merge(games_df, on=["game_pk"], how="left")
  pbp_clean["last_game_pa"] = (pbp_clean["at_bat_number"] == pbp_clean["max"])
  pbp_clean.drop(columns=["max"], inplace=True)
  # Add the number of challenges remaining
  pbp_clean["lost_challenge"] = (pbp_clean["is_challenge"] & ~pbp_clean["challenge_success"]).astype(int)
  pbp_clean["home_lost_challenge"] = (pbp_clean["lost_challenge"] & ((pbp_clean["challenge_pos"].isin(["catcher", "pitcher"]) & (pbp_clean["is_top"] == 1)) |
                                      (pbp_clean["challenge_pos"].isin(["batter"]) & (pbp_clean["is_top"] == 0))))
  pbp_clean["away_lost_challenge"] = (pbp_clean["lost_challenge"] & ((pbp_clean["challenge_pos"].isin(["catcher", "pitcher"]) & (pbp_clean["is_top"] == 0)) |
                                      (pbp_clean["challenge_pos"].isin(["batter"]) & (pbp_clean["is_top"] == 1))))
  # Initialize columns
  pbp_clean["home_challenges_remaining"] = 0
  pbp_clean["away_challenges_remaining"] = 0
  for game_pk, game in pbp_clean.groupby("game_pk", sort=False):
    home_remaining, away_remaining = 2, 2
    for inning, inning_df in game.groupby("inning", sort=False):
      # Restore a challenge at the start of each extra inning
      if inning >= 10:
        home_remaining = max(1, home_remaining)
        away_remaining = max(1, away_remaining)
      # Calculate challenges remaining before each pitch
      idx = inning_df.index
      home_losses = pbp_clean.loc[idx, "home_lost_challenge"]
      away_losses = pbp_clean.loc[idx, "away_lost_challenge"]
      pbp_clean.loc[idx, "home_challenges_remaining"] = (home_remaining - home_losses.cumsum() + home_losses)
      pbp_clean.loc[idx, "away_challenges_remaining"] = (away_remaining - away_losses.cumsum() + away_losses)
      # Update balances for the next inning
      home_remaining -= home_losses.sum()
      away_remaining -= away_losses.sum()
  # Add the initial state24 for each PA
  first_pitch_df = pbp_clean[pbp_clean["first_pitch"]].reset_index(drop=True)
  first_pitch_df["init_state24"] = first_pitch_df["outs"] * 8 + first_pitch_df["on_3b"] * 4 + first_pitch_df["on_2b"] * 2 + first_pitch_df["on_1b"]
  pbp_clean = pbp_clean.merge(first_pitch_df[["game_pk", "inning", "is_top", "at_bat_number", "init_state24"]],
                              on=["game_pk", "inning", "is_top", "at_bat_number"], how="left")
  # Add the final state24 before each PA ends
  last_pitch_df = pbp_clean[pbp_clean["last_pitch"]].reset_index(drop=True)
  last_pitch_df["final_state24"] = last_pitch_df["outs"] * 8 + last_pitch_df["on_3b"] * 4 + last_pitch_df["on_2b"] * 2 + last_pitch_df["on_1b"]
  pbp_clean = pbp_clean.merge(last_pitch_df[["game_pk", "inning", "is_top", "at_bat_number", "final_state24"]],
                              on=["game_pk", "inning", "is_top", "at_bat_number"], how="left")
  # Add runs scored in the PA
  runs_df = pbp_clean.groupby(["game_pk", "inning", "is_top", "at_bat_number"])["runs_scored"].sum().reset_index()
  runs_df.rename(columns={"runs_scored":"pa_runs_scored"}, inplace=True)
  pbp_clean = pbp_clean.merge(runs_df, on=["game_pk", "inning", "is_top", "at_bat_number"], how="left")
  # Add the next state24 (start of the next pa)
  pa_df = pbp_clean[pbp_clean["last_pitch"]].copy().reset_index(drop=True)
  all_init_state24 = pa_df["init_state24"].values
  next_state24 = 24 * np.ones_like(all_init_state24)
  next_state24[:-1] = all_init_state24[1:]
  pa_df["next_state24"] = next_state24
  pa_df.loc[pa_df["last_pa"], "next_state24"] = 24 + pa_df.loc[pa_df["last_pa"], "runs_scored"]
  pbp_clean = pbp_clean.merge(pa_df[["game_pk", "inning", "is_top", "at_bat_number", "next_state24"]],
                              on=["game_pk", "inning", "is_top", "at_bat_number"], how="left")
  # Add count states
  pbp_clean["count_state"] = pbp_clean["balls"] * 3 + pbp_clean["strikes"]
  all_count_states = pbp_clean["count_state"].values
  next_count_state = 12 * np.ones_like(all_count_states)
  next_count_state[:-1] = all_count_states[1:]
  pbp_clean["next_count_state"] = next_count_state
  pbp_clean.loc[pbp_clean["last_pitch"], "next_count_state"] = 12
  # Add pitch outcome
  pbp_clean["pitch_outcome"] = "none"
  pbp_clean.loc[pbp_clean["description"].isin(["ball", "blocked_ball", "pitchout"]), "pitch_outcome"] = "ball"
  pbp_clean.loc[pbp_clean["description"].isin(["hit_by_pitch"]), "pitch_outcome"] = "hit_by_pitch"
  pbp_clean.loc[pbp_clean["description"].isin(["called_strike"]), "pitch_outcome"] = "called_strike"
  pbp_clean.loc[pbp_clean["description"].isin(["swinging_strike", "swinging_strike_blocked",
                                               "foul_tip", "foul_bunt", "missed_bunt",
                                               "swinging_pitchout", "bunt_foul_tip"]), "pitch_outcome"] = "swinging_strike"
  pbp_clean.loc[pbp_clean["description"].isin(["foul"]), "pitch_outcome"] = "foul"
  pbp_clean.loc[pbp_clean["description"].isin(["hit_into_play"]), "pitch_outcome"] = "hit_into_play"
  # Add plate appearance outcome
  pbp_clean["pa_outcome"] = "none"
  pbp_clean.loc[pbp_clean["events"].isin(["walk"]), "pa_outcome"] = "walk"
  pbp_clean.loc[pbp_clean["events"].isin(["hit_by_pitch"]), "pa_outcome"] = "hit_by_pitch"
  pbp_clean.loc[pbp_clean["events"].isin(["strikeout", "strikeout_double_play"]), "pa_outcome"] = "strikeout"
  pbp_clean.loc[pbp_clean["events"].isin(["field_out", "sac_bunt", "force_out",
                                          "field_error", "sac_fly", "grounded_into_double_play",
                                          "fielders_choice_out", "fielders_choice",
                                          "sac_fly_double_play", "double_play",
                                          "triple_play"]), "pa_outcome"] = "no_hit"
  pbp_clean.loc[pbp_clean["events"].isin(["single"]), "pa_outcome"] = "single"
  pbp_clean.loc[pbp_clean["events"].isin(["double"]), "pa_outcome"] = "double"
  pbp_clean.loc[pbp_clean["events"].isin(["triple"]), "pa_outcome"] = "triple"
  pbp_clean.loc[pbp_clean["events"].isin(["home_run"]), "pa_outcome"] = "home_run"
  pa_df = pbp_clean[pbp_clean["last_pitch"]][["game_pk", "inning", "is_top", "at_bat_number", "pa_outcome"]].reset_index(drop=True)
  pbp_clean.drop(columns=["pa_outcome"], inplace=True)
  pbp_clean = pbp_clean.merge(pa_df[["game_pk", "inning", "is_top", "at_bat_number", "pa_outcome"]],
                              on=["game_pk", "inning", "is_top", "at_bat_number"], how="left")
  # Limit to regular season and post season games
  pbp_clean = pbp_clean[pbp_clean["game_type"].isin(["R", "W", "D", "L", "F"])].reset_index(drop=True)
  # Limit to PAs not missing and pitch or PA outcomes
  pa_df = pbp_clean.drop_duplicates(["game_pk", "inning", "is_top", "at_bat_number"]).reset_index(drop=True)
  pa_df["pa_index"] = pa_df.index
  pbp_clean = pbp_clean.merge(pa_df[["game_pk", "inning", "is_top", "at_bat_number", "pa_index"]],
                              on=["game_pk", "inning", "is_top", "at_bat_number"], how="left")
  invalid_pitches = ["Eephus", "Other", "Slow Curve", "Pitch Out", "Unknown", "Knuckleball", "Screwball"]
  invalid_indexes = pbp_clean[(pbp_clean["pitch_outcome"] == "none") | (pbp_clean["pa_outcome"] == "none") | (pbp_clean["pitch_name"].isin(invalid_pitches))]["pa_index"].unique()
  pbp_clean = pbp_clean[~pbp_clean["pa_index"].isin(invalid_indexes)].reset_index(drop=True)
  # Remove the last PA of each game
  pbp_clean = pbp_clean[~pbp_clean["last_game_pa"]].reset_index(drop=True)
  # Limit to valid transitions
  pbp_clean["valid_count"] = pbp_clean.apply(lambda x: is_valid_count(x["count_state"], x["next_count_state"]), axis=1)
  pbp_clean["valid_state24_first"] = pbp_clean.apply(lambda x: is_valid_state24(x["init_state24"], x["next_state24"]), axis=1)
  pbp_clean["valid_state24_second"] = pbp_clean.apply(lambda x: is_valid_state24(x["final_state24"], x["next_state24"]), axis=1)
  invalid_indexes = pbp_clean[(pbp_clean["valid_count"] == False) | (pbp_clean["valid_state24_first"] == False) |
                              (pbp_clean["valid_state24_second"] == False)]["pa_index"].unique()
  pbp_clean = pbp_clean[~pbp_clean["pa_index"].isin(invalid_indexes)].reset_index(drop=True)
  # Add original pitch outcome
  pbp_clean["original_pitch_outcome"] = pbp_clean["pitch_outcome"]
  pbp_clean.loc[pbp_clean["challenge_success"] & (pbp_clean["pitch_outcome"] == "ball"), "original_pitch_outcome"] = "called_strike"
  pbp_clean.loc[pbp_clean["challenge_success"] & (pbp_clean["pitch_outcome"] == "called_strike"), "original_pitch_outcome"] = "ball"
  # Add the challenge player and position for challenge opportunities that were not taken
  catcher_missed_filter = (pbp_clean["is_challenge"] == False) & (pbp_clean["original_pitch_outcome"] == "ball")
  pbp_clean.loc[catcher_missed_filter, "challenge_pos"] = "catcher"
  pbp_clean.loc[catcher_missed_filter, "challenge_player"] = pbp_clean[catcher_missed_filter]["catcher"]
  batter_missed_filter = (pbp_clean["is_challenge"] == False) & (pbp_clean["original_pitch_outcome"] == "called_strike")
  pbp_clean.loc[batter_missed_filter, "challenge_pos"] = "batter"
  pbp_clean.loc[batter_missed_filter, "challenge_player"] = pbp_clean[batter_missed_filter]["batter"]
  # Add the challenge team
  pbp_clean["challenge_team"] = "Invalid"
  home_filter = ((pbp_clean["original_pitch_outcome"] == "ball") & (pbp_clean["is_top"] == 1) |
                 (pbp_clean["original_pitch_outcome"] == "called_strike") & (pbp_clean["is_top"] == 0))
  pbp_clean.loc[home_filter, "challenge_team"] = pbp_clean[home_filter]["home_team"]
  away_filter = ((pbp_clean["original_pitch_outcome"] == "ball") & (pbp_clean["is_top"] == 0) |
                 (pbp_clean["original_pitch_outcome"] == "called_strike") & (pbp_clean["is_top"] == 1))
  pbp_clean.loc[away_filter, "challenge_team"] = pbp_clean[away_filter]["away_team"]
  pbp_clean["challenge_team"] = pbp_clean["challenge_team"].fillna("Invalid")
  # Add player names
  lookup_df = playerid_reverse_lookup(pbp_clean[pbp_clean["challenge_player"] != 0]["challenge_player"].unique(), key_type="mlbam")
  lookup_df["player_name"] = (lookup_df["name_first"] + " " + lookup_df["name_last"]).fillna("unknown")
  pbp_clean = pbp_clean.merge(lookup_df[["key_mlbam", "player_name"]], left_on="challenge_player", right_on="key_mlbam", how="left")
  pbp_clean.drop(["key_mlbam"], axis=1, inplace=True)
  pbp_clean.loc[pbp_clean["challenge_player"] == 0, "player_name"] = "Invalid"
  pbp_clean["player_name"] = pbp_clean["player_name"].str.title()
  pbp_clean["player_name"] = pbp_clean["player_name"].fillna("Invalid")
  pbp_clean["challenge_pos"] = pbp_clean["challenge_pos"].str.title()
  # Limit columns
  cols = ["game_date", "game_pk", "game_type", "home_team", "away_team", "at_bat_number", "inning", "is_top", "score_margin", "outs",
          "on_3b", "on_2b", "on_1b", "init_state24", "final_state24", "next_state24",
          "batter", "pitcher", "catcher", "bat_hand_r", "pit_hand_r", "sz_top", "sz_bot",
          "pitch_number", "balls", "strikes", "count_state", "next_count_state",
          "plate_x", "plate_z", "original_pitch_outcome", "pitch_outcome", "pa_outcome",
          "home_challenges_remaining", "away_challenges_remaining", "is_challenge",
          "challenge_success", "challenge_pos", "challenge_player", "player_name", "challenge_team"]
  pbp_clean = pbp_clean[cols].reset_index(drop=True)
  # Remove any null rows
  pbp_clean = pbp_clean[~pbp_clean.isnull().any(axis=1)].reset_index(drop=True)
  # Insert pitch index
  pbp_clean.insert(0, "pitch_index", np.arange(len(pbp_clean)) + 1)

  # Save clean play-by-play
  pbp_clean.to_csv(f"{FILE_PATH}data/pbp_clean.csv", index=False)
