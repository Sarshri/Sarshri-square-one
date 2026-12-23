"""
Square One - Task 1: Chess Elo prediction
EDA + DATA CLEANING script  (run in VS Code: Run Python File, or run cell-by-cell
with the "# %%" markers using "Run Cell" / Jupyter extension)

Needs:  pip install pandas numpy matplotlib chess
Put train.csv in the same folder as this script (or edit DATA_PATH below).

Outputs (created next to the script):
    train_raw_backup.csv            -> untouched copy of the raw file (safety backup)
    train_cleaned.csv               -> cleaned data, one row per game_id (NaN kept, nothing invented)
    train_cleaned_model_ready.csv   -> same, but only rows where BOTH Elo targets are known
    eda_plots/*.png                 -> all EDA figures
"""

# %% ------------------------------------------------------------------
# 0. IMPORTS & SETTINGS
# ---------------------------------------------------------------------
import os
import re
import shutil

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import chess                   # python-chess: replays games to detect stalemate / insufficient material

SEED = 42                      # fixed seed -> reproducible results (rubric: code quality)
np.random.seed(SEED)

DATA_PATH = "train.csv"
BACKUP_PATH = "train_raw_backup.csv"
PLOT_DIR = "eda_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# Make pandas print wide tables fully instead of "..."
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 80)


def section(title):
    """Small helper to print a clear header for each step."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def save_fig(name):
    """Save the current figure to eda_plots/ without opening a window."""
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, name), dpi=120)
    plt.close()


# %% ------------------------------------------------------------------
# 1. LOAD DATA  (everything as TEXT first)
# ---------------------------------------------------------------------
# Why dtype=str and keep_default_na=False?
#   The file has "disguised" missing values: "?", "unknown", "", "-1", "9999", "1500?" ...
#   If pandas guessed the types it would hide these problems (or turn a whole
#   column into text silently). Reading everything as raw text lets us SEE every
#   weird value first and decide how to clean it ourselves.
section("1. LOADING DATA")

# BACKUP: keep an untouched copy before we change anything.
if not os.path.exists(BACKUP_PATH):
    shutil.copyfile(DATA_PATH, BACKUP_PATH)
    print(f"Backup created -> {BACKUP_PATH}")
else:
    print(f"Backup already exists -> {BACKUP_PATH} (not overwritten)")

raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
df = raw.copy()          # we work on `df`; `raw` stays untouched for before/after comparison

print("Shape (rows, columns):", df.shape)
print("\nColumns:", list(df.columns))
print("\nFirst 5 rows (transposed so long text fits):")
print(df.head(5).T)


# %% ------------------------------------------------------------------
# 2. EDA - STRUCTURE, DTYPES, MISSING & DISGUISED MISSING VALUES
# ---------------------------------------------------------------------
section("2. EDA: STRUCTURE & MISSING VALUES")

print("Memory usage (MB): %.1f" % (df.memory_usage(deep=True).sum() / 1e6))

# Because we read as text, real NaNs don't exist yet. Missing info hides as
# empty strings or placeholders. Count empty/whitespace-only cells per column:
blank_counts = df.apply(lambda s: s.str.strip().eq("").sum())
print("\nBlank / whitespace-only cells per column:")
print(blank_counts)

# Count common placeholder strings per column (case-insensitive).
PLACEHOLDERS = ["?", "unknown", "none", "null", "nan", "n/a", "na", "-", "*", "-1", "9999"]
placeholder_table = pd.DataFrame(
    {c: [df[c].str.strip().str.lower().eq(p).sum() for p in PLACEHOLDERS] for c in df.columns},
    index=PLACEHOLDERS,
)
print("\nPlaceholder-looking values per column (rows = placeholder):")
print(placeholder_table)

# Which columns *should* be numeric but contain non-numeric text?
for col in ["game_id", "num_moves", "white_elo", "black_elo"]:
    not_numeric = ~df[col].str.strip().str.fullmatch(r"-?\d+")
    print(f"\n[{col}] non-integer-looking values: {not_numeric.sum():,}")
    # Replace every digit with 9 so we see the *patterns* (e.g. '9999?' = 4 digits + '?')
    patterns = df.loc[not_numeric, col].str.strip().str.replace(r"\d", "9", regex=True)
    print(patterns.value_counts().head(8).to_string())


# %% ------------------------------------------------------------------
# 3. EDA - DUPLICATES
# ---------------------------------------------------------------------
section("3. EDA: DUPLICATES")

n_exact = df.duplicated().sum()
n_id_dups = df["game_id"].duplicated().sum()
print(f"Exact duplicate rows (every column identical): {n_exact:,}")
print(f"Rows whose game_id already appeared earlier : {n_id_dups:,}")
print(f"Unique game_ids: {df['game_id'].nunique():,}  (rows: {len(df):,})")

dup_groups = df[df["game_id"].duplicated(keep=False)].sort_values("game_id")
g = dup_groups.groupby("game_id")
print("\nHow many rows share the same game_id:")
print(g.size().value_counts().to_string())

# Do the duplicate rows DISAGREE with each other? (tells us how careful merging must be)
for col in ["moves_uci", "result", "time_control", "white_elo", "black_elo"]:
    n_conflict = (g[col].nunique() > 1).sum()
    print(f"game_ids where '{col}' differs between copies: {n_conflict:,}")
print("\nExample duplicate pairs:")
print(dup_groups[["game_id", "result", "time_control", "num_moves", "white_elo", "black_elo"]].head(8))


# %% ------------------------------------------------------------------
# 4. EDA - CATEGORICAL COLUMNS (result, time_control, num_moves)
# ---------------------------------------------------------------------
section("4. EDA: RAW 'result' AND 'time_control' VALUES")

print("RAW result values (note the many spellings of the same outcome):")
print(df["result"].value_counts(dropna=False).to_string())

print("\nRAW time_control values:")
print(df["time_control"].value_counts(dropna=False).to_string())

print("\nRAW num_moves - non-digit values (top 15):")
print(df.loc[~df["num_moves"].str.fullmatch(r"\d+"), "num_moves"].value_counts().head(15).to_string())


# %% ------------------------------------------------------------------
# 5. EDA - MOVE STRINGS
# ---------------------------------------------------------------------
section("5. EDA: MOVE STRINGS")

# A valid UCI move looks like: e2e4  or  e7e8q (promotion letter)
UCI_TOKEN = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")

uci_tokens = df["moves_uci"].str.split()
print("Empty moves_uci:", (df["moves_uci"].str.strip() == "").sum())
print("Empty moves_san:", (df["moves_san"].str.strip() == "").sum())
print("moves_uci rows containing move numbers like '1.':",
      df["moves_uci"].str.contains(r"\d+\.").sum())
print("moves_san rows containing move numbers like '1.':",
      df["moves_san"].str.contains(r"\d+\.").sum())

# Check every UCI token is well-formed (computed on a sample of 20k rows for speed)
sample_tokens = uci_tokens.sample(20000, random_state=SEED)
bad_rows = sample_tokens.apply(lambda toks: any(not UCI_TOKEN.match(t) for t in toks))
print(f"Rows with at least one malformed UCI token (20k sample): {bad_rows.sum():,}")

plies_raw = uci_tokens.str.len()                  # ply = one half-move (White OR Black move)
print("\nPlies per game (raw) summary:")
print(plies_raw.describe().round(1).to_string())
print("Games with fewer than 4 plies:", (plies_raw < 4).sum())


# %% ------------------------------------------------------------------
# 6. DATA CLEANING STEP A - ELO TARGETS
# ---------------------------------------------------------------------
section("6A. CLEANING: ELO (white_elo, black_elo)")

# Problems found in EDA:
#   * trailing '?'   e.g. '1500?'  -> a PROVISIONAL rating (player has few rated games).
#                                     The number is still usable; we keep it and add a flag column.
#   * -1, 9999, 100  -> sentinel codes for "unknown rating", NOT real ratings -> set to NaN.
#                       (EDA showed real ratings span ~800-1800; exactly-100 appears ~95 times per
#                        column as a placeholder, so it is treated like -1 / 9999.)
#   * absurd values  -> outside a realistic range -> NaN.
ELO_MIN, ELO_MAX = 100, 3500         # realistic chess-rating bounds
ELO_SENTINELS = [-1, 100, 9999]      # placeholder codes meaning "rating unknown"

for side in ["white", "black"]:
    col = f"{side}_elo"
    s = df[col].str.strip()

    # Flag provisional ratings BEFORE we strip the '?'
    df[f"{side}_elo_provisional"] = s.str.endswith("?")

    # Strip the '?' and convert to number (anything not convertible becomes NaN)
    df[col] = pd.to_numeric(s.str.rstrip("?"), errors="coerce")

    n_sentinel = df[col].isin(ELO_SENTINELS).sum()
    n_range = (~df[col].between(ELO_MIN, ELO_MAX) & df[col].notna() & ~df[col].isin(ELO_SENTINELS)).sum()

    # Invalid -> NaN. We do NOT guess/impute a rating: a wrong target is worse than a missing one.
    df.loc[df[col].isin(ELO_SENTINELS) | ~df[col].between(ELO_MIN, ELO_MAX), col] = np.nan

    print(f"{col}: provisional flagged={df[f'{side}_elo_provisional'].sum():,} | "
          f"sentinel(-1/100/9999)->NaN={n_sentinel:,} | out-of-range->NaN={n_range:,} | "
          f"NaN total={df[col].isna().sum():,}")

print("\nElo summary after cleaning:")
print(df[["white_elo", "black_elo"]].describe().round(1))


# %% ------------------------------------------------------------------
# 7. DATA CLEANING STEP B - TEXT FORMAT NORMALISATION (result, time_control)
# ---------------------------------------------------------------------
section("7. CLEANING: result & time_control")

# ---- result: many spellings of three outcomes -> '1-0', '0-1', '1/2-1/2' ----
def normalise_result(x):
    # lower-case, remove spaces/underscores so '1 - 0', 'White Won', 'white_won' all collapse
    k = re.sub(r"[\s_]", "", str(x).lower())
    if k in {"1-0", "whitewon"}:
        return "1-0"
    if k in {"0-1", "blackwon"}:
        return "0-1"
    if k in {"1/2-1/2", "draw", "0.5/0.5", "0.5-0.5", "0.5,0.5"}:
        return "1/2-1/2"
    return np.nan            # '', '?', '*' (= unfinished/unknown) -> missing, to be reconstructed

df["result"] = df["result"].map(normalise_result)
print("result after normalisation:")
print(df["result"].value_counts(dropna=False).to_string())

# ---- time_control: labels + written times like '600+5' -> Rapid / Classic / Unknown ----
# Rules (project decisions):
#   * label text  -> 'Rapid' or 'Classic' (case/space fixed)
#   * written time 'base_seconds+increment' -> Rapid if base < 60 minutes, else Classic
#   * '', '?', 'unknown' -> 'Unknown'  (we do NOT delete these games and do NOT guess the type)
def normalise_time_control(x):
    k = str(x).strip().lower()
    if k in {"rapid"}:
        return "Rapid"
    if k in {"classical", "classic"}:
        return "Classic"
    m = re.fullmatch(r"(\d+)\+(\d+)", k)
    if m:
        base_minutes = int(m.group(1)) / 60
        return "Rapid" if base_minutes < 60 else "Classic"
    return "Unknown"

df["time_control"] = df["time_control"].map(normalise_time_control)
print("\ntime_control after normalisation:")
print(df["time_control"].value_counts(dropna=False).to_string())


# %% ------------------------------------------------------------------
# 8. DATA CLEANING STEP C - MOVES & num_moves (chess-logic reconstruction)
# ---------------------------------------------------------------------
section("8. CLEANING: moves & num_moves")

# 8a. Remove move numbers ('1.', '12...') from the move strings and collapse spaces.
def strip_move_numbers(s):
    s = re.sub(r"\d+\.(\.\.)?", " ", str(s))        # '1.' or '1...'
    return re.sub(r"\s+", " ", s).strip()

df["moves_uci"] = df["moves_uci"].map(strip_move_numbers)
df["moves_san"] = df["moves_san"].map(strip_move_numbers)
# an empty move string is a missing value
df.loc[df["moves_uci"] == "", "moves_uci"] = np.nan
df.loc[df["moves_san"] == "", "moves_san"] = np.nan

# 8b. Rebuild num_moves from the actual moves (the raw column is full of junk like
#     '?', '-10', '22 moves', blanks). 1 full move = White + Black = 2 plies.
raw_num = pd.to_numeric(df["num_moves"].str.extract(r"(\d+)")[0], errors="coerce")
raw_num[df["num_moves"].str.strip().str.startswith("-")] = np.nan     # negative = invalid

plies = df["moves_uci"].fillna("").str.split().str.len()
num_moves_rebuilt = ((plies + 1) // 2).where(plies > 0)               # ceil(plies / 2)

agree = (raw_num == num_moves_rebuilt).sum()
disagree = (raw_num.notna() & (raw_num != num_moves_rebuilt)).sum()
print(f"num_moves: raw value agrees with moves in {agree:,} rows, "
      f"disagrees in {disagree:,}, unusable/missing in {raw_num.isna().sum():,}")
print("-> using the value rebuilt from the moves (it is the only trustworthy source).")
df["num_moves"] = num_moves_rebuilt

# 8c. Reconstruct 'result' from checkmate where possible.
#     In SAN, a move ending in '#' is checkmate -> the player who just moved WON.
#     Odd number of plies -> White made the last move -> '1-0'; even -> '0-1'.
last_san = df["moves_san"].fillna("").str.split().str[-1].fillna("")
is_mate = last_san.str.endswith("#")
mate_result = pd.Series(np.nan, index=df.index, dtype=object)
mate_result[is_mate & (plies % 2 == 1)] = "1-0"
mate_result[is_mate & (plies % 2 == 0)] = "0-1"

# How many stated results contradict the board?  (e.g. says 1-0 but Black delivered mate)
contradict = mate_result.notna() & df["result"].notna() & (mate_result != df["result"])
print(f"\nCheckmates found in the moves: {is_mate.sum():,}")
print(f"Stated result contradicts the checkmate in {contradict.sum():,} rows -> overwritten by the board result")
print(f"Missing results that checkmate can fill: {(mate_result.notna() & df['result'].isna()).sum():,}")

# The board is the ground truth: checkmate result overrides whatever text was stored.
df["result"] = mate_result.fillna(df["result"])

# 8d. DRAWS THAT THE BOARD PROVES. Replay every non-checkmate game with python-chess and
#     look at the final position:
#       stalemate / insufficient material / fivefold repetition / 75-move rule -> forced draw.
#     (Resignations, timeouts and draws by agreement cannot be seen on the board, so those
#     keep whatever result the file stated, or stay missing.)
def board_draw(uci_moves):
    board = chess.Board()
    try:
        for mv in uci_moves.split():
            board.push_uci(mv)               # raises an error if a move is illegal
    except ValueError:
        return np.nan                        # illegal move sequence -> don't trust, skip
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.is_fivefold_repetition() or board.is_seventyfive_moves()):
        return "1/2-1/2"
    return np.nan

to_check = mate_result.isna() & df["moves_uci"].notna()       # only non-checkmate games
print(f"\nReplaying {to_check.sum():,} non-checkmate games with python-chess (takes a minute)...")
draw_result = pd.Series(np.nan, index=df.index, dtype=object)
draw_result[to_check] = df.loc[to_check, "moves_uci"].map(board_draw)

contradict_draw = draw_result.notna() & df["result"].notna() & (df["result"] != "1/2-1/2")
print(f"Board-proven draws (stalemate etc.): {draw_result.notna().sum():,}")
print(f"  ...of which the file stated a different result: {contradict_draw.sum():,} -> overwritten with draw")
print(f"  ...of which the result was missing and is now filled: "
      f"{(draw_result.notna() & df['result'].isna()).sum():,}")
df["result"] = draw_result.fillna(df["result"])
print("\nrows still without a result (resign/timeout/draw not provable from moves):",
      df["result"].isna().sum())


# %% ------------------------------------------------------------------
# 9. DATA CLEANING STEP D - DEDUPLICATE BY game_id
# ---------------------------------------------------------------------
section("9. CLEANING: DEDUPLICATION BY game_id")

# Duplicates are not always identical: one copy may have a blank result, another a
# '9999?' rating, etc. Dropping blindly with drop_duplicates would lose good info.
# Instead MERGE copies: groupby(...).first() takes the first NON-missing value
# of each column. We sort first so the 'best' copy (non-provisional ratings) comes first.
rows_before = len(df)

# Elo conflicts between copies where both values are valid (just to report)
for col in ["white_elo", "black_elo"]:
    nun = df.groupby("game_id")[col].nunique()
    print(f"game_ids with two different valid {col} values: {(nun > 1).sum():,}")

# RESULT CONFLICTS: same game_id, copies say different things (e.g. one says White won,
# the other says Black won). By this point checkmate games were already fixed from the
# board in step 8c (both copies now agree). Any conflict left over is a resignation /
# timeout / draw that the moves cannot prove, so we do NOT pick a side: we set the result
# to missing for every copy of that game instead of inventing one.
n_res = df.groupby("game_id")["result"].transform("nunique")      # distinct non-null results
conflict_mask = n_res > 1
print(f"\nUnresolvable result conflicts between copies: {conflict_mask.groupby(df['game_id']).first().sum():,} games")
df.loc[conflict_mask, "result"] = np.nan

df["_prov_any"] = df["white_elo_provisional"] | df["black_elo_provisional"]
df = df.sort_values(["game_id", "_prov_any"], kind="mergesort")      # stable sort, reproducible

agg = {c: "first" for c in ["moves_uci", "moves_san", "result", "time_control", "num_moves",
                            "white_elo", "black_elo"]}
# provisional flag: True if ANY copy marked the rating as provisional (conservative)
agg.update({"white_elo_provisional": "max", "black_elo_provisional": "max"})

df = df.groupby("game_id", as_index=False, sort=True).agg(agg)
print(f"\nRows before: {rows_before:,} | after: {len(df):,} | removed: {rows_before - len(df):,}")
print("game_id now unique:", df["game_id"].is_unique)

# A merged game could have time_control 'Unknown' in one copy and 'Rapid' in another.
# 'first' would keep whichever came first, so re-check:
#   (we sorted by id/provisional only, so this is a small edge case - report it)
print("time_control after merge:\n", df["time_control"].value_counts().to_string())


# %% ------------------------------------------------------------------
# 10. FINAL VALIDATION OF CLEANED DATA
# ---------------------------------------------------------------------
section("10. VALIDATION OF CLEANED DATA")

df["game_id"] = df["game_id"].astype(int)
df["num_moves"] = df["num_moves"].astype("Int64")        # integer that allows missing values

print("dtypes:\n", df.dtypes.to_string())
print("\nMissing values per column:")
print(df.isna().sum().to_string())

assert df["game_id"].is_unique, "game_id must be unique"
assert df["white_elo"].dropna().between(ELO_MIN + 1, ELO_MAX).all()
assert df["black_elo"].dropna().between(ELO_MIN + 1, ELO_MAX).all()
assert df["result"].dropna().isin(["1-0", "0-1", "1/2-1/2"]).all()
assert df["time_control"].isin(["Rapid", "Classic", "Unknown"]).all()
print("\nAll sanity checks passed.")

# Save. NaN targets are kept in the first file; the second file is ready for modelling.
df.to_csv("train_cleaned.csv", index=False)
model_ready = df.dropna(subset=["white_elo", "black_elo"]).reset_index(drop=True)
model_ready.to_csv("train_cleaned_model_ready.csv", index=False)
print(f"Saved train_cleaned.csv ({len(df):,} rows) and "
      f"train_cleaned_model_ready.csv ({len(model_ready):,} rows with both Elo targets known)")


# %% ------------------------------------------------------------------
# 11. EDA ON CLEAN DATA - DISTRIBUTIONS, RELATIONSHIPS, PLOTS
# ---------------------------------------------------------------------
section("11. EDA ON CLEANED DATA")

m = model_ready.copy()
m["mean_elo"] = (m["white_elo"] + m["black_elo"]) / 2
m["elo_diff"] = m["white_elo"] - m["black_elo"]          # + means White is higher rated

print(m[["white_elo", "black_elo", "mean_elo", "elo_diff", "num_moves"]].describe().round(1))
print("\nSkewness of Elo:", round(m["white_elo"].skew(), 3))

# Outlier view with the IQR rule (reported only - NOT removed here)
q1, q3 = m["mean_elo"].quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"\nIQR outlier bounds for mean_elo: [{lo:.0f}, {hi:.0f}] -> "
      f"{((m['mean_elo'] < lo) | (m['mean_elo'] > hi)).sum():,} games outside")

print("\nResult distribution (share of games):")
print(m["result"].value_counts(normalize=True, dropna=False).round(3).to_string())

print("\nMean Elo by time control:")
print(m.groupby("time_control")[["white_elo", "black_elo"]].agg(["mean", "count"]).round(1))

print("\nMean Elo by result (does the stronger player win more?):")
print(m.groupby("result", dropna=False)["elo_diff"].agg(["mean", "count"]).round(1))

print("\nCorrelation (numeric features vs targets):")
print(m[["white_elo", "black_elo", "num_moves"]].corr().round(3))

print("\nProvisional ratings share:",
      round(model_ready["white_elo_provisional"].mean(), 3))

# ---- Plots ----
# 1. Elo distributions
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(m["white_elo"], bins=60, color="steelblue"); ax[0].set_title("White Elo distribution")
ax[1].hist(m["black_elo"], bins=60, color="darkorange"); ax[1].set_title("Black Elo distribution")
for a in ax: a.set_xlabel("Elo"); a.set_ylabel("games")
save_fig("01_elo_distributions.png")

# 2. White vs Black Elo (opponents are usually similarly rated -> matchmaking)
plt.figure(figsize=(6, 6))
plt.scatter(m["white_elo"], m["black_elo"], s=2, alpha=0.15)
plt.xlabel("White Elo"); plt.ylabel("Black Elo"); plt.title("White vs Black Elo")
save_fig("02_white_vs_black.png")

# 3. Games per result and time control
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
m["result"].value_counts(dropna=False).plot.bar(ax=ax[0], title="Result"); ax[0].set_ylabel("games")
m["time_control"].value_counts().plot.bar(ax=ax[1], title="Time control"); ax[1].set_ylabel("games")
save_fig("03_result_time_control.png")

# 4. Game length vs Elo (stronger players tend to play longer, more accurate games)
plt.figure(figsize=(7, 4))
plt.scatter(m["num_moves"].astype(float), m["mean_elo"], s=2, alpha=0.1)
plt.xlabel("num_moves"); plt.ylabel("mean Elo"); plt.title("Game length vs mean Elo")
save_fig("04_moves_vs_elo.png")

# 5. Elo by time control (boxplot)
m.boxplot(column="mean_elo", by="time_control", figsize=(6, 4))
plt.title("Mean Elo by time control"); plt.suptitle("")
save_fig("05_elo_by_time_control.png")

# 6. Elo difference distribution
plt.figure(figsize=(6, 4))
plt.hist(m["elo_diff"], bins=80, color="purple"); plt.title("White Elo - Black Elo")
plt.xlabel("Elo difference")
save_fig("06_elo_diff.png")

section("DONE - cleaning finished, files saved, plots in ./eda_plots")


#%%
import pandas as pd
import numpy as np


# %%
df=pd.read_csv("train_cleaned_model_ready.csv")
df.to_csv("train_cleaned_modelling.csv")
# %%
features = [
    # Game length and material advantage
    "num_moves",
    "avg_material_advantage",
    "max_material_advantage",
    "min_material_advantage",

    # Castling
    "white_castled",
    "black_castled",
    "white_castle_move",
    "black_castle_move",

    # Checks and checkmate
    "white_checks",
    "black_checks",
    "total_checks",
    "checks_per_move",
    "checkmate_occurred",
    "mate_move",
    "mate_by",

    # Game result
    "white_won",
    "black_won",
    "draw",

    # Game phases
    "opening_percentage",
    "middlegame_percentage",
    "endgame_percentage",

    # Piece counts
    "white_pawn",
    "white_knight",
    "white_bishop",
    "white_rook",
    "white_queen",
    "white_king",
    "black_pawn",
    "black_knight",
    "black_bishop",
    "black_rook",
    "black_queen",
    "black_king",

    # Mobility and advancement
    "white_avg_mobility",
    "black_avg_mobility",
    "white_avg_advancement",
    "black_avg_advancement",

    # Final material
    "white_final_material",
    "black_final_material",
    "final_material_difference",
    "final_material_imbalance",

    # Time control
    "time_category",

    # Opening patterns
    "opening_log_frequency",
    "opening_prefix_log",

    # Tactical features
    "white_max_hanging",
    "black_max_hanging",
    "white_avg_hanging",
    "black_avg_hanging",
    "white_hanging_positions",
    "black_hanging_positions",
    "white_material_lost",
    "black_material_lost",
    "material_loss_difference"
]

print("Total features:", len(features))
# %%

# %% 1. Imports and configuration

import pandas as pd
import numpy as np
import chess
import re
from tqdm.auto import tqdm
from collections import Counter

INPUT_FILE = "train_cleaned_model_ready.csv"
OUTPUT_FILE = "train_with_all_features.csv"

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)

if "moves_uci" not in df.columns:
    raise ValueError("The dataset must contain a moves_uci column.")

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0
}


# %% 2. Helper functions

def material_count(board, color):
    return sum(
        len(board.pieces(piece, color)) * value
        for piece, value in PIECE_VALUES.items()
    )


def get_piece_counts(board):
    result = {}

    for color, name in [
        (chess.WHITE, "white"),
        (chess.BLACK, "black")
    ]:
        for piece, piece_name in [
            (chess.PAWN, "pawn"),
            (chess.KNIGHT, "knight"),
            (chess.BISHOP, "bishop"),
            (chess.ROOK, "rook"),
            (chess.QUEEN, "queen"),
            (chess.KING, "king")
        ]:
            result[f"{name}_{piece_name}"] = len(
                board.pieces(piece, color)
            )

    return result


def get_hanging_features(board, color):
    hanging_values = []

    for square, piece in board.piece_map().items():

        if piece.color != color or piece.piece_type == chess.KING:
            continue

        attacked = board.is_attacked_by(not color, square)
        defended = board.is_attacked_by(color, square)

        if attacked and not defended:
            hanging_values.append(PIECE_VALUES[piece.piece_type])

    if not hanging_values:
        return 0, 0, 0

    return (
        max(hanging_values),
        float(np.mean(hanging_values)),
        len(hanging_values)
    )


def get_time_category(time_control):
    if pd.isna(time_control):
        return "Unknown"

    match = re.match(r"^\s*(\d+)(?:\+(\d+))?", str(time_control))

    if not match:
        return "Unknown"

    base_time = int(match.group(1))
    increment = int(match.group(2) or 0)

    estimated_time = base_time + increment * 40

    if estimated_time <= 1800:
        return "Rapid"

    return "Classical"


def get_game_result(result):
    if pd.isna(result):
        return 0, 0, 0

    result = str(result).strip()

    return (
        int(result == "1-0"),
        int(result == "0-1"),
        int(result == "1/2-1/2")
    )


# %% 3. Extract features from an individual game

def extract_features(moves_uci, result=None, time_control=None):

    features = {}

    board = chess.Board()

    material_advantages = []

    white_checks = 0
    black_checks = 0

    white_castled = 0
    black_castled = 0

    white_castle_move = 0
    black_castle_move = 0

    white_mobility = []
    black_mobility = []

    white_advancement = []
    black_advancement = []

    white_max_hanging = 0
    black_max_hanging = 0

    white_hanging_values = []
    black_hanging_values = []

    white_hanging_positions = 0
    black_hanging_positions = 0

    white_material_lost = 0
    black_material_lost = 0

    mate_move = 0
    mate_by = 0

    try:
        moves = str(moves_uci).split()

        for ply, move_uci in enumerate(moves, start=1):

            move = chess.Move.from_uci(move_uci)

            if move not in board.legal_moves:
                return None

            mover = board.turn

            # Mobility before the move
            mobility = board.legal_moves.count()

            if mover == chess.WHITE:
                white_mobility.append(mobility)
            else:
                black_mobility.append(mobility)

            # Detect castling
            if board.is_castling(move):
                if mover == chess.WHITE:
                    white_castled = 1
                    white_castle_move = ply
                else:
                    black_castled = 1
                    black_castle_move = ply

            # Track captured material
            if board.is_capture(move):

                captured_piece = board.piece_at(move.to_square)

                if board.is_en_passant(move):
                    captured_value = PIECE_VALUES[chess.PAWN]
                elif captured_piece:
                    captured_value = PIECE_VALUES[captured_piece.piece_type]
                else:
                    captured_value = 0

                if mover == chess.WHITE:
                    black_material_lost += captured_value
                else:
                    white_material_lost += captured_value

            board.push(move)

            # Material advantage
            white_material = material_count(board, chess.WHITE)
            black_material = material_count(board, chess.BLACK)

            material_advantages.append(
                white_material - black_material
            )

            # Checks
            if board.is_check():
                if mover == chess.WHITE:
                    white_checks += 1
                else:
                    black_checks += 1

            # Checkmate
            if board.is_checkmate():
                mate_move = ply
                mate_by = 1 if mover == chess.WHITE else -1

            # Advancement: average pawn advancement from starting rank
            for square in board.pieces(chess.PAWN, chess.WHITE):
                white_advancement.append(chess.square_rank(square))

            for square in board.pieces(chess.PAWN, chess.BLACK):
                black_advancement.append(7 - chess.square_rank(square))

            # Tactical features: attacked and undefended pieces
            w_max, w_avg, w_count = get_hanging_features(
                board, chess.WHITE
            )

            b_max, b_avg, b_count = get_hanging_features(
                board, chess.BLACK
            )

            white_max_hanging = max(white_max_hanging, w_max)
            black_max_hanging = max(black_max_hanging, b_max)

            white_hanging_values.extend(
                [w_avg] if w_count else []
            )
            black_hanging_values.extend(
                [b_avg] if b_count else []
            )

            white_hanging_positions += w_count
            black_hanging_positions += b_count

        # Game length
        num_moves = len(moves)

        # Material advantage statistics
        absolute_advantages = np.abs(material_advantages)

        features.update({
            "num_moves": num_moves,
            "avg_material_advantage": np.mean(absolute_advantages) if num_moves else 0,
            "max_material_advantage": np.max(absolute_advantages) if num_moves else 0,
            "min_material_advantage": np.min(absolute_advantages) if num_moves else 0
        })

        # Castling
        features.update({
            "white_castled": white_castled,
            "black_castled": black_castled,
            "white_castle_move": white_castle_move,
            "black_castle_move": black_castle_move
        })

        # Checks and checkmate
        total_checks = white_checks + black_checks

        features.update({
            "white_checks": white_checks,
            "black_checks": black_checks,
            "total_checks": total_checks,
            "checks_per_move": total_checks / num_moves if num_moves else 0,
            "checkmate_occurred": int(board.is_checkmate()),
            "mate_move": mate_move,
            "mate_by": mate_by
        })

        # Game result
        white_won, black_won, draw = get_game_result(result)

        features.update({
            "white_won": white_won,
            "black_won": black_won,
            "draw": draw
        })

        # Game phases: based on the proportion of plies
        opening = min(num_moves, 20)
        middlegame = min(max(num_moves - 20, 0), 40)
        endgame = max(num_moves - 60, 0)

        if num_moves:
            features.update({
                "opening_percentage": opening / num_moves * 100,
                "middlegame_percentage": middlegame / num_moves * 100,
                "endgame_percentage": endgame / num_moves * 100
            })
        else:
            features.update({
                "opening_percentage": 0,
                "middlegame_percentage": 0,
                "endgame_percentage": 0
            })

        # Piece counts at the end
        features.update(get_piece_counts(board))

        # Mobility
        features.update({
            "white_avg_mobility": np.mean(white_mobility) if white_mobility else 0,
            "black_avg_mobility": np.mean(black_mobility) if black_mobility else 0
        })

        # Pawn advancement
        features.update({
            "white_avg_advancement": np.mean(white_advancement) if white_advancement else 0,
            "black_avg_advancement": np.mean(black_advancement) if black_advancement else 0
        })

        # Final material
        white_final = material_count(board, chess.WHITE)
        black_final = material_count(board, chess.BLACK)

        features.update({
            "white_final_material": white_final,
            "black_final_material": black_final,
            "final_material_difference": white_final - black_final,
            "final_material_imbalance": abs(white_final - black_final)
        })

        # Time control
        features["time_category"] = get_time_category(time_control)

        # Tactical features
        features.update({
            "white_max_hanging": white_max_hanging,
            "black_max_hanging": black_max_hanging,
            "white_avg_hanging": np.mean(white_hanging_values) if white_hanging_values else 0,
            "black_avg_hanging": np.mean(black_hanging_values) if black_hanging_values else 0,
            "white_hanging_positions": white_hanging_positions,
            "black_hanging_positions": black_hanging_positions,
            "white_material_lost": white_material_lost,
            "black_material_lost": black_material_lost,
            "material_loss_difference": white_material_lost - black_material_lost
        })

        return features

    except (ValueError, TypeError, IndexError):
        return None


# %% 4. Extract all game features with a progress bar

tqdm.pandas(desc="Extracting chess features")

def process_row(row):
    return extract_features(
        row["moves_uci"],
        row["result"] if "result" in df.columns else None,
        row["time_control"] if "time_control" in df.columns else None
    )

extracted = df.progress_apply(process_row, axis=1)

valid_mask = extracted.notna()

print("Invalid games:", (~valid_mask).sum())

feature_df = pd.DataFrame(
    extracted[valid_mask].tolist(),
    index=df.index[valid_mask]
)

df = df.loc[valid_mask].copy()

# Attach features
df = pd.concat([df, feature_df], axis=1)

print("Feature extraction complete!")
print("New dataset shape:", df.shape)


# %% 5. Opening frequency features

def get_opening_prefix(moves, number_of_plies):
    if pd.isna(moves):
        return "Unknown"

    return " ".join(str(moves).split()[:number_of_plies])


# Four-ply opening frequency
opening_4 = df["moves_uci"].apply(
    lambda x: get_opening_prefix(x, 4)
)

# Eight-ply opening frequency
opening_8 = df["moves_uci"].apply(
    lambda x: get_opening_prefix(x, 8)
)

frequency_4 = opening_4.value_counts()
frequency_8 = opening_8.value_counts()

df["opening_log_frequency"] = (
    opening_4.map(frequency_4).apply(np.log1p)
)

df["opening_prefix_log"] = (
    opening_8.map(frequency_8).apply(np.log1p)
)

print("Opening features created!")


# %% 6. One-hot encode time category

df = pd.get_dummies(
    df,
    columns=["time_category"],
    prefix="time_category",
    dtype=int
)

# Ensure all three columns exist
for column in [
    "time_category_Classical",
    "time_category_Rapid",
    "time_category_Unknown"
]:
    if column not in df.columns:
        df[column] = 0


# %% 7. Save the resulting dataset

df.to_csv(OUTPUT_FILE, index=False)

print("\nFeature construction finished!")
print("Final dataset shape:", df.shape)
print("Saved as:", OUTPUT_FILE)

#%%

# %% 1. Imports

import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# %% 2. Load the feature-engineered dataset

df = pd.read_csv("train_with_all_features.csv")
# Create target variable
df["mean_elo"] = (
    df["white_elo"] + df["black_elo"]
) / 2

print("Target created successfully!")
print(df["mean_elo"].describe())
print("Missing targets:", df["mean_elo"].isna().sum())
print("Dataset shape:", df.shape)


# %% 3. Define model features

features = [
    "num_moves",
    "avg_material_advantage",
    "max_material_advantage",
    "white_castled",
    "black_castled",
    "white_castle_move",
    "black_castle_move",
    "white_checks",
    "black_checks",
    "total_checks",
    "checks_per_move",
    "checkmate_occurred",
    "mate_move",
    "mate_by",
    "white_won",
    "black_won",
    "draw",
    "opening_percentage",
    "middlegame_percentage",
    "endgame_percentage",
    "white_pawn",
    "white_knight",
    "white_bishop",
    "white_rook",
    "white_queen",
    "black_pawn",
    "black_knight",
    "black_bishop",
    "black_rook",
    "black_queen",
    "white_avg_mobility",
    "black_avg_mobility",
    "white_avg_advancement",
    "black_avg_advancement",
    "white_final_material",
    "black_final_material",
    "final_material_difference",
    "final_material_imbalance",
    "opening_log_frequency",
    "opening_prefix_log",
    "white_max_hanging",
    "black_max_hanging",
    "white_avg_hanging",
    "black_avg_hanging",
    "white_hanging_positions",
    "black_hanging_positions",
    "white_material_lost",
    "black_material_lost",
    "material_loss_difference",
    "time_category_Classical",
    "time_category_Rapid",
    "time_category_Unknown"
]

target = "mean_elo"

# Verify columns
missing_columns = [
    col for col in features + [target]
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

print("Number of features:", len(features))


# %% 4. Prepare X and y

X = df[features].copy()
y = df[target].copy()

# Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# LightGBM can handle missing values directly
print("Missing feature values:", X.isna().sum().sum())
print("Missing target values:", y.isna().sum())


# Remove rows with missing target
valid_rows = y.notna()

X = X.loc[valid_rows]
y = y.loc[valid_rows]


# %% 5. Train-validation split

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# %% 6. Define LightGBM model

model = lgb.LGBMRegressor(
    objective="regression_l1",
    n_estimators=16000,
    learning_rate=0.0153,
    num_leaves=98,
    max_depth=13,
    min_child_samples=95,
    colsample_bytree=0.958,
    reg_alpha=0.0976,
    reg_lambda=4.068,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)


# %% 7. Train with early stopping

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="mae",
    callbacks=[
        lgb.early_stopping(
            stopping_rounds=600,
            verbose=True
        ),
        lgb.log_evaluation(100)
    ]
)


# %% 8. Evaluate model

predictions = model.predict(
    X_val,
    num_iteration=model.best_iteration_
)

mae = mean_absolute_error(y_val, predictions)

print("\n========== MODEL RESULTS ==========")
print("Best iteration:", model.best_iteration_)
print("Validation MAE:", mae)


# %% 9. Save model

joblib.dump(model, "lightgbm_chess_model.pkl")

print("Model saved successfully!")

#%%
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance", ascending=False
)

print(importance.to_string(index=False))




# %% 
import chess

def get_pawn_structure(board, color):

    pawns = board.pieces(chess.PAWN, color)

    doubled = 0
    isolated = 0
    passed = 0

    files = [0] * 8

    for square in pawns:
        file = chess.square_file(square)
        files[file] += 1

    # Doubled pawns
    doubled = sum(max(0, count - 1) for count in files)

    # Isolated pawns
    for square in pawns:
        file = chess.square_file(square)

        left_empty = file == 0 or files[file - 1] == 0
        right_empty = file == 7 or files[file + 1] == 0

        if left_empty and right_empty:
            isolated += 1

    # Passed pawns
    for square in pawns:
        file = chess.square_file(square)
        rank = chess.square_rank(square)

        passed_pawn = True

        for opponent_pawn in board.pieces(
            chess.PAWN, not color
        ):
            opponent_file = chess.square_file(opponent_pawn)
            opponent_rank = chess.square_rank(opponent_pawn)

            if abs(file - opponent_file) <= 1:
                if color == chess.WHITE and opponent_rank > rank:
                    passed_pawn = False
                elif color == chess.BLACK and opponent_rank < rank:
                    passed_pawn = False

        if passed_pawn:
            passed += 1

    # Pawn islands
    occupied_files = [i for i, count in enumerate(files) if count > 0]

    islands = 0
    for i, file in enumerate(occupied_files):
        if i == 0 or file != occupied_files[i - 1] + 1:
            islands += 1

    return doubled, isolated, passed, islands

# %% 
board = chess.Board()

white_structure = get_pawn_structure(board, chess.WHITE)
black_structure = get_pawn_structure(board, chess.BLACK)

print("White:", white_structure)
print("Black:", black_structure)

# %%
from tqdm.auto import tqdm
import pandas as pd
import chess

pawn_features = []

for moves in tqdm(
    df["moves_uci"],
    total=len(df),
    desc="Extracting pawn structures",
    unit="game",
    dynamic_ncols=True
):
    board = chess.Board()

    try:
        for move in moves.split():
            board.push_uci(move)

        white = get_pawn_structure(board, chess.WHITE)
        black = get_pawn_structure(board, chess.BLACK)

        pawn_features.append([
            white[0], black[0],
            white[1], black[1],
            white[2], black[2],
            white[3], black[3]
        ])

    except Exception:
        pawn_features.append([0] * 8)

pawn_columns = [
    "white_doubled_pawns", "black_doubled_pawns",
    "white_isolated_pawns", "black_isolated_pawns",
    "white_passed_pawns", "black_passed_pawns",
    "white_pawn_islands", "black_pawn_islands"
]

pawn_df = pd.DataFrame(
    pawn_features,
    columns=pawn_columns,
    index=df.index
)

print("\nShape:", pawn_df.shape)
print("Missing values:", pawn_df.isna().sum().sum())
print(pawn_df.head())
# %%
# Remove old versions if they already exist
df = df.drop(columns=pawn_columns, errors="ignore")

# Add the new pawn features
df = pd.concat([df, pawn_df], axis=1)

# Inspect distributions
print("Dataset shape:", df.shape)

print("\nPawn feature statistics:")
print(df[pawn_columns].describe().round(2))

print("\nUnique values:")
print(df[pawn_columns].nunique())
# %%
#%%
def get_pawn_evolution(moves):

    board = chess.Board()

    white_history = []
    black_history = []

    try:
        for move in moves.split():
            board.push_uci(move)

            white = get_pawn_structure(board, chess.WHITE)
            black = get_pawn_structure(board, chess.BLACK)

            white_history.append(white)
            black_history.append(black)

        if not white_history:
            return [0] * 8

        white_data = list(zip(*white_history))
        black_data = list(zip(*black_history))

        return [
            sum(white_data[1]) / len(white_data[1]),
            max(white_data[1]),
            sum(black_data[1]) / len(black_data[1]),
            max(black_data[1]),

            sum(white_data[0]) / len(white_data[0]),
            max(white_data[0]),
            sum(black_data[0]) / len(black_data[0]),
            max(black_data[0])
        ]

    except Exception:
        return [0] * 8
from tqdm.auto import tqdm

pawn_evolution = []

for moves in tqdm(
    df["moves_uci"],
    total=len(df),
    desc="Tracking pawn evolution",
    unit="game",
    dynamic_ncols=True
):
    pawn_evolution.append(get_pawn_evolution(moves))

evolution_columns = [
    "white_avg_isolated_pawns",
    "white_max_isolated_pawns",
    "black_avg_isolated_pawns",
    "black_max_isolated_pawns",
    "white_avg_doubled_pawns",
    "white_max_doubled_pawns",
    "black_avg_doubled_pawns",
    "black_max_doubled_pawns"
]

evolution_df = pd.DataFrame(
    pawn_evolution,
    columns=evolution_columns,
    index=df.index
)

print("Shape:", evolution_df.shape)
print("Missing values:", evolution_df.isna().sum().sum())
print(evolution_df.head())

# %%
# Avoid duplicate columns if rerunning
df = df.drop(columns=evolution_columns, errors="ignore")

# Merge evolution features
df = pd.concat([df, evolution_df], axis=1)

print("Dataset shape:", df.shape)

print("\nFeature statistics:")
print(df[evolution_columns].describe().round(3))

print("\nUnique values:")
print(df[evolution_columns].nunique())


# %%
importance_df = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print(importance_df.to_string(index=False))

print("\nPawn evolution feature importance:")
print(
    importance_df[
        importance_df["feature"].isin(evolution_columns)
    ].to_string(index=False)
)
# %%
# Remove maximum-value pawn evolution features
remove_features = [
    "white_max_isolated_pawns",
    "black_max_isolated_pawns",
    "white_max_doubled_pawns",
    "black_max_doubled_pawns"
]

features = [f for f in features if f not in remove_features]

print("Updated feature count:", len(features))
print("Removed features:", remove_features)
print("Remaining evolution features:")
print([f for f in evolution_columns if f in features])
# %%
# Remove all 8 pawn-evolution features
features = [
    f for f in features
    if f not in evolution_columns
]

print("Restored feature count:", len(features))
# %%
def get_development_features(moves_uci):
    board = chess.Board()

    starting_squares = {
        chess.WHITE: {
            chess.KNIGHT: [chess.B1, chess.G1],
            chess.BISHOP: [chess.C1, chess.F1]
        },
        chess.BLACK: {
            chess.KNIGHT: [chess.B8, chess.G8],
            chess.BISHOP: [chess.C8, chess.F8]
        }
    }

    moved_pieces = {
        chess.WHITE: set(),
        chess.BLACK: set()
    }

    first_knight = {chess.WHITE: 0, chess.BLACK: 0}
    first_bishop = {chess.WHITE: 0, chess.BLACK: 0}

    try:
        for ply, uci in enumerate(moves_uci.split()):
            move = chess.Move.from_uci(uci)
            moving_piece = board.piece_at(move.from_square)

            if moving_piece is None:
                return [0] * 8

            color = moving_piece.color
            piece_type = moving_piece.piece_type

            # Count only the first 10 full moves
            if ply < 20:
                for original_square in starting_squares[color][piece_type] if piece_type in (chess.KNIGHT, chess.BISHOP) else []:
                    if move.from_square == original_square:
                        moved_pieces[color].add(original_square)

            # Record first development move number
            if move.from_square in starting_squares[color].get(piece_type, []):
                move_number = ply // 2 + 1

                if piece_type == chess.KNIGHT and first_knight[color] == 0:
                    first_knight[color] = move_number

                elif piece_type == chess.BISHOP and first_bishop[color] == 0:
                    first_bishop[color] = move_number

            board.push(move)

        white_developed = len(moved_pieces[chess.WHITE])
        black_developed = len(moved_pieces[chess.BLACK])

        return [
            white_developed,
            black_developed,
            4 - white_developed,
            4 - black_developed,
            first_knight[chess.WHITE],
            first_knight[chess.BLACK],
            first_bishop[chess.WHITE],
            first_bishop[chess.BLACK]
        ]

    except Exception:
        return [0] * 8
# %%
# Test on 5 games
for i in range(5):
    result = get_development_features(df["moves_uci"].iloc[i])

    print(f"\nGame {i + 1}:")
    print({
        "white_developed_by_10": result[0],
        "black_developed_by_10": result[1],
        "white_undeveloped_by_10": result[2],
        "black_undeveloped_by_10": result[3],
        "white_first_knight_move": result[4],
        "black_first_knight_move": result[5],
        "white_first_bishop_move": result[6],
        "black_first_bishop_move": result[7]
    })
# %%
development_columns = [
    "white_developed_by_10",
    "black_developed_by_10",
    "white_undeveloped_by_10",
    "black_undeveloped_by_10",
    "white_first_knight_move",
    "black_first_knight_move",
    "white_first_bishop_move",
    "black_first_bishop_move"
]

development_data = [
    get_development_features(moves)
    for moves in tqdm(
        df["moves_uci"],
        desc="Extracting development features"
    )
]

development_df = pd.DataFrame(
    development_data,
    columns=development_columns,
    index=df.index
)

print("Extracted shape:", development_df.shape)
print("Missing values:", development_df.isna().sum().sum())
print(development_df.describe().round(2))
# %%
# Remove old copies if they exist
df = df.drop(columns=development_columns, errors="ignore")

# Add newly extracted features
df = pd.concat([df, development_df], axis=1)

# Add features without duplicates
features = list(dict.fromkeys(features + development_columns))

print("Dataset shape:", df.shape)
print("Total features:", len(features))
print("Development features added:", len(development_columns))
print("Missing values:", df[development_columns].isna().sum().sum())
# %%

target = "mean_elo"

# Verify columns
missing_columns = [
    col for col in features + [target]
    if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

print("Number of features:", len(features))


# %% 4. Prepare X and y

X = df[features].copy()
y = df[target].copy()

# Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# LightGBM can handle missing values directly
print("Missing feature values:", X.isna().sum().sum())
print("Missing target values:", y.isna().sum())


# Remove rows with missing target
valid_rows = y.notna()

X = X.loc[valid_rows]
y = y.loc[valid_rows]


# %% 5. Train-validation split

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# %% 6. Define LightGBM model

model = lgb.LGBMRegressor(
    objective="regression_l1",
    n_estimators=16000,
    learning_rate=0.0153,
    num_leaves=98,
    max_depth=13,
    min_child_samples=95,
    colsample_bytree=0.958,
    reg_alpha=0.0976,
    reg_lambda=4.068,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)


# %% 7. Train with early stopping

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="mae",
    callbacks=[
        lgb.early_stopping(
            stopping_rounds=800,
            verbose=True
        ),
        lgb.log_evaluation(100)
    ]
)


# %% 8. Evaluate model

predictions = model.predict(
    X_val,
    num_iteration=model.best_iteration_
)

mae = mean_absolute_error(y_val, predictions)

print("\n========== MODEL RESULTS ==========")
print("Best iteration:", model.best_iteration_)
print("Validation MAE:", mae)


# %% 9. Save model

joblib.dump(model, "lightgbm_chess_model.pkl")

print("Model saved successfully!")

#%%
import pandas as pd

importance_df = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=True
)

print(importance_df.to_string(index=False))
# %%
# Preserve the current 68-feature list
features_68 = features.copy()

# Remove mathematically redundant features
remove_features = [
    "white_undeveloped_by_10",
    "black_undeveloped_by_10"
]

features = [
    f for f in features
    if f not in remove_features
]

print("Previous feature count:", len(features_68))
print("New feature count:", len(features))
print("Removed:", remove_features)
# %%
features_66 = features.copy()

remove_features = [
    "white_won",
    "black_won",
    "draw"
]

features = [
    f for f in features
    if f not in remove_features
]

print("Previous features:", len(features_66))
print("Current features:", len(features))
print("Removed:", remove_features)
features = features_66.copy()

print("Restored feature count:", len(features))
print("Result features restored:", [
    f for f in ["white_won", "black_won", "draw"]
    if f in features
])
features.remove("black_won")
features.remove("endgame_percentage")
features
len(features)
import json
features=['num_moves',
 'avg_material_advantage',
 'max_material_advantage',
 'white_castled',
 'black_castled',
 'white_castle_move',
 'black_castle_move',
 'white_checks',
 'black_checks',
 'total_checks',
 'checks_per_move',
 'checkmate_occurred',
 'mate_move',
 'mate_by',
 'white_won',
 'draw',
 'opening_percentage',
 'middlegame_percentage',
 'endgame_percentage',
 'white_pawn',
 'white_knight',
 'white_bishop',
 'white_rook',
 'white_queen',
 'black_pawn',
 'black_knight',
 'black_bishop',
 'black_rook',
 'black_queen',
 'white_avg_mobility',
 'black_avg_mobility',
 'white_avg_advancement',
 'black_avg_advancement',
 'white_final_material',
 'black_final_material',
 'final_material_difference',
 'final_material_imbalance',
 'opening_log_frequency',
 'opening_prefix_log',
 'white_max_hanging',
 'black_max_hanging',
 'white_avg_hanging',
 'black_avg_hanging',
 'white_hanging_positions',
 'black_hanging_positions',
 'white_material_lost',
 'black_material_lost',
 'material_loss_difference',
 'time_category_Classical',
 'time_category_Rapid',
 'time_category_Unknown',
 'white_doubled_pawns',
 'black_doubled_pawns',
 'white_isolated_pawns',
 'black_isolated_pawns',
 'white_passed_pawns',
 'black_passed_pawns',
 'white_pawn_islands',
 'black_pawn_islands',
 'white_developed_by_10',
 'black_developed_by_10',
 'white_first_knight_move',
 'black_first_knight_move',
 'white_first_bishop_move',
 'black_first_bishop_move']
project_info = {
    "target": "mean_elo",
    "best_validation_mae": 181.861,
    "feature_count": len(features),
    "features": features,
    "random_state": 42
}
with open("project_metadata.json", "w") as f:
    json.dump(project_info, f, indent=4)

print("Project metadata saved!")

import os

for file in [
    "lightgbm_chess_model.pkl",
    "project_metadata.json",
    "train_with_all_features.csv"
]:
    print(file, "EXISTS" if os.path.exists(file) else "MISSING")

#%%
import pandas as pd
import numpy as np

results = pd.DataFrame({
    "actual_elo": np.array(y_val),
    "predicted_elo": predictions
})

results["absolute_error"] = abs(
    results["actual_elo"] - results["predicted_elo"]
)

bins = range(800, 1901, 100)

results["elo_range"] = pd.cut(
    results["actual_elo"],
    bins=bins,
    right=False
)

error_analysis = results.groupby(
    "elo_range", observed=False
).agg(
    games=("absolute_error", "count"),
    MAE=("absolute_error", "mean"),
    median_error=("absolute_error", "median")
).round(2)

print(error_analysis)


#%%
results["error"] = (
    results["predicted_elo"] - results["actual_elo"]
)

bias_analysis = results.groupby(
    "elo_range", observed=False
).agg(
    actual_mean=("actual_elo", "mean"),
    predicted_mean=("predicted_elo", "mean"),
    mean_error=("error", "mean"),
    MAE=("absolute_error", "mean")
).round(2)

print(bias_analysis)
# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.hist(
    df["mean_elo"],
    bins=50,
    edgecolor="black"
)

plt.xlabel("Mean Elo")
plt.ylabel("Number of Games")
plt.title("Distribution of Mean Elo")
plt.grid(alpha=0.2)

plt.show()
#%%
from sklearn.model_selection import train_test_split

# Recreate the original split
X = df[features].copy()
y = df["mean_elo"].copy()

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Calculate boundaries using training data only
q33 = y_train.quantile(0.3333)
q67 = y_train.quantile(0.6667)

print("Beginner upper boundary:", q33)
print("Intermediate upper boundary:", q67)

print("\nTraining Elo distribution:")
print(y_train.describe())
# %%
import numpy as np

def classify_elo(elo):
    if elo < q33:
        return 0
    elif elo < q67:
        return 1
    else:
        return 2

y_train_class = y_train.apply(classify_elo)
y_val_class = y_val.apply(classify_elo)

class_names = {
    0: "Beginner",
    1: "Intermediate",
    2: "Advanced"
}

print("TRAINING DISTRIBUTION")
print(y_train_class.map(class_names).value_counts())

print("\nVALIDATION DISTRIBUTION")
print(y_val_class.map(class_names).value_counts())
# %%
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Build classifier
classifier = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        C=1.0
    )
)

# Train
classifier.fit(X_train, y_train_class)

# Predict
class_predictions = classifier.predict(X_val)

# Evaluate
print("Classification Accuracy:",
      accuracy_score(y_val_class, class_predictions))

print("\nClassification Report:")
print(classification_report(
    y_val_class,
    class_predictions,
    target_names=["Beginner", "Intermediate", "Advanced"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val_class, class_predictions))
# %%
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

classifier_lgb = LGBMClassifier(
    objective="multiclass",
    num_class=3,
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=50,
    colsample_bytree=0.9,
    reg_alpha=0.1,
    reg_lambda=2,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

classifier_lgb.fit(X_train, y_train_class)

class_predictions_lgb = classifier_lgb.predict(X_val)

print("Accuracy:",
      accuracy_score(y_val_class, class_predictions_lgb))

print("\nClassification Report:")
print(classification_report(
    y_val_class,
    class_predictions_lgb,
    target_names=["Beginner", "Intermediate", "Advanced"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val_class, class_predictions_lgb))
# %%
probabilities = classifier_lgb.predict_proba(X_val)

probability_analysis = pd.DataFrame({
    "actual_class": y_val_class.to_numpy(),
    "predicted_class": class_predictions_lgb,
    "beginner_probability": probabilities[:, 0],
    "intermediate_probability": probabilities[:, 1],
    "advanced_probability": probabilities[:, 2]
})

print(probability_analysis.head(10).round(3))
# %%
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error

specialist_models = {}

for class_id, class_name in {
    0: "Beginner",
    1: "Intermediate",
    2: "Advanced"
}.items():

    # Select training and validation samples
    train_mask = y_train_class == class_id
    val_mask = y_val_class == class_id

    X_tr = X_train.loc[train_mask]
    y_tr = y_train.loc[train_mask]

    X_v = X_val.loc[val_mask]
    y_v = y_val.loc[val_mask]

    # Train specialist
    specialist = LGBMRegressor(
        objective="regression_l1",
        n_estimators=16000,
        learning_rate=0.0153,
        num_leaves=98,
        max_depth=13,
        min_child_samples=95,
        colsample_bytree=0.958,
        reg_alpha=0.0976,
        reg_lambda=4.068,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )

    specialist.fit(
        X_tr,
        y_tr,
        eval_set=[(X_v, y_v)],
        eval_metric="mae",
        callbacks=[
            lgb.early_stopping(800, verbose=False),
            lgb.log_evaluation(500)
        ]
    )

    specialist_models[class_name] = specialist

    predictions_specialist = specialist.predict(
        X_v,
        num_iteration=specialist.best_iteration_
    )

    mae = mean_absolute_error(y_v, predictions_specialist)

    print(
        f"{class_name}: MAE = {mae:.4f}, "
        f"Best iteration = {specialist.best_iteration_}"
    )
# %%
import numpy as np
from sklearn.metrics import mean_absolute_error

# Get predictions from all three specialists for every validation row
pred_beginner = specialist_models["Beginner"].predict(
    X_val, num_iteration=specialist_models["Beginner"].best_iteration_
)

pred_intermediate = specialist_models["Intermediate"].predict(
    X_val, num_iteration=specialist_models["Intermediate"].best_iteration_
)

pred_advanced = specialist_models["Advanced"].predict(
    X_val, num_iteration=specialist_models["Advanced"].best_iteration_
)

# 1. Hard routing: use the specialist selected by the classifier
specialist_predictions = np.column_stack([
    pred_beginner,
    pred_intermediate,
    pred_advanced
])

hard_predictions = specialist_predictions[
    np.arange(len(X_val)),
    class_predictions_lgb
]

# 2. Soft routing: probability-weighted average
soft_predictions = (
    probabilities[:, 0] * pred_beginner
    + probabilities[:, 1] * pred_intermediate
    + probabilities[:, 2] * pred_advanced
)

# Evaluate both methods
print("Hard Routing MAE:", mean_absolute_error(y_val, hard_predictions))
print("Soft Routing MAE:", mean_absolute_error(y_val, soft_predictions))
print("Baseline MAE:    181.861")
# %%
import numpy as np
import pandas as pd

# Define Elo boundaries
elo_bins = [800, 900, 1000, 1100, 1200, 1300,
            1400, 1500, 1600, 1700, 1801]

class_names = [
    "800-899", "900-999", "1000-1099",
    "1100-1199", "1200-1299", "1300-1399",
    "1400-1499", "1500-1599", "1600-1699",
    "1700-1800"
]

# Convert Elo ratings into class labels
y_train_10 = pd.cut(
    y_train, bins=elo_bins, labels=False,
    right=False, include_lowest=True
)

y_val_10 = pd.cut(
    y_val, bins=elo_bins, labels=False,
    right=False, include_lowest=True
)

# Display class distribution
distribution = pd.DataFrame({
    "Class": class_names,
    "Training samples": y_train_10.value_counts().sort_index().values,
    "Validation samples": y_val_10.value_counts().sort_index().values
})

print(distribution.to_string(index=False))
# %%
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

classifier_10 = LGBMClassifier(
    objective="multiclass",
    num_class=10,
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=50,
    colsample_bytree=0.9,
    reg_alpha=0.1,
    reg_lambda=2,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

classifier_10.fit(
    X_train,
    y_train_10,
    eval_set=[(X_val, y_val_10)],
    eval_metric="multi_logloss"
)

# Predictions
class_predictions_10 = classifier_10.predict(X_val)

# Evaluation
print("Classification Accuracy:",
      accuracy_score(y_val_10, class_predictions_10))

print("\nClassification Report:")
print(classification_report(
    y_val_10,
    class_predictions_10,
    target_names=class_names
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val_10, class_predictions_10))


# %%
thresholds = np.arange(900, 1800, 100)

Y_train_ordinal = np.column_stack([
    (y_train >= threshold).astype(int)
    for threshold in thresholds
])

Y_val_ordinal = np.column_stack([
    (y_val >= threshold).astype(int)
    for threshold in thresholds
])

print("Training shape:", Y_train_ordinal.shape)
print("Validation shape:", Y_val_ordinal.shape)

print("\nThreshold positive rates:")
for i, threshold in enumerate(thresholds):
    print(
        f"Elo >= {threshold}: "
        f"{Y_train_ordinal[:, i].mean():.3f}"
    )
# %%
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

ordinal_models = []
ordinal_auc = []

for i, threshold in enumerate(tqdm(thresholds, desc="Training classifiers")):

    clf = LGBMClassifier(
        objective="binary",
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=50,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=2,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    )

    clf.fit(X_train, Y_train_ordinal[:, i])

    probabilities_i = clf.predict_proba(X_val)[:, 1]

    auc = roc_auc_score(
        Y_val_ordinal[:, i],
        probabilities_i
    )

    ordinal_models.append(clf)
    ordinal_auc.append(auc)

    print(f"Elo >= {threshold}: AUC = {auc:.4f}")

print("\nMean AUC:", np.mean(ordinal_auc))
# %%
# Get probabilities from all 9 ordinal models
ordinal_probabilities = np.column_stack([
    clf.predict_proba(X_val)[:, 1]
    for clf in ordinal_models
])

# Ensure probabilities are monotonically decreasing
ordinal_probabilities = np.minimum.accumulate(
    ordinal_probabilities, axis=1
)

# Convert probabilities into continuous Elo predictions
ordinal_predictions = (
    800 + 100 * ordinal_probabilities.sum(axis=1)
)

# Evaluate
ordinal_mae = mean_absolute_error(
    y_val, ordinal_predictions
)

print("Ordinal Model MAE:", ordinal_mae)
print("Original Baseline MAE: 181.861")
# %%
ordinal_results = pd.DataFrame({
    "actual": y_val.to_numpy(),
    "predicted": ordinal_predictions
})

ordinal_results["error"] = (
    ordinal_results["predicted"] - ordinal_results["actual"]
)

ordinal_results["elo_range"] = pd.cut(
    ordinal_results["actual"],
    bins=[800, 900, 1000, 1100, 1200, 1300,
          1400, 1500, 1600, 1700, 1801],
    right=False
)

analysis = ordinal_results.groupby(
    "elo_range", observed=True
).agg(
    games=("error", "count"),
    mean_error=("error", "mean"),
    MAE=("error", lambda x: x.abs().mean())
)

print(analysis.round(2))
# %%
# Use training data only
analysis_df = X_train.copy()
analysis_df["elo"] = y_train

beginner = analysis_df[
    analysis_df["elo"].between(800, 999)
]

advanced = analysis_df[
    analysis_df["elo"].between(1600, 1800)
]

comparison = pd.DataFrame({
    "Beginner Mean": beginner[features].mean(),
    "Advanced Mean": advanced[features].mean()
})

comparison["Absolute Difference"] = (
    comparison["Advanced Mean"] -
    comparison["Beginner Mean"]
).abs()

comparison = comparison.sort_values(
    "Absolute Difference", ascending=False
)

print(comparison.head(25).round(3))
# %%
import numpy as np
import pandas as pd

beginner_mean = beginner[features].mean()
advanced_mean = advanced[features].mean()

beginner_std = beginner[features].std()
advanced_std = advanced[features].std()

pooled_std = np.sqrt(
    (beginner_std**2 + advanced_std**2) / 2
)

cohens_d = (
    advanced_mean - beginner_mean
) / pooled_std.replace(0, np.nan)

feature_separation = pd.DataFrame({
    "Beginner Mean": beginner_mean,
    "Advanced Mean": advanced_mean,
    "Cohens d": cohens_d
})

feature_separation["Abs d"] = (
    feature_separation["Cohens d"].abs()
)

feature_separation = feature_separation.sort_values(
    "Abs d", ascending=False
)

print(feature_separation.head(25).round(3))
# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(9, 5))

plt.scatter(
    y_train,
    X_train["avg_material_advantage"],
    alpha=0.08,
    s=5
)

plt.xlabel("Mean Elo")
plt.ylabel("Average Material Advantage")
plt.title("Average Material Advantage vs Mean Elo")
plt.grid(alpha=0.2)
plt.show()
# %%
# Correlation with Elo
pearson = X_train["avg_material_advantage"].corr(
    y_train, method="pearson"
)

spearman = X_train["avg_material_advantage"].corr(
    y_train, method="spearman"
)

print(f"Pearson correlation:  {pearson:.4f}")
print(f"Spearman correlation: {spearman:.4f}")

# Average feature value across Elo intervals
correlation_df = pd.DataFrame({
    "elo": y_train,
    "material_advantage": X_train["avg_material_advantage"]
})

correlation_df["elo_range"] = pd.cut(
    correlation_df["elo"],
    bins=range(800, 1901, 100),
    right=False
)

print("\nMaterial advantage by Elo:")
print(
    correlation_df.groupby("elo_range", observed=True)
    ["material_advantage"]
    .agg(["mean", "median", "std"])
    .round(3)
)
# %%
# Align individual targets with the existing train-validation split

y_white_train = df.loc[X_train.index, "white_elo"]
y_white_val = df.loc[X_val.index, "white_elo"]

y_black_train = df.loc[X_train.index, "black_elo"]
y_black_val = df.loc[X_val.index, "black_elo"]

# Check target integrity
print("White training:", y_white_train.shape)
print("White validation:", y_white_val.shape)

print("Black training:", y_black_train.shape)
print("Black validation:", y_black_val.shape)

print("\nMissing values:")
print("White:", y_white_train.isna().sum() + y_white_val.isna().sum())
print("Black:", y_black_train.isna().sum() + y_black_val.isna().sum())

print("\nTarget correlations:")
print(df[["white_elo", "black_elo"]].corr())
# %%
import lightgbm as lgb
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error

params = {
    "objective": "regression_l1",
    "n_estimators": 16000,
    "learning_rate": 0.0153,
    "num_leaves": 98,
    "max_depth": 13,
    "min_child_samples": 95,
    "colsample_bytree": 0.958,
    "reg_alpha": 0.0976,
    "reg_lambda": 4.068,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1
}

# White Elo model
white_model = LGBMRegressor(**params)

print("Training White Elo model...")

white_model.fit(
    X_train,
    y_white_train,
    eval_set=[(X_val, y_white_val)],
    eval_metric="mae",
    callbacks=[
        lgb.early_stopping(800),
        lgb.log_evaluation(500)
    ]
)

# Black Elo model
black_model = LGBMRegressor(**params)

print("\nTraining Black Elo model...")

black_model.fit(
    X_train,
    y_black_train,
    eval_set=[(X_val, y_black_val)],
    eval_metric="mae",
    callbacks=[
        lgb.early_stopping(800),
        lgb.log_evaluation(500)
    ]
)

# Predictions
white_predictions = white_model.predict(
    X_val, num_iteration=white_model.best_iteration_
)

black_predictions = black_model.predict(
    X_val, num_iteration=black_model.best_iteration_
)

# Evaluation
white_mae = mean_absolute_error(y_white_val, white_predictions)
black_mae = mean_absolute_error(y_black_val, black_predictions)

combined_mae = (
    white_mae + black_mae
) / 2

print("\n========== RESULTS ==========")
print(f"White Elo MAE: {white_mae:.4f}")
print(f"Black Elo MAE: {black_mae:.4f}")
print(f"Combined MAE:  {combined_mae:.4f}")
# %%
# Average the individual Elo predictions
combined_predictions = (
    white_predictions + black_predictions
) / 2

# Evaluate against actual mean Elo
combined_mean_mae = mean_absolute_error(
    y_val,
    combined_predictions
)

print("White Elo MAE:", white_mae)
print("Black Elo MAE:", black_mae)

print("Combined Mean Elo MAE:", combined_mean_mae)
print("Previous Best Mean Elo MAE: 181.861")
# %%
import re
import chess
import pandas as pd
from tqdm.auto import tqdm

UCI = re.compile(r"\b[a-h][1-8][a-h][1-8][qrbn]?\b")

def missed_mates(moves_uci):
    board = chess.Board()

    missed = {
        "white_missed_mate": 0,
        "black_missed_mate": 0
    }

    for text in UCI.findall(str(moves_uci)):
        move = chess.Move.from_uci(text)

        if move not in board.legal_moves:
            break

        side = "white" if board.turn else "black"

        # Check whether a checkmate was available
        mate_available = False

        for candidate in board.legal_moves:
            if board.gives_check(candidate):
                board.push(candidate)
                is_mate = board.is_checkmate()
                board.pop()

                if is_mate:
                    mate_available = True
                    break

        if mate_available and not board.gives_check(move):
            missed[f"{side}_missed_mate"] += 1
        elif mate_available:
            board.push(move)
            if not board.is_checkmate():
                missed[f"{side}_missed_mate"] += 1
            board.pop()

        board.push(move)

    return missed


# Extract from the original game moves
train_mates = pd.DataFrame(
    [missed_mates(m) for m in tqdm(df.loc[X_train.index, "moves_uci"])],
    index=X_train.index
)

val_mates = pd.DataFrame(
    [missed_mates(m) for m in tqdm(df.loc[X_val.index, "moves_uci"])],
    index=X_val.index
)

print("Train:", train_mates.shape)
print("Validation:", val_mates.shape)
# %%
print("Training missed-mate statistics:")
print(train_mates.describe())

print("\nTraining non-zero counts:")
print((train_mates > 0).sum())

print("\nValidation non-zero counts:")
print((val_mates > 0).sum())







# %%
new_features = [
    "white_missed_mate",
    "black_missed_mate"
]

X_train = X_train.join(train_mates[new_features])
X_val = X_val.join(val_mates[new_features])

features = list(X_train.columns)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Total features:", len(features))
print("Missing values:", X_train.isna().sum().sum() + X_val.isna().sum().sum())
# %%
def opening_text(moves_uci):
    return " ".join(UCI.findall(str(moves_uci))[:16])

train_moves = df.loc[X_train.index, "moves_uci"]
val_moves = df.loc[X_val.index, "moves_uci"]

train_opening_text = train_moves.map(opening_text)
val_opening_text = val_moves.map(opening_text)

print("Training opening sequences:", len(train_opening_text))
print("Validation opening sequences:", len(val_opening_text))
print("\nSample opening:", train_opening_text.iloc[0])
# %%
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

tfidf = TfidfVectorizer(
    token_pattern=r"\S+",
    ngram_range=(1, 3),
    min_df=20
)

train_tfidf = tfidf.fit_transform(train_opening_text)
val_tfidf = tfidf.transform(val_opening_text)

svd = TruncatedSVD(
    n_components=30,
    random_state=42
)

train_open = svd.fit_transform(train_tfidf)
val_open = svd.transform(val_tfidf)

print("Training opening features:", train_open.shape)
print("Validation opening features:", val_open.shape)
print("Explained variance:", svd.explained_variance_ratio_.sum())
# %%
opening_columns = [f"opening_svd_{i+1}" for i in range(30)]

train_open_df = pd.DataFrame(
    train_open,
    columns=opening_columns,
    index=X_train.index
)

val_open_df = pd.DataFrame(
    val_open,
    columns=opening_columns,
    index=X_val.index
)

X_train = X_train.join(train_open_df)
X_val = X_val.join(val_open_df)

features = list(X_train.columns)

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Total features:", len(features))

print(
    "Missing values:",
    X_train.isna().sum().sum() + X_val.isna().sum().sum()
)
# %%
print("Missed-mate features:")
print([c for c in X_train.columns if "missed_mate" in c])

print("\nOpening features:", sum(c.startswith("opening_svd_") for c in features))
print("Duplicate feature names:", X_train.columns.duplicated().sum())
print("Feature order matches:", list(X_train.columns) == list(X_val.columns))

#%%
import numpy as np
from tqdm.auto import tqdm
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb

def calculate_weights(y):
    bins = np.floor((y - y.min()) / 100).astype(int)
    counts = np.bincount(bins)

    weights = 1 / np.sqrt(counts[bins])
    return weights / weights.mean()


white_weights = calculate_weights(y_white_train)
black_weights = calculate_weights(y_black_train)

white_model = clone(model)
black_model = clone(model)

# Progress bar for White model
with tqdm(total=white_model.n_estimators, desc="Training White") as pbar:
    white_model.fit(
        X_train,
        y_white_train,
        sample_weight=white_weights,
        callbacks=[lgb.log_evaluation(0),
                   lgb.callback.record_evaluation({})]
    )

# Progress bar for Black model
with tqdm(total=black_model.n_estimators, desc="Training Black") as pbar:
    black_model.fit(
        X_train,
        y_black_train,
        sample_weight=black_weights,
        callbacks=[lgb.log_evaluation(0)]
    )

white_predictions = white_model.predict(X_val)
black_predictions = black_model.predict(X_val)

print("White Elo MAE:",
      mean_absolute_error(y_white_val, white_predictions))

print("Black Elo MAE:",
      mean_absolute_error(y_black_val, black_predictions))# %%

# %%
mean_predictions = (
    white_predictions + black_predictions
) / 2

print(
    "Combined Mean Elo MAE:",
    mean_absolute_error(y_val, mean_predictions)
)
# %%
import joblib
import json

checkpoint = {
    "white_model": white_model,
    "black_model": black_model,
    "tfidf": tfidf,
    "svd": svd,
    "features": features,
    "white_mae": 175.05701831544906,
    "black_mae": 175.12528005179797,
    "combined_mae": 174.3594823073555
}

joblib.dump(checkpoint, "best_white_black_checkpoint.pkl")

print("Checkpoint saved successfully!")
# %%
import pandas as pd
import numpy as np

def analyze_errors(y_true, y_pred, name):
    results = pd.DataFrame({
        "Actual_Elo": np.asarray(y_true),
        "Predicted_Elo": np.asarray(y_pred)
    })

    results["Error"] = (
        results["Predicted_Elo"] - results["Actual_Elo"]
    )

    results["Absolute_Error"] = results["Error"].abs()

    results["Elo_Range"] = (
        (results["Actual_Elo"] // 100) * 100
    ).astype(int)

    summary = results.groupby("Elo_Range").agg(
        Games=("Error", "count"),
        MAE=("Absolute_Error", "mean"),
        Mean_Error=("Error", "mean"),
        Median_Error=("Error", "median")
    ).reset_index()

    summary["Error_Contribution_%"] = (
        summary["MAE"] * summary["Games"]
        / (summary["MAE"] * summary["Games"]).sum()
        * 100
    )

    print(f"\n{'='*65}")
    print(f"{name} ERROR ANALYSIS")
    print(f"{'='*65}")

    print(summary.round(2).to_string(index=False))

    print("\nWorst Elo range:")
    print(summary.loc[summary["MAE"].idxmax()].round(2))

    return summary


white_analysis = analyze_errors(
    y_white_val,
    white_predictions,
    "WHITE"
)

black_analysis = analyze_errors(
    y_black_val,
    black_predictions,
    "BLACK"
)

mean_analysis = analyze_errors(
    y_val,
    mean_predictions,
    "COMBINED MEAN"
)
# %%
for side in ["white", "black"]:
    elo = df.loc[X_train.index, f"{side}_elo"]
    prov = df.loc[X_train.index, f"{side}_elo_provisional"]
    print(side, "\n", prov.groupby((elo // 100) * 100).agg(["count", "mean"]))
# %%
white_model.fit(
    X_train, y_white_train,
    eval_set=[(X_val, y_white_val)], eval_metric="mae",
    callbacks=[lgb.early_stopping(1200), lgb.log_evaluation(500), ]
)
# same for black_model
# %%
for X in (X_train, X_val):
    tc = df.loc[X.index, "time_control"]
    X["time_category_Rapid"] = (tc == "Rapid").astype(int)
    X["time_category_Classical"] = (tc == "Classic").astype(int)
    X["time_category_Unknown"] = (tc == "Unknown").astype(int)

print(X_train.filter(like="time_category").sum())

for m, y_tr, y_v in [(white_model, y_white_train, y_white_val),
                     (black_model, y_black_train, y_black_val)]:
    m.fit(X_train, y_tr,
          eval_set=[(X_val, y_v)], eval_metric="mae",
          callbacks=[lgb.early_stopping(800), lgb.log_evaluation(500)])
    print("MAE:", mean_absolute_error(y_v, m.predict(X_val)))
# %%
joblib.dump({"white_model": white_model, "black_model": black_model,
             "tfidf": tfidf, "svd": svd, "features": list(X_train.columns),
             "white_mae": 173.831, "black_mae": 173.597},
            "checkpoint_173.pkl")
# %%


from sklearn.base import clone

center = y_train.median()
half = np.arange(len(X_val)) % 2 == 0        # tune on one half, check on the other

def scores(y, p):
    err = np.abs(y - p)
    mid = (y >= 1000) & (y < 1600)
    return err[mid].mean(), err[~mid].mean(), err.mean()   # middle, extremes, all

for name, base_model, y_tr, y_v in [
        ("White", white_model, y_white_train, y_white_val),
        ("Black", black_model, y_black_train, y_black_val)]:

    weights = 1 + 2 * ((y_tr - center).abs() / 500) ** 2    # favour the ends
    expert = clone(base_model)
    expert.fit(X_train, y_tr, sample_weight=weights,
               eval_set=[(X_val, y_v)], eval_metric="mae",
               callbacks=[lgb.early_stopping(800, verbose=False)])

    base, ext = base_model.predict(X_val), expert.predict(X_val)
    y = y_v.to_numpy()

    def blend(start, k):
        ramp = np.clip((np.abs(base - center) - start) / 150, 0, 1)
        return base + k * ramp * (ext - base)

    base_mid = scores(y[half], base[half])[0]
    options = [(s, k) for s in (50, 100, 150, 200, 250)
               for k in np.arange(0, 1.01, 0.1)
               if scores(y[half], blend(s, k)[half])[0] <= base_mid + 0.5]
    start, k = min(options, key=lambda o: scores(y[half], blend(*o)[half])[1])

    print(name, "start:", start, "k:", round(k, 1))
    print("  current (middle, extremes, all):", np.round(scores(y[~half], base[~half]), 2))
    print("  blended (middle, extremes, all):", np.round(scores(y[~half], blend(start, k)[~half]), 2))
# %%

import numpy as np, torch, torch.nn as nn

vocab = {}
for s in df.loc[X_train.index, "moves_uci"]:
    for t in s.split():
        vocab.setdefault(t, len(vocab) + 2)    # 0 = padding, 1 = unseen move

def encode(idx, max_len=150):
    out = np.zeros((len(idx), max_len), dtype=np.int64)
    for i, s in enumerate(df.loc[idx, "moves_uci"]):
        ids = [vocab.get(t, 1) for t in s.split()[:max_len]]
        out[i, :len(ids)] = ids
    return torch.from_numpy(out)

Xtr, Xva = encode(X_train.index), encode(X_val.index)
ytr = np.column_stack([y_white_train, y_black_train])
yva = np.column_stack([y_white_val, y_black_val])
mu, sd = ytr.mean(), ytr.std()
ytr_t = torch.tensor((ytr - mu) / sd, dtype=torch.float32)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab) + 2, 64, padding_idx=0)
        self.gru = nn.GRU(64, 128, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(513, 128), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(128, 2))
    def forward(self, x):
        mask = (x > 0).unsqueeze(-1)
        length = mask.sum(1).clamp(min=1)
        h, _ = self.gru(self.emb(x))
        avg = (h * mask).sum(1) / length
        mx = h.masked_fill(~mask, -1e4).max(1).values
        return self.head(torch.cat([avg, mx, length / 150], dim=1))

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using", device)
net = Net().to(device)
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
best = np.inf

for epoch in range(12):
    net.train()
    for b in torch.randperm(len(Xtr)).split(256):
        loss = nn.functional.l1_loss(net(Xtr[b].to(device)), ytr_t[b].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(x.to(device)).cpu() for x in Xva.split(512)]).numpy() * sd + mu
    mae = np.abs(pred - yva).mean()
    print(epoch + 1, round(mae, 2))
    if mae < best:
        best, nn_pred = mae, pred

# %%
lgbm_pred = np.column_stack([white_model.predict(X_val), black_model.predict(X_val)])
half = np.arange(len(X_val)) % 2 == 0

def mae_at(w, rows):
    return np.abs((1 - w) * lgbm_pred[rows] + w * nn_pred[rows] - yva[rows]).mean()

w = min(np.linspace(0, 1, 21), key=lambda w: mae_at(w, half))
print("NN weight:", w, "LGBM:", mae_at(0, ~half), "blend:", mae_at(w, ~half))

#%%
lgbm_pred = np.column_stack([white_model.predict(X_val), black_model.predict(X_val)])
half = np.arange(len(X_val)) % 2 == 0

def mae_at(w, rows):
    return np.abs((1 - w) * lgbm_pred[rows] + w * nn_pred[rows] - yva[rows]).mean()

w = min(np.linspace(0, 1, 21), key=lambda w: mae_at(w, half))
print("NN weight:", w, "LGBM:", mae_at(0, ~half), "blend:", mae_at(w, ~half))
# %%
torch.save({"model": net.state_dict(), "vocab": vocab, "mu": mu, "sd": sd},
           "gru_164.pt")
# %%
np.save("nn_val_pred.npy", nn_pred)
# %%
torch.save({"model": net.state_dict(), "vocab": vocab, "mu": mu, "sd": sd},
           "gru_best.pt")
# %%
final = (1 - w) * lgbm_pred + w * nn_pred
y, p = yva[~half], final[~half]
base = lgbm_pred[~half]
mid = (y >= 1000) & (y < 1600)

for name, m in [("Middle", mid), ("Extremes", ~mid)]:
    print(name, "LGBM:", round(np.abs(y[m] - base[m]).mean(), 2),
          "blend:", round(np.abs(y[m] - p[m]).mean(), 2))
# %%

import numpy as np

# Actual mean Elo
actual_mean = (
    np.asarray(yva)[:, 0] +
    np.asarray(yva)[:, 1]
) / 2

# Mean predictions from both models
lgbm_mean = lgbm_pred.mean(axis=1)
nn_mean = nn_pred.mean(axis=1)

# Same alternating split used by Claude
half = np.arange(len(actual_mean)) % 2 == 0

# Search for the best weight on the first half
weights = np.linspace(0, 1, 101)

best_w = min(
    weights,
    key=lambda w: np.mean(
        np.abs(
            (1 - w) * lgbm_mean[half]
            + w * nn_mean[half]
            - actual_mean[half]
        )
    )
)

# Evaluate on the other half
blended_mean = (
    (1 - best_w) * lgbm_mean
    + best_w * nn_mean
)

print("Optimal NN weight:", best_w)
print("LGBM weight:", 1 - best_w)

print("\nWeight selection half:")
print("LGBM MAE:", np.mean(np.abs(
    lgbm_mean[half] - actual_mean[half]
)))
print("NN MAE:", np.mean(np.abs(
    nn_mean[half] - actual_mean[half]
)))
print("Blend MAE:", np.mean(np.abs(
    blended_mean[half] - actual_mean[half]
)))

print("\nEvaluation half:")
print("LGBM MAE:", np.mean(np.abs(
    lgbm_mean[~half] - actual_mean[~half]
)))
print("NN MAE:", np.mean(np.abs(
    nn_mean[~half] - actual_mean[~half]
)))
print("Blend MAE:", np.mean(np.abs(
    blended_mean[~half] - actual_mean[~half]
)))

# %%

import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error

# Mean Elo targets
y_train_mean = (
    np.asarray(y_white_train) +
    np.asarray(y_black_train)
) / 2

y_val_mean = (
    np.asarray(y_white_val) +
    np.asarray(y_black_val)
) / 2

# Initialize CatBoost
cat_model = CatBoostRegressor(
    iterations=10000,
    learning_rate=0.03,
    depth=8,
    loss_function="MAE",
    eval_metric="MAE",
    random_seed=42,
    verbose=200,
    task_type="CPU",
    thread_count=-1,
    early_stopping_rounds=500
)

# Train
cat_model.fit(
    X_train,
    y_train_mean,
    eval_set=(X_val, y_val_mean),
    use_best_model=True
)

# Predict
cat_predictions = cat_model.predict(X_val)

# Evaluate
cat_mae = mean_absolute_error(
    y_val_mean,
    cat_predictions
)

print("\nBest iteration:", cat_model.best_iteration_)
print("CatBoost MAE:", cat_mae)

# %%

import numpy as np
import pandas as pd

actual = np.asarray(y_val_mean)

model_predictions = {
    "LightGBM": lgbm_mean,
    "GRU": nn_mean,
    "CatBoost": cat_predictions
}

# Individual MAE
for name, pred in model_predictions.items():
    print(
        f"{name} MAE:",
        round(np.mean(np.abs(actual - pred)), 4)
    )

# Pairwise error correlations
errors = pd.DataFrame({
    name: actual - pred
    for name, pred in model_predictions.items()
})

print("\nError correlation:")
display(errors.corr())

# Prediction correlations
print("\nPrediction correlation:")
display(pd.DataFrame(model_predictions).corr())

# %%

import numpy as np

actual = np.asarray(y_val_mean)

# Combine predictions
preds = np.column_stack([
    lgbm_mean,
    nn_mean,
    cat_predictions
])

# Alternating validation split
half = np.arange(len(actual)) % 2 == 0

# Search weights in increments of 0.02
weight_values = np.linspace(0, 1, 51)

best_mae = np.inf
best_weights = None

for wl in weight_values:
    for wn in weight_values:
        wc = 1 - wl - wn

        if wc < 0:
            continue

        weights = np.array([wl, wn, wc])
        blended = preds @ weights

        mae = np.mean(
            np.abs(actual[half] - blended[half])
        )

        if mae < best_mae:
            best_mae = mae
            best_weights = weights.copy()

# Final predictions
three_model_predictions = preds @ best_weights

# Two-model baseline, with its own optimized weight
best_two_mae = np.inf
best_two_weight = None

for w in weight_values:
    two_pred = (
        (1 - w) * lgbm_mean
        + w * nn_mean
    )

    mae = np.mean(
        np.abs(actual[half] - two_pred[half])
    )

    if mae < best_two_mae:
        best_two_mae = mae
        best_two_weight = w

two_model_predictions = (
    (1 - best_two_weight) * lgbm_mean
    + best_two_weight * nn_mean
)

# Results
print("THREE-MODEL ENSEMBLE")
print("LightGBM weight:", best_weights[0])
print("GRU weight:", best_weights[1])
print("CatBoost weight:", best_weights[2])

print("\nSelection half MAE:", round(best_mae, 4))
print("Evaluation half MAE:", round(
    np.mean(np.abs(
        actual[~half] -
        three_model_predictions[~half]
    )), 4
))

print("\nTWO-MODEL ENSEMBLE")
print("LightGBM weight:", 1 - best_two_weight)
print("GRU weight:", best_two_weight)

print("Selection half MAE:", round(best_two_mae, 4))
print("Evaluation half MAE:", round(
    np.mean(np.abs(
        actual[~half] -
        two_model_predictions[~half]
    )), 4
))

# %%

import pandas as pd
import numpy as np

actual = np.asarray(y_val_mean)

results = pd.DataFrame({
    "Actual_Elo": actual,
    "Two_Model_Error": np.abs(
        actual - two_model_predictions
    ),
    "Three_Model_Error": np.abs(
        actual - three_model_predictions
    )
})

results["Elo_Range"] = (
    (results["Actual_Elo"] // 100) * 100
).astype(int)

comparison = results.groupby("Elo_Range").agg(
    Samples=("Actual_Elo", "count"),
    Two_Model_MAE=("Two_Model_Error", "mean"),
    Three_Model_MAE=("Three_Model_Error", "mean")
)

comparison["Improvement"] = (
    comparison["Two_Model_MAE"]
    - comparison["Three_Model_MAE"]
)

display(comparison.round(2))

# %%
import pandas as pd
import numpy as np

actual = np.asarray(y_val_mean)

results = pd.DataFrame({
    "Actual_Elo": actual,
    "Two_Model_Prediction": two_model_predictions
})

results["Error"] = (
    results["Two_Model_Prediction"] - results["Actual_Elo"]
)

results["Elo_Range"] = (
    (results["Actual_Elo"] // 100) * 100
).astype(int)

bias_analysis = results.groupby("Elo_Range").agg(
    Samples=("Actual_Elo", "count"),
    Actual_Mean=("Actual_Elo", "mean"),
    Predicted_Mean=("Two_Model_Prediction", "mean"),
    Mean_Error=("Error", "mean"),
    MAE=("Error", lambda x: np.abs(x).mean())
)

display(bias_analysis.round(2))


# %%

# Find all columns related to provisional ratings
provisional_cols = [
    col for col in df.columns
    if "provisional" in col.lower()
]

print("Provisional-related columns:", provisional_cols)

# Inspect their distributions
for col in provisional_cols:
    print(f"\n--- {col} ---")
    print(df[col].value_counts(dropna=False))

print("In X_train:")
print([col for col in X_train.columns if "provisional" in col.lower()])
# %%
# Create a mask for games where BOTH ratings are established
non_provisional_mask = (
    (~df["white_elo_provisional"].astype(bool)) &
    (~df["black_elo_provisional"].astype(bool))
)

# Compare dataset sizes
print("Original rows:", len(df))
print("Non-provisional rows:", non_provisional_mask.sum())
print("Removed rows:", (~non_provisional_mask).sum())
print("Percentage retained:", round(non_provisional_mask.mean() * 100, 2), "%")

# Compare mean Elo distributions
df["mean_elo"] = (
    df["white_elo"] + df["black_elo"]
) / 2

print("\nOriginal mean Elo distribution:")
print(df["mean_elo"].describe().round(2))

print("\nNon-provisional mean Elo distribution:")
print(df.loc[non_provisional_mask, "mean_elo"].describe().round(2))

print("\nProvisional-related mean Elo distribution:")
print(df.loc[~non_provisional_mask, "mean_elo"].describe().round(2))
# %%
import pandas as pd
import numpy as np

temp = df.copy()

temp["mean_elo"] = (
    temp["white_elo"] + temp["black_elo"]
) / 2

temp["Elo_Range"] = (
    (temp["mean_elo"] // 100) * 100
).astype(int)

temp["Any_Provisional"] = (
    temp["white_elo_provisional"].astype(bool) |
    temp["black_elo_provisional"].astype(bool)
)

temp["Both_Provisional"] = (
    temp["white_elo_provisional"].astype(bool) &
    temp["black_elo_provisional"].astype(bool)
)

provisional_analysis = temp.groupby("Elo_Range").agg(
    Samples=("mean_elo", "count"),
    Any_Provisional=("Any_Provisional", "sum"),
    Both_Provisional=("Both_Provisional", "sum"),
    Mean_Elo=("mean_elo", "mean")
)

provisional_analysis["Any_Provisional_%"] = (
    provisional_analysis["Any_Provisional"] /
    provisional_analysis["Samples"] * 100
)

provisional_analysis["Both_Provisional_%"] = (
    provisional_analysis["Both_Provisional"] /
    provisional_analysis["Samples"] * 100
)

display(provisional_analysis.round(2))


# %%
import pandas as pd
import numpy as np

analysis = pd.DataFrame({
    "Actual_Elo": np.asarray(y_val_mean),
    "Prediction": np.asarray(two_model_predictions),
    "White_Provisional": df.loc[X_val.index, "white_elo_provisional"].astype(bool).values,
    "Black_Provisional": df.loc[X_val.index, "black_elo_provisional"].astype(bool).values
})

analysis["Any_Provisional"] = (
    analysis["White_Provisional"] |
    analysis["Black_Provisional"]
)

analysis["Error"] = (
    analysis["Prediction"] - analysis["Actual_Elo"]
)

analysis["Absolute_Error"] = analysis["Error"].abs()

analysis["Elo_Range"] = (
    (analysis["Actual_Elo"] // 100) * 100
).astype(int)

comparison = analysis.groupby(
    ["Elo_Range", "Any_Provisional"]
).agg(
    Samples=("Actual_Elo", "count"),
    MAE=("Absolute_Error", "mean"),
    Mean_Error=("Error", "mean")
).reset_index()

display(comparison.round(2))
# %%
import os
from datetime import datetime

# Create a backup folder
backup_dir = "chess_project_backups"
os.makedirs(backup_dir, exist_ok=True)

# Generate a timestamped filename
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
backup_path = os.path.join(
    backup_dir,
    f"df_backup_{timestamp}.pkl"
)

# Save the complete dataframe
df.to_pickle(backup_path)

print("Backup saved successfully!")
print("Location:", os.path.abspath(backup_path))
print("Shape:", df.shape)
print("Memory size (MB):", round(os.path.getsize(backup_path) / (1024**2), 2))
# %%
df_backup = pd.read_pickle(backup_path)

print("Original shape:", df.shape)
print("Backup shape:", df_backup.shape)
print("Dataframes identical:", df.equals(df_backup))
# %%
df["white_elo_provisional"] = (
    df["white_elo_provisional"].astype(int)
)

df["black_elo_provisional"] = (
    df["black_elo_provisional"].astype(int)
)

X_train_provisional = X_train.copy()
X_val_provisional = X_val.copy()

X_train_provisional["white_elo_provisional"] = (
    df.loc[X_train.index, "white_elo_provisional"]
)

X_train_provisional["black_elo_provisional"] = (
    df.loc[X_train.index, "black_elo_provisional"]
)

X_val_provisional["white_elo_provisional"] = (
    df.loc[X_val.index, "white_elo_provisional"]
)

X_val_provisional["black_elo_provisional"] = (
    df.loc[X_val.index, "black_elo_provisional"]
)
# %%
print("Training shape:", X_train_provisional.shape)
print("Validation shape:", X_val_provisional.shape)
print("Missing values:", X_train_provisional.isna().sum().sum()
      + X_val_provisional.isna().sum().sum())
# %%
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error

# Create a completely new model
lgb_provisional = lgb.LGBMRegressor(
    n_estimators=16000,
    learning_rate=0.015305744,
    num_leaves=98,
    max_depth=13,
    min_child_samples=95,
    colsample_bytree=0.95793094,
    reg_alpha=0.097611,
    reg_lambda=4.067909,
    objective="regression_l1",
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

# Train
lgb_provisional.fit(
    X_train_provisional,
    y_train,
    eval_set=[(X_val_provisional, y_val)],
    eval_metric="mae",
    callbacks=[
        lgb.early_stopping(800),
        lgb.log_evaluation(500)
    ]
)

# Predict
lgb_provisional_preds = lgb_provisional.predict(
    X_val_provisional,
    num_iteration=lgb_provisional.best_iteration_
)

# Evaluate
lgb_provisional_mae = mean_absolute_error(
    y_val,
    lgb_provisional_preds
)

print("\nBest iteration:", lgb_provisional.best_iteration_)
print("LightGBM with provisional features MAE:", lgb_provisional_mae)
# %%
importance = pd.DataFrame({
    "feature": lgb_provisional.feature_name_,
    "importance": lgb_provisional.feature_importances_
})

print(
    importance.sort_values(
        "importance", ascending=False
    ).head(20).to_string(index=False)
)

print("\nProvisional feature importance:")
print(
    importance[
        importance["feature"].str.contains("provisional")
    ].to_string(index=False)
)

# %%
import pandas as pd
import numpy as np

results = pd.DataFrame({
    "actual": y_val.values,
    "predicted": lgb_provisional_preds
})

results["error"] = (
    results["predicted"] - results["actual"]
)

results["elo_range"] = (
    (results["actual"] // 100) * 100
)

bias_analysis = results.groupby("elo_range").agg(
    samples=("actual", "count"),
    actual_mean=("actual", "mean"),
    predicted_mean=("predicted", "mean"),
    mean_error=("error", "mean"),
    MAE=("error", lambda x: np.abs(x).mean())
).round(2)

print(bias_analysis)
# %%
from sklearn.model_selection import KFold
from sklearn.base import clone

stage2_cols = [c for c in X_train.columns
               if c.startswith("opening_svd_") or "missed_mate" in c]
stage1_cols = [c for c in X_train.columns if c not in stage2_cols]
print("provisional in X:", [c for c in X_train.columns if "provisional" in c])

fast = dict(objective="regression_l1", n_estimators=3000, learning_rate=0.05,
            num_leaves=98, max_depth=13, min_child_samples=95,
            colsample_bytree=0.958, reg_alpha=0.0976, reg_lambda=4.068,
            random_state=42, n_jobs=-1, verbosity=-1)

def two_stage(y_tr, y_v, n_folds=5):
    oof = np.zeros(len(X_train))
    val_pred = np.zeros(len(X_val))
    for tr, te in KFold(n_folds, shuffle=True, random_state=42).split(X_train):
        m = lgb.LGBMRegressor(**fast).fit(X_train.iloc[tr][stage1_cols], y_tr.iloc[tr])
        oof[te] = m.predict(X_train.iloc[te][stage1_cols])
        val_pred += m.predict(X_val[stage1_cols]) / n_folds

    S2_tr = X_train[stage2_cols].assign(stage1=oof)
    S2_va = X_val[stage2_cols].assign(stage1=val_pred)

    s2 = lgb.LGBMRegressor(objective="regression_l1", n_estimators=600,
                           learning_rate=0.03, num_leaves=15, min_child_samples=200,
                           colsample_bytree=0.8, random_state=42, verbose=-1)
    s2.fit(S2_tr, y_tr - oof)                 # residual = actual - stage 1
    final = val_pred + s2.predict(S2_va)

    print("stage 1 MAE:", round(mean_absolute_error(y_v, val_pred), 2),
          "| final MAE:", round(mean_absolute_error(y_v, final), 2))
    return val_pred, final

w1, wf = two_stage(y_white_train, y_white_val)
b1, bf = two_stage(y_black_train, y_black_val)
# %%
for y_tr, y_v in [(y_white_train, y_white_val), (y_black_train, y_black_val)]:
    m = lgb.LGBMRegressor(**fast).fit(X_train, y_tr)
    print("all features, fast settings:", round(mean_absolute_error(y_v, m.predict(X_val)), 2))
# %%
import joblib
joblib.dump({
    "Xtr": X_train, "Xva": X_val,
    "mtr": df.loc[X_train.index, "moves_uci"].tolist(),
    "mva": df.loc[X_val.index, "moves_uci"].tolist(),
    "ytr": np.column_stack([y_white_train, y_black_train]),
    "yva": np.column_stack([y_white_val, y_black_val]),
}, "stack_data.pkl")



# %%
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

FOLDS, EPOCHS, N_ESTIMATORS = 5, 15, 3000  # quick test: 2, 1, 300

# Use in-memory variables instead of stack_data.pkl
Xtr, Xva = X_train, X_val
ytr = np.column_stack([y_white_train, y_black_train])
yva = np.column_stack([y_white_val, y_black_val])
d = {
    "mtr": df.loc[X_train.index, "moves_uci"].tolist(),
    "mva": df.loc[X_val.index, "moves_uci"].tolist(),
}

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using", device)

# ---------- move encoding ----------
vocab = {}
for s in d["mtr"]:
    for t in s.split():
        vocab.setdefault(t, len(vocab) + 2)

def encode(moves, max_len=150):
    out = np.zeros((len(moves), max_len), dtype=np.int64)
    for i, s in enumerate(moves):
        ids = [vocab.get(t, 1) for t in s.split()[:max_len]]
        out[i, :len(ids)] = ids
    return torch.from_numpy(out).to(device)

Mtr, Mva = encode(d["mtr"]), encode(d["mva"])
mu, sd = ytr.mean(), ytr.std()
Ytr = torch.tensor((ytr - mu) / sd, dtype=torch.float32, device=device)

# ---------- GRU ----------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab) + 2, 64, padding_idx=0)
        self.gru = nn.GRU(64, 128, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(513, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, 2)
        )

    def forward(self, x):
        mask = (x > 0).unsqueeze(-1)
        length = mask.sum(1).clamp(min=1)
        h, _ = self.gru(self.emb(x))
        avg = (h * mask).sum(1) / length
        mx = h.masked_fill(~mask, -1e4).max(1).values
        return self.head(torch.cat([avg, mx, length / 150], dim=1))

def train_gru(idx, seed):
    torch.manual_seed(seed)
    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = EPOCHS * int(np.ceil(len(idx) / 256))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    idx = torch.as_tensor(idx, device=device)
    for _ in range(EPOCHS):
        net.train()
        for b in idx[torch.randperm(len(idx), device=device)].split(256):
            loss = nn.functional.l1_loss(net(Mtr[b]), Ytr[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval()

@torch.no_grad()
def predict(net, M):
    return torch.cat([net(x) for x in M.split(512)]).cpu().numpy() * sd + mu

# ---------- out-of-fold predictions ----------
fast = dict(
    objective="regression_l1", n_estimators=N_ESTIMATORS, learning_rate=0.05,
    num_leaves=98, max_depth=13, min_child_samples=95,
    colsample_bytree=0.958, reg_alpha=0.0976, reg_lambda=4.068,
    random_state=42, n_jobs=-1, verbosity=-1
)

n = len(Xtr)
oof_lgb, oof_gru = np.zeros((n, 2)), np.zeros((n, 2))
val_lgb, val_gru = np.zeros((len(Xva), 2)), np.zeros((len(Xva), 2))
val_lgb_folds = np.zeros((FOLDS, len(Xva), 2))
val_gru_folds = np.zeros((FOLDS, len(Xva), 2))

for k, (tr, te) in enumerate(KFold(FOLDS, shuffle=True, random_state=42).split(Xtr)):
    t0 = time.time()
    for j in (0, 1):
        m = lgb.LGBMRegressor(**fast).fit(Xtr.iloc[tr], ytr[tr, j])
        oof_lgb[te, j] = m.predict(Xtr.iloc[te])
        fold_val_pred = m.predict(Xva)
        val_lgb_folds[k, :, j] = fold_val_pred
        val_lgb[:, j] += fold_val_pred / FOLDS

    net = train_gru(tr, seed=k)
    oof_gru[te] = predict(net, Mtr[torch.as_tensor(te, device=device)])
    fold_gru_val = predict(net, Mva)
    val_gru_folds[k] = fold_gru_val
    val_gru += fold_gru_val / FOLDS

    # Save per-fold checkpoint so a crash doesn't lose completed folds
    np.savez(
        f"fold_{k+1}_ckpt.npz",
        fold=k + 1,
        te_idx=te,
        oof_lgb_te=oof_lgb[te],
        oof_gru_te=oof_gru[te],
        val_lgb_fold=val_lgb_folds[k],
        val_gru_fold=val_gru_folds[k],
    )

    print(
        f"fold {k+1}/{FOLDS} done ({time.time() - t0:.1f}s) | OOF MAE  lgb:",
        round(np.abs(oof_lgb[te] - ytr[te]).mean(), 2),
        " gru:", round(np.abs(oof_gru[te] - ytr[te]).mean(), 2)
    )

# ---------- stacking ----------
extra = ["num_moves", "time_category_Rapid", "time_category_Classical", "time_category_Unknown"]
names = ["lgb_w", "lgb_b", "gru_w", "gru_b"]
S_tr = pd.DataFrame(np.hstack([oof_lgb, oof_gru]), columns=names, index=Xtr.index).join(Xtr[extra])
S_va = pd.DataFrame(np.hstack([val_lgb, val_gru]), columns=names, index=Xva.index).join(Xva[extra])

stack_val = np.zeros((len(Xva), 2))
for j in (0, 1):
    s = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=600, learning_rate=0.03,
        num_leaves=15, min_child_samples=200, colsample_bytree=0.8,
        random_state=42, verbosity=-1
    ).fit(S_tr, ytr[:, j])
    stack_val[:, j] = s.predict(S_va)

print("\nValidation MAE (White, Black):")
for label, p in [
    ("LightGBM", val_lgb),
    ("GRU", val_gru),
    ("50/50 average", (val_lgb + val_gru) / 2),
    ("STACKED", stack_val),
]:
    print(f"{label:14s}", [round(mean_absolute_error(yva[:, j], p[:, j]), 2) for j in (0, 1)])

np.savez(
    "stack_oof_val_preds.npz",
    oof_lgb=oof_lgb,
    oof_gru=oof_gru,
    val_lgb=val_lgb,
    val_gru=val_gru,
    stack_val=stack_val,
)
np.save("stack_val_pred.npy", stack_val)
import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU memory:",
          round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
          "GB")

import sys

print("Python version:", sys.version)
print("Python executable:", sys.executable)

import joblib
import os

checkpoint = {
    "df": df,
    "X_train": X_train,
    "X_val": X_val,
    "y_train": y_train,
    "y_val": y_val,
}

os.makedirs("checkpoints", exist_ok=True)

joblib.dump(
    checkpoint,
    "checkpoints/chess_project_state.pkl",
    compress=3
)

print("Project state saved successfully!")

#%%
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Not detected")
# %%
import joblib

checkpoint = joblib.load("checkpoints/chess_project_state.pkl")

df = checkpoint["df"]
X_train = checkpoint["X_train"]
X_val = checkpoint["X_val"]
y_train = checkpoint["y_train"]
y_val = checkpoint["y_val"]

print("Project state restored!")
print("DataFrame:", df.shape)
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("y_train:", y_train.shape)
print("y_val:", y_val.shape)
# %%
import torch
import numpy as np
import pandas as pd

print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

print("\nGPU memory:")
print(f"Total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")



# %%



import time
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb

from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

# ============================================================
# 1. CONFIGURATION
# ============================================================

FOLDS = 5
EPOCHS = 15
N_ESTIMATORS = 3000

BATCH_SIZE = 128
PRED_BATCH_SIZE = 256
MAX_LEN = 150

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    torch.backends.cudnn.benchmark = True

# ============================================================
# 2. PREPARE DATA
# ============================================================

Xtr, Xva = X_train, X_val

# Single target: mean Elo
ytr = np.asarray(y_train.loc[Xtr.index] if isinstance(y_train, pd.Series) else y_train).reshape(-1)
yva = np.asarray(y_val.loc[Xva.index] if isinstance(y_val, pd.Series) else y_val).reshape(-1)

d = {
    "mtr": df.loc[Xtr.index, "moves_uci"].tolist(),
    "mva": df.loc[Xva.index, "moves_uci"].tolist()
}

print("Training:", Xtr.shape, ytr.shape)
print("Validation:", Xva.shape, yva.shape)

# ============================================================
# 3. MOVE ENCODING
# ============================================================

print("\nBuilding vocabulary...")

vocab = {}

for s in d["mtr"]:
    for token in str(s).split():
        vocab.setdefault(token, len(vocab) + 2)

print("Vocabulary size:", len(vocab))

def encode(moves, max_len=MAX_LEN):

    out = np.zeros((len(moves), max_len), dtype=np.int64)

    for i, s in enumerate(moves):
        ids = [
            vocab.get(token, 1)
            for token in str(s).split()[:max_len]
        ]

        out[i, :len(ids)] = ids

    return torch.from_numpy(out)

# Keep sequences in system RAM, not GPU VRAM
Mtr = encode(d["mtr"])
Mva = encode(d["mva"])

mu = float(ytr.mean())
sd = float(ytr.std())

if sd == 0:
    raise ValueError("Target standard deviation is zero.")

Ytr = torch.tensor(
    (ytr - mu) / sd,
    dtype=torch.float32
)

print("Move tensors:", Mtr.shape, Mva.shape)

# ============================================================
# 4. GRU MODEL
# ============================================================

class Net(nn.Module):

    def __init__(self):

        super().__init__()

        self.emb = nn.Embedding(
            len(vocab) + 2,
            64,
            padding_idx=0
        )

        self.gru = nn.GRU(
            64,
            128,
            batch_first=True,
            bidirectional=True
        )

        self.head = nn.Sequential(
            nn.Linear(513, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x):

        mask = (x > 0).unsqueeze(-1)

        length = mask.sum(1).clamp(min=1)

        h, _ = self.gru(self.emb(x))

        avg = (h * mask).sum(1) / length

        mx = h.masked_fill(~mask, -1e4).max(1).values

        features = torch.cat(
            [avg, mx, length / MAX_LEN],
            dim=1
        )

        return self.head(features).squeeze(-1)


# ============================================================
# 5. GRU TRAINING
# ============================================================

def train_gru(idx, seed):

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    net = Net().to(device)

    opt = torch.optim.Adam(
        net.parameters(),
        lr=1e-3
    )

    steps = EPOCHS * int(np.ceil(len(idx) / BATCH_SIZE))

    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=2e-3,
        total_steps=steps
    )

    idx = torch.as_tensor(idx, dtype=torch.long)

    for epoch in range(EPOCHS):

        net.train()

        order = torch.randperm(len(idx))

        epoch_loss = 0.0
        batches = 0

        for b in idx[order].split(BATCH_SIZE):

            xb = Mtr[b].to(device, non_blocking=True)
            yb = Ytr[b].to(device, non_blocking=True)

            pred = net(xb)

            loss = nn.functional.l1_loss(pred, yb)

            opt.zero_grad(set_to_none=True)

            loss.backward()

            opt.step()
            sch.step()

            epoch_loss += loss.item()
            batches += 1

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch+1}/{EPOCHS} | "
                f"Loss: {epoch_loss / batches:.4f}"
            )

    return net.eval()


# ============================================================
# 6. GRU PREDICTION
# ============================================================

@torch.no_grad()
def predict(net, M):

    predictions = []

    for xb in M.split(PRED_BATCH_SIZE):

        xb = xb.to(device, non_blocking=True)

        pred = net(xb)

        predictions.append(pred.cpu().numpy())

    predictions = np.concatenate(predictions)

    return predictions * sd + mu


# ============================================================
# 7. LIGHTGBM CONFIGURATION
# ============================================================

fast = dict(

    objective="regression_l1",

    n_estimators=N_ESTIMATORS,
    learning_rate=0.05,

    num_leaves=98,
    max_depth=13,
    min_child_samples=95,

    colsample_bytree=0.958,

    reg_alpha=0.0976,
    reg_lambda=4.068,

    random_state=42,
    n_jobs=-1,
    verbosity=-1
)


# ============================================================
# 8. OUT-OF-FOLD PREDICTIONS
# ============================================================

n = len(Xtr)

oof_lgb = np.zeros(n)
oof_gru = np.zeros(n)

val_lgb = np.zeros(len(Xva))
val_gru = np.zeros(len(Xva))

val_lgb_folds = np.zeros((FOLDS, len(Xva)))
val_gru_folds = np.zeros((FOLDS, len(Xva)))

os.makedirs("fold_checkpoints", exist_ok=True)

kf = KFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=42
)

for k, (tr, te) in enumerate(kf.split(Xtr)):

    t0 = time.time()

    print(f"\n========== FOLD {k+1}/{FOLDS} ==========")

    # ---------- LightGBM ----------

    m = lgb.LGBMRegressor(**fast)

    m.fit(
        Xtr.iloc[tr],
        ytr[tr]
    )

    oof_lgb[te] = m.predict(Xtr.iloc[te])

    fold_val_pred = m.predict(Xva)

    val_lgb_folds[k] = fold_val_pred

    val_lgb += fold_val_pred / FOLDS

    # ---------- GRU ----------

    net = train_gru(tr, seed=k)

    oof_gru[te] = predict(net, Mtr[te])

    fold_gru_val = predict(net, Mva)

    val_gru_folds[k] = fold_gru_val

    val_gru += fold_gru_val / FOLDS

    # ---------- CHECKPOINT ----------

    np.savez_compressed(

        f"fold_checkpoints/fold_{k+1}_ckpt.npz",

        fold=k+1,

        te_idx=te,

        oof_lgb=oof_lgb,
        oof_gru=oof_gru,

        val_lgb=val_lgb,
        val_gru=val_gru,

        val_lgb_folds=val_lgb_folds,
        val_gru_folds=val_gru_folds
    )

    print(
        f"\nFold {k+1} completed in "
        f"{(time.time()-t0)/60:.2f} minutes"
    )

    print(
        "OOF LightGBM MAE:",
        round(mean_absolute_error(ytr[te], oof_lgb[te]), 2)
    )

    print(
        "OOF GRU MAE:",
        round(mean_absolute_error(ytr[te], oof_gru[te]), 2)
    )

    del net, m

    if device.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# 9. STACKING
# ============================================================

extra = [
    c for c in [
        "num_moves",
        "time_category_Rapid",
        "time_category_Classical",
        "time_category_Unknown"
    ]
    if c in Xtr.columns
]

S_tr = pd.DataFrame(
    {
        "lgb_mean": oof_lgb,
        "gru_mean": oof_gru
    },
    index=Xtr.index
).join(Xtr[extra])

S_va = pd.DataFrame(
    {
        "lgb_mean": val_lgb,
        "gru_mean": val_gru
    },
    index=Xva.index
).join(Xva[extra])


stack = lgb.LGBMRegressor(

    objective="regression_l1",

    n_estimators=600,
    learning_rate=0.03,

    num_leaves=15,
    min_child_samples=200,

    colsample_bytree=0.8,

    random_state=42,
    verbosity=-1,
    n_jobs=-1
)

stack.fit(S_tr, ytr)

stack_val = stack.predict(S_va)


# ============================================================
# 10. EVALUATION
# ============================================================

print("\n========== VALIDATION RESULTS ==========")

for label, p in [
    ("LightGBM", val_lgb),
    ("GRU", val_gru),
    ("50/50 average", (val_lgb + val_gru) / 2),
    ("STACKED", stack_val)
]:

    print(
        f"{label:15s} MAE:",
        round(mean_absolute_error(yva, p), 4)
    )


# ============================================================
# 11. SAVE FINAL PREDICTIONS
# ============================================================

np.savez_compressed(

    "stack_oof_val_preds.npz",

    oof_lgb=oof_lgb,
    oof_gru=oof_gru,

    val_lgb=val_lgb,
    val_gru=val_gru,

    stack_val=stack_val
)

np.save("stack_val_pred.npy", stack_val)

print("\nAll folds completed.")
print("Predictions and checkpoints saved.")
# %%
EPOCHS = 10

class Net(nn.Module):

    def __init__(self):
        super().__init__()

        self.emb = nn.Embedding(len(vocab) + 2, 64, padding_idx=0)
        self.drop = nn.Dropout(0.3)

        self.gru = nn.GRU(
            64 + NF,
            128,
            batch_first=True,
            bidirectional=True
        )

        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(513, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x, f):

        mask = (x > 0).unsqueeze(-1)
        length = mask.sum(1).clamp(min=1)

        h, _ = self.gru(
            torch.cat([self.drop(self.emb(x)), f.float()], dim=-1)
        )

        avg = (h * mask).sum(1) / length

        mx = h.masked_fill(~mask, -1e4).max(1).values

        return self.head(
            torch.cat([avg, mx, length / 150], dim=1)
        ).squeeze(-1)
# %%

print("Epochs:", EPOCHS)
print("NF:", NF)

print("Training:", Xtr_array.shape, Ytr.shape)
print("Validation:", Xva_array.shape)

print("Move tensors:", Mtr_array.shape, Mva_array.shape)
print("Board tensors:", Ftr_array.shape, Fva_array.shape)

print("Network output test:")

test_net = Net().to(device)

with torch.no_grad():
    test_output = test_net(
        Mtr_array[:4],
        Ftr_array[:4]
    )

print("Output shape:", test_output.shape)

del test_net
import time
import os
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb

from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

# ============================================================
# CONFIGURATION
# ============================================================

FOLDS = 5
EPOCHS = 10
N_ESTIMATORS = 3000
BATCH_SIZE = 128

# ============================================================
# PREPARE FILTERED DATA
# ============================================================

Xtr = Xtr_np
Xva = Xva_np

ytr = ytr_np
yva = yva_np

n = len(Xtr)

oof_lgb = np.zeros(n)
oof_gru = np.zeros(n)

val_lgb = np.zeros(len(Xva))
val_gru = np.zeros(len(Xva))

val_lgb_folds = np.zeros((FOLDS, len(Xva)))
val_gru_folds = np.zeros((FOLDS, len(Xva)))

os.makedirs("nonprovisional_checkpoints", exist_ok=True)

# ============================================================
# LIGHTGBM CONFIGURATION
# ============================================================

fast = dict(
    objective="regression_l1",
    n_estimators=N_ESTIMATORS,
    learning_rate=0.05,
    num_leaves=98,
    max_depth=13,
    min_child_samples=95,
    colsample_bytree=0.958,
    reg_alpha=0.0976,
    reg_lambda=4.068,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

# ============================================================
# FIVE-FOLD TRAINING
# ============================================================

kf = KFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=42
)

for k, (tr, te) in enumerate(kf.split(Xtr)):

    t0 = time.time()

    print(f"\n========== FOLD {k+1}/{FOLDS} ==========")

    # ---------------- LIGHTGBM ----------------

    m = lgb.LGBMRegressor(**fast)

    m.fit(Xtr.iloc[tr], ytr[tr])

    oof_lgb[te] = m.predict(Xtr.iloc[te])

    fold_val_pred = m.predict(Xva)

    val_lgb_folds[k] = fold_val_pred
    val_lgb += fold_val_pred / FOLDS

    # ---------------- GRU ----------------

    net = train_gru(tr, seed=k)

    te_t = torch.as_tensor(te, device=Mtr_array.device)

    oof_gru[te] = predict(
        net,
        Mtr_array[te_t],
        Ftr_array[te_t]
    )

    fold_gru_val = predict(net, Mva_array, Fva_array)

    val_gru_folds[k] = fold_gru_val
    val_gru += fold_gru_val / FOLDS

    # ---------------- CHECKPOINT ----------------

    np.savez_compressed(
        f"nonprovisional_checkpoints/fold_{k+1}.npz",
        te_idx=te,
        oof_lgb=oof_lgb,
        oof_gru=oof_gru,
        val_lgb=val_lgb,
        val_gru=val_gru,
        val_lgb_folds=val_lgb_folds,
        val_gru_folds=val_gru_folds
    )

    print(f"Fold {k+1} completed in {(time.time()-t0)/60:.2f} minutes")

    print("OOF LightGBM MAE:",
          round(mean_absolute_error(ytr[te], oof_lgb[te]), 2))

    print("OOF GRU MAE:",
          round(mean_absolute_error(ytr[te], oof_gru[te]), 2))

    del net, m

    if device.type == "cuda":
        torch.cuda.empty_cache()

# ============================================================
# STACKING
# ============================================================

extra = [
    c for c in [
        "num_moves",
        "time_category_Rapid",
        "time_category_Classical",
        "time_category_Unknown"
    ]
    if c in Xtr.columns
]

S_tr = pd.DataFrame({
    "lgb_mean": oof_lgb,
    "gru_mean": oof_gru
}, index=Xtr.index).join(Xtr[extra])

S_va = pd.DataFrame({
    "lgb_mean": val_lgb,
    "gru_mean": val_gru
}, index=Xva.index).join(Xva[extra])

stack = lgb.LGBMRegressor(
    objective="regression_l1",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1,
    n_jobs=-1
)

stack.fit(S_tr, ytr)

stack_val = stack.predict(S_va)

# ============================================================
# EVALUATION
# ============================================================

print("\n========== NON-PROVISIONAL VALIDATION RESULTS ==========")

for label, p in [
    ("LightGBM", val_lgb),
    ("GRU", val_gru),
    ("50/50 average", (val_lgb + val_gru) / 2),
    ("STACKED", stack_val)
]:
    print(
        f"{label:15s} MAE:",
        round(mean_absolute_error(yva, p), 4)
    )

# ============================================================
# SAVE
# ============================================================

np.savez_compressed(
    "nonprovisional_stack_results.npz",
    oof_lgb=oof_lgb,
    oof_gru=oof_gru,
    val_lgb=val_lgb,
    val_gru=val_gru,
    stack_val=stack_val,
    yva=yva
)

print("\nAll folds completed.")
print("Non-provisional results saved.")
# %%
# Restore the original validation data (all games)
Xva_full = X_val.copy()
yva_full = y_val.to_numpy(dtype=np.float32)

# Recover the corresponding move and board-feature tensors
val_idx_full = X_train.index.get_indexer(X_val.index)

# If X_train and X_val have different indices, use the original
# validation tensor positions instead of this line.

print("Full validation:", Xva_full.shape)
print("Full move tensor:", Mva.shape)
print("Full board tensor:", Fva.shape)
print("Full targets:", yva_full.shape)

# %%
import os

for root, dirs, files in os.walk("."):
    for file in files:
        if file.endswith((".pt", ".pth", ".pkl", ".npz")):
            print(os.path.join(root, file))
#%%
import numpy as np
import torch

for k in range(1, 6):
    path = f"nonprovisional_checkpoints/fold_{k}.npz"

    data = np.load(path)

    print(f"\nFold {k}:")
    print("Keys:", data.files)

    for key in data.files:
        print(key, data[key].shape, data[key].dtype)

print("\nGRU checkpoint files:")

for path in ["gru_164.pt", "gru_best.pt"]:
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )
    print(f"\n{path}:")
    print(type(checkpoint))

    if isinstance(checkpoint, dict):
        print("Keys:", list(checkpoint.keys())[:20])
#%%
data = np.load("nonprovisional_stack_results.npz")

print("Available keys:", data.files)

for key in data.files:
    print(key, data[key].shape)
#%%
for k in range(1, 6):
    data = np.load(
        f"nonprovisional_checkpoints/fold_{k}.npz"
    )

    print(
        f"Fold {k}:",
        "GRU:",
        np.allclose(data["val_gru"], data["val_gru_folds"].mean(axis=0)),
        "| LightGBM:",
        np.allclose(data["val_lgb"], data["val_lgb_folds"].mean(axis=0))
    )
#%%
X_train_np = X_train.loc[train_mask].copy()
y_train_np = y_train.loc[train_mask].copy()

X_val_np = X_val.loc[val_mask].copy()
y_val_np = y_val.loc[val_mask].copy()

print("Filtered training:", X_train_np.shape)
print("Filtered validation:", X_val_np.shape)
# %%
X_train_np = X_train.loc[train_mask].copy()
y_train_np = y_train.loc[train_mask].copy()

X_val_np = X_val.loc[val_mask].copy()
y_val_np = y_val.loc[val_mask].copy()

print("Filtered training:", X_train_np.shape)
print("Filtered validation:", X_val_np.shape)
# %%
# Get positions of filtered rows in original datasets
train_idx = X_train.index.get_indexer(X_train_np.index)
val_idx = X_val.index.get_indexer(X_val_np.index)

# Filter move sequences
Mtr_np = Mtr[torch.as_tensor(train_idx, device=Mtr.device)]
Mva_np = Mva[torch.as_tensor(val_idx, device=Mva.device)]

# Filter board/game features
Ftr_np = Ftr[torch.as_tensor(train_idx, device=Ftr.device)]
Fva_np = Fva[torch.as_tensor(val_idx, device=Fva.device)]

# Verify shapes
print("Mtr:", Mtr_np.shape)
print("Ftr:", Ftr_np.shape)
print("Mva:", Mva_np.shape)
print("Fva:", Fva_np.shape)
# %%
print("Training target:", y_train_np.shape)
print("Validation target:", y_val_np.shape)

print("Training index aligned:",
      X_train_np.index.equals(y_train_np.index))

print("Validation index aligned:",
      X_val_np.index.equals(y_val_np.index))
# %%
import numpy as np
import torch

Xtr_np = X_train_np
Xva_np = X_val_np

ytr_np = y_train_np.to_numpy(dtype=np.float32)
yva_np = y_val_np.to_numpy(dtype=np.float32)

NF = Ftr_np.shape[2]

print("Training:", Xtr_np.shape, ytr_np.shape)
print("Validation:", Xva_np.shape, yva_np.shape)
print("Board features per move:", NF)
print("Device:", device)
# %%
# Convert tabular features to NumPy
Xtr_array = Xtr_np.to_numpy(dtype=np.float32)
Xva_array = Xva_np.to_numpy(dtype=np.float32)

# Convert sequence tensors to the correct device
Mtr_array = Mtr_np.to(device)
Ftr_array = Ftr_np.to(device)

Mva_array = Mva_np.to(device)
Fva_array = Fva_np.to(device)

# Standardize targets using filtered training data only
mu = ytr_np.mean()
sd = ytr_np.std()

Ytr = torch.tensor(
    (ytr_np - mu) / sd,
    dtype=torch.float32,
    device=device
)

print("Xtr:", Xtr_array.shape)
print("Xva:", Xva_array.shape)
print("Mtr:", Mtr_array.shape)
print("Ftr:", Ftr_array.shape)
print("Ytr:", Ytr.shape)
print("Target mean:", mu)
print("Target std:", sd)
# %%
import inspect

print(inspect.getsource(train_gru))
# %%
def train_gru(idx, seed):

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    net = Net().to(device)

    opt = torch.optim.AdamW(
        net.parameters(),
        lr=1e-3
    )

    steps = EPOCHS * int(np.ceil(len(idx) / BATCH_SIZE))

    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=2e-3,
        total_steps=steps
    )

    idx = torch.as_tensor(idx, dtype=torch.long)

    for epoch in range(EPOCHS):

        net.train()

        order = torch.randperm(len(idx))

        epoch_loss = 0.0
        batches = 0

        for b in idx[order].split(BATCH_SIZE):

            xb = Mtr_array[b].to(device, non_blocking=True)
            fb = Ftr_array[b].to(device, non_blocking=True)
            yb = Ytr[b].to(device, non_blocking=True)

            pred = net(xb, fb)

            loss = nn.functional.l1_loss(pred, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()

            opt.step()
            sch.step()

            epoch_loss += loss.item()
            batches += 1

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch+1}/{EPOCHS} | "
                f"Loss: {epoch_loss / batches:.4f}"
            )

    return net.eval()

# %%
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(vocab) + 2, 64, padding_idx=0)
        self.drop = nn.Dropout(0.3)
        self.gru = nn.GRU(64 + NF, 128, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(513, 128), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(128, 2))
    def forward(self, x, f):
        mask = (x > 0).unsqueeze(-1)
        length = mask.sum(1).clamp(min=1)
        h, _ = self.gru(torch.cat([self.drop(self.emb(x)), f.float()], dim=-1))
        avg = (h * mask).sum(1) / length
        mx = h.masked_fill(~mask, -1e4).max(1).values
        return self.head(torch.cat([avg, mx, length / 150], dim=1))

@torch.no_grad()
def predict(net, M, Fe):
    return torch.cat([net(m, f) for m, f in zip(M.split(512), Fe.split(512))]).cpu().numpy() * sd + mu
# %%
@torch.no_grad()
def predict(net, M, Fe):

    predictions = []

    for m, f in zip(M.split(512), Fe.split(512)):
        predictions.append(net(m, f))

    return (
        torch.cat(predictions)
        .cpu()
        .numpy()
        .reshape(-1) * sd + mu
    )
# %%
import inspect

print(inspect.getsource(stack))
# %%

import joblib

stack_data = joblib.load("stack_data.pkl")

print("Type:", type(stack_data))

if isinstance(stack_data, dict):
    print("Keys:", stack_data.keys())

    for key, value in stack_data.items():
        print(
            key,
            type(value),
            getattr(value, "shape", "")
        )# %%

# %%
for path in ["gru_164.pt", "gru_best.pt"]:
    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print(f"\n{path}")
    print("Saved mu:", ckpt["mu"])
    print("Saved sd:", ckpt["sd"])
    print("Vocabulary size:", len(ckpt["vocab"]))

    state = ckpt["model"]

    print("GRU input weights:", state["gru.weight_ih_l0"].shape)
# %%
for k in range(1, 6):
    path = f"nonprovisional_checkpoints/fold_{k}.npz"

    data = np.load(path)

    print(f"\nFold {k}")

    for key in data.files:
        arr = data[key]
        print(
            key,
            "shape:", arr.shape,
            "dtype:", arr.dtype
        )
# %%
# Full training data
Xtr_full = X_train.copy()
ytr_full = y_train.to_numpy(dtype=np.float32)

# Full validation data
Xva_full = X_val.copy()
yva_full = y_val.to_numpy(dtype=np.float32)

# Full move and board tensors
Mtr_full = Mtr
Ftr_full = Ftr

Mva_full = Mva
Fva_full = Fva

# Convert tabular features
Xtr_array_full = Xtr_full.to_numpy(dtype=np.float32)
Xva_array_full = Xva_full.to_numpy(dtype=np.float32)

# Targets
mu_full = ytr_full.mean()
sd_full = ytr_full.std()

Ytr_full = torch.tensor(
    (ytr_full - mu_full) / sd_full,
    dtype=torch.float32,
    device=device
)

print("Training:", Xtr_array_full.shape)
print("Validation:", Xva_array_full.shape)
print("Training moves:", Mtr_full.shape)
print("Training boards:", Ftr_full.shape)
print("Validation moves:", Mva_full.shape)
print("Validation boards:", Fva_full.shape)
print("Target mean:", mu_full)
print("Target std:", sd_full)
# %%
print("Training:", Xtr_array_full.shape, Ytr_full.shape)
print("Validation:", Xva_array_full.shape, yva_full.shape)

print("Training moves:", Mtr_full.shape)
print("Training boards:", Ftr_full.shape)

print("Validation moves:", Mva_full.shape)
print("Validation boards:", Fva_full.shape)

print("Missing tabular values:", np.isnan(Xtr_array_full).sum())
print("Infinite tabular values:", np.isinf(Xtr_array_full).sum())
# %%
# Experiment configuration
FOLDS = 5
EPOCHS = 10
BATCH_SIZE = 128
N_ESTIMATORS = 3000

NF = Ftr_full.shape[2]

# Target normalization
mu_full = ytr_full.mean()
sd_full = ytr_full.std()

Ytr_full = torch.tensor(
    (ytr_full - mu_full) / sd_full,
    dtype=torch.float32,
    device=device
)

# Move and board tensors
Mtr_array_full = Mtr_full.to(device)
Ftr_array_full = Ftr_full.to(device)

Mva_array_full = Mva_full.to(device)
Fva_array_full = Fva_full.to(device)

print("NF:", NF)
print("Epochs:", EPOCHS)
print("Folds:", FOLDS)
print("Target mean:", mu_full)
print("Target std:", sd_full)
print("Device:", device)
# %%
import os

# Separate directory; previous experiment remains untouched
os.makedirs("full_data_checkpoints", exist_ok=True)

fast = dict(
    objective="regression_l1",
    n_estimators=3000,
    learning_rate=0.05,
    num_leaves=98,
    max_depth=13,
    min_child_samples=95,
    colsample_bytree=0.958,
    reg_alpha=0.0976,
    reg_lambda=4.068,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

print("Checkpoint directory ready.")
print("LightGBM configuration ready.")
# %%
import torch
import torch.nn as nn
import numpy as np

class Net(nn.Module):
    def __init__(self):
        super().__init__()

        self.emb = nn.Embedding(
            len(vocab) + 2, 64, padding_idx=0
        )

        self.drop = nn.Dropout(0.3)

        self.gru = nn.GRU(
            64 + NF, 128,
            batch_first=True,
            bidirectional=True
        )

        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(513, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x, f):
        mask = (x > 0).unsqueeze(-1)
        length = mask.sum(1).clamp(min=1)

        emb = self.drop(self.emb(x))

        h, _ = self.gru(
            torch.cat([emb, f.float()], dim=-1)
        )

        avg = (h * mask).sum(1) / length

        mx = h.masked_fill(
            ~mask, -1e4
        ).max(1).values

        return self.head(
            torch.cat([avg, mx, length / 150], dim=1)
        ).squeeze(-1)


def train_gru_full(idx, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    net = Net().to(device)

    opt = torch.optim.AdamW(
        net.parameters(), lr=1e-3
    )

    steps = EPOCHS * int(np.ceil(len(idx) / BATCH_SIZE))

    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2e-3, total_steps=steps
    )

    idx = torch.as_tensor(
        idx, dtype=torch.long, device="cpu"
    )

    for epoch in range(EPOCHS):
        net.train()

        order = torch.randperm(len(idx))
        epoch_loss = 0
        batches = 0

        for b in idx[order].split(BATCH_SIZE):
            b = b.to(device)

            xb = Mtr_array_full[b]
            fb = Ftr_array_full[b]
            yb = Ytr_full[b]

            pred = net(xb, fb)

            loss = nn.functional.l1_loss(pred, yb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()

            epoch_loss += loss.item()
            batches += 1

        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch+1}/{EPOCHS} | "
                f"Loss: {epoch_loss/batches:.4f}"
            )

    return net.eval()


@torch.no_grad()
def predict_full(net, M, F):
    predictions = []

    for m, f in zip(M.split(512), F.split(512)):
        predictions.append(net(m, f))

    return (
        torch.cat(predictions).cpu().numpy().reshape(-1)
        * sd_full + mu_full
    )


print("GRU architecture and functions ready.")

#%%
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
import time

kf = KFold(n_splits=FOLDS, shuffle=True, random_state=42)

oof_lgb_full = np.zeros(len(ytr_full))
oof_gru_full = np.zeros(len(ytr_full))

val_lgb_folds_full = []
val_gru_folds_full = []

for fold, (tr_idx, te_idx) in enumerate(kf.split(Xtr_array_full), 1):

    print(f"\n{'='*15} FOLD {fold}/{FOLDS} {'='*15}")
    start = time.time()

    # ---------------- LIGHTGBM ----------------
    model_lgb = lgb.LGBMRegressor(**fast)

    model_lgb.fit(
        Xtr_array_full[tr_idx],
        ytr_full[tr_idx]
    )

    oof_lgb_full[te_idx] = model_lgb.predict(
        Xtr_array_full[te_idx]
    )

    val_lgb = model_lgb.predict(Xva_array_full)
    val_lgb_folds_full.append(val_lgb)

    # ---------------- GRU ----------------
    net = train_gru_full(tr_idx, seed=42 + fold)

    oof_gru_full[te_idx] = predict_full(
        net,
        Mtr_array_full[te_idx],
        Ftr_array_full[te_idx]
    )

    val_gru = predict_full(
        net,
        Mva_array_full,
        Fva_array_full
    )

    val_gru_folds_full.append(val_gru)

    # Save GRU weights
    torch.save(
        net.state_dict(),
        f"full_data_checkpoints/gru_fold_{fold}.pt"
    )

    # Save fold predictions
    np.savez_compressed(
        f"full_data_checkpoints/fold_{fold}.npz",
        te_idx=te_idx,
        oof_lgb=oof_lgb_full[te_idx],
        oof_gru=oof_gru_full[te_idx],
        val_lgb_folds=np.array(val_lgb_folds_full),
        val_gru_folds=np.array(val_gru_folds_full)
    )

    print(
        f"OOF LightGBM MAE: "
        f"{mean_absolute_error(ytr_full[te_idx], oof_lgb_full[te_idx]):.2f}"
    )

    print(
        f"OOF GRU MAE: "
        f"{mean_absolute_error(ytr_full[te_idx], oof_gru_full[te_idx]):.2f}"
    )

    print(f"Fold time: {(time.time()-start)/60:.2f} min")

print("\nAll five folds completed.")
# %%
from sklearn.metrics import mean_absolute_error

# Average predictions across five folds
val_lgb_full = np.mean(val_lgb_folds_full, axis=0)
val_gru_full = np.mean(val_gru_folds_full, axis=0)

# Simple ensemble
val_avg_full = (val_lgb_full + val_gru_full) / 2

# OOF metrics
print("OUT-OF-FOLD PERFORMANCE")
print("LightGBM:", mean_absolute_error(ytr_full, oof_lgb_full))
print("GRU:", mean_absolute_error(ytr_full, oof_gru_full))
print(
    "50/50:",
    mean_absolute_error(
        ytr_full,
        (oof_lgb_full + oof_gru_full) / 2
    )
)

# Validation metrics
print("\nFULL VALIDATION PERFORMANCE")
print("LightGBM:", mean_absolute_error(yva_full, val_lgb_full))
print("GRU:", mean_absolute_error(yva_full, val_gru_full))
print("50/50:", mean_absolute_error(yva_full, val_avg_full))
# %%
# Build stacking features
X_stack_train = np.column_stack([
    Xtr_array_full,
    oof_lgb_full,
    oof_gru_full
])

X_stack_val = np.column_stack([
    Xva_array_full,
    val_lgb_full,
    val_gru_full
])

print("Stack training:", X_stack_train.shape)
print("Stack validation:", X_stack_val.shape)

# Train meta-model
stack_model_full = lgb.LGBMRegressor(
    objective="regression_l1",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1,
    n_jobs=-1
)

stack_model_full.fit(
    X_stack_train,
    ytr_full
)

# Predict
stack_val_full = stack_model_full.predict(X_stack_val)

print(
    "STACKED VALIDATION MAE:",
    mean_absolute_error(yva_full, stack_val_full)
)
# %%
# Build stacking features
X_stack_train = np.column_stack([
    Xtr_array_full,
    oof_lgb_full,
    oof_gru_full
])

X_stack_val = np.column_stack([
    Xva_array_full,
    val_lgb_full,
    val_gru_full
])

print("Stack training:", X_stack_train.shape)
print("Stack validation:", X_stack_val.shape)

# Train meta-model
stack_model_full = lgb.LGBMRegressor(
    objective="regression_l1",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1,
    n_jobs=-1
)

stack_model_full.fit(
    X_stack_train,
    ytr_full
)

# Predict
stack_val_full = stack_model_full.predict(X_stack_val)

print(
    "STACKED VALIDATION MAE:",
    mean_absolute_error(yva_full, stack_val_full)
)
# %%
# Check available time-control columns
print("Time-control columns:")

for col in df.columns:
    if "time" in col.lower():
        print(f"\nColumn: {col}")
        print("Data type:", df[col].dtype)
        print("Unique values:", df[col].nunique())
        print("\nMost common values:")
        print(df[col].value_counts(dropna=False).head(20))
# %%
import pandas as pd

# Check the original dataset
raw = pd.read_csv("train.csv")

print("Shape:", raw.shape)
print("\nColumns containing 'time':")

print([c for c in raw.columns if "time" in c.lower()])

if "time_control" in raw.columns:
    print("\nOriginal time controls:")
    print(raw["time_control"].value_counts().head(30))
# %%
# Keep only rows with valid game IDs
raw_temp = raw.dropna(subset=["game_id"]).copy()

# Normalize time-control strings for matching
raw_temp["time_control"] = raw_temp["time_control"].astype(str).str.strip()

# Prioritize exact time controls containing '+'
raw_temp["has_exact_tc"] = raw_temp["time_control"].str.contains(
    r"\+", regex=True
)

# Sort so exact time controls come first
raw_temp = raw_temp.sort_values(
    "has_exact_tc", ascending=False
)

# Remove duplicate IDs, keeping the best available value
raw_unique = raw_temp.drop_duplicates("game_id", keep="first")

# Create mapping
raw_time_map = raw_unique.set_index("game_id")["time_control"]

# Match with processed dataframe
matched_time = df["game_id"].map(raw_time_map)

# Update only when the matched value contains '+'
mask = (
    matched_time.notna()
    & matched_time.str.contains(r"\+", regex=True, na=False)
)

df.loc[mask, "time_control"] = matched_time[mask]

print("Rows updated:", mask.sum())
print("\nUpdated distribution:")
print(df["time_control"].value_counts(dropna=False))
# %%
df_before_time_features = df.copy(deep=True)
# %%
import numpy as np
import pandas as pd

# Extract initial time and increment
tc_parts = df["time_control"].astype(str).str.extract(
    r"^\s*(\d+)\s*\+\s*(\d+)\s*$"
)

df["initial_time"] = pd.to_numeric(tc_parts[0], errors="coerce")
df["increment"] = pd.to_numeric(tc_parts[1], errors="coerce")

# Derived features
df["estimated_time_40"] = (
    df["initial_time"] + 40 * df["increment"]
)

df["log_initial_time"] = np.log1p(df["initial_time"])

# Inspect results
print("New features created.")

print("\nMissing values:")
print(df[[
    "initial_time",
    "increment",
    "estimated_time_40",
    "log_initial_time"
]].isna().sum())

print("\nExtracted time-control statistics:")
print(
    df.groupby("time_control", observed=True)[
        ["initial_time", "increment", "estimated_time_40"]
    ].first()
)
# %%
print("X_train:", type(X_train), X_train.shape)
print("X_val:", type(X_val), X_val.shape)

if hasattr(X_train, "columns"):
    print("\nCurrent training features:")
    print(X_train.columns.tolist())
else:
    print("\nX_train is a NumPy array.")
    print("Feature metadata:", feature_names if "feature_names" in globals() else "Not found")
# %%
# New time-control features
time_features = [
    "initial_time",
    "increment",
    "estimated_time_40",
    "log_initial_time"
]

# Safety checks
assert df.index.is_unique
assert X_train.index.is_unique
assert X_val.index.is_unique

assert X_train.index.isin(df.index).all()
assert X_val.index.isin(df.index).all()

assert len(X_train) + len(X_val) == len(df)

# Add features while preserving row alignment
X_train[time_features] = df.loc[X_train.index, time_features]
X_val[time_features] = df.loc[X_val.index, time_features]

print("Features successfully added!")

print("\nNew shapes:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)

print("\nTraining missing values:")
print(X_train[time_features].isna().sum())

print("\nValidation missing values:")
print(X_val[time_features].isna().sum())
# %%
print("TRAINING FEATURE STATISTICS")
display(X_train[[
    "initial_time",
    "increment",
    "estimated_time_40",
    "log_initial_time"
]].describe())

print("\nVALIDATION FEATURE STATISTICS")
display(X_val[[
    "initial_time",
    "increment",
    "estimated_time_40",
    "log_initial_time"
]].describe())

print("\nExact time-control counts in training:")
print(X_train["initial_time"].notna().sum())

print("\nExact time-control counts in validation:")
print(X_val["initial_time"].notna().sum())
# %%
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor
import numpy as np

kf = KFold(n_splits=5, shuffle=True, random_state=42)

oof_lgb_time = np.zeros(len(X_train))
val_lgb_time = np.zeros((5, len(X_val)))

params = {
    "objective": "regression_l1",
    "n_estimators": 3000,
    "learning_rate": 0.05,
    "num_leaves": 98,
    "max_depth": 13,
    "min_child_samples": 95,
    "colsample_bytree": 0.958,
    "reg_alpha": 0.0976,
    "reg_lambda": 4.068,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1
}

for fold, (train_idx, valid_idx) in enumerate(kf.split(X_train)):

    print(f"\nTraining fold {fold + 1}/5")

    model = LGBMRegressor(**params)

    model.fit(
        X_train.iloc[train_idx],
        y_train.iloc[train_idx]
    )

    oof_lgb_time[valid_idx] = model.predict(
        X_train.iloc[valid_idx]
    )

    val_lgb_time[fold] = model.predict(X_val)

    print(
        "Fold MAE:",
        mean_absolute_error(
            y_train.iloc[valid_idx],
            oof_lgb_time[valid_idx]
        )
    )

print("\nOOF MAE:",
      mean_absolute_error(y_train, oof_lgb_time))

val_predictions_time = val_lgb_time.mean(axis=0)

print("\nValidation MAE:",
      mean_absolute_error(y_val, val_predictions_time))
# %%

import os
import copy
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import lightgbm as lgb

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
FOLDS = 5
EPOCHS = 10
BATCH_SIZE = 128
LEARNING_RATE = 1e-3

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

os.makedirs("time_control_experiment", exist_ok=True)

# ============================================================
# 2. DATA PREPARATION
# ============================================================

Xtr = X_train.copy()
Xva = X_val.copy()

ytr = np.asarray(y_train, dtype=np.float32).reshape(-1)
yva = np.asarray(y_val, dtype=np.float32).reshape(-1)

Mtr_np = np.asarray(Mtr, dtype=np.int64)
Mva_np = np.asarray(Mva, dtype=np.int64)

Ftr_np = Ftr.detach().cpu().numpy().astype(np.float32)
Fva_np = Fva.detach().cpu().numpy().astype(np.float32)

assert len(Xtr) == len(ytr) == len(Mtr_np) == len(Ftr_np)
assert len(Xva) == len(yva) == len(Mva_np) == len(Fva_np)

assert Xtr.columns.tolist() == Xva.columns.tolist()

# Check numerical values
Xtr = Xtr.replace([np.inf, -np.inf], np.nan)
Xva = Xva.replace([np.inf, -np.inf], np.nan)

print("Training:", Xtr.shape)
print("Validation:", Xva.shape)
print("Move tensors:", Mtr_np.shape, Mva_np.shape)
print("Board tensors:", Ftr_np.shape, Fva_np.shape)

# ============================================================
# 3. LIGHTGBM CONFIGURATION
# ============================================================

lgb_params = {
    "objective": "regression_l1",
    "n_estimators": 3000,
    "learning_rate": 0.05,
    "num_leaves": 98,
    "max_depth": 13,
    "min_child_samples": 95,
    "colsample_bytree": 0.958,
    "reg_alpha": 0.0976,
    "reg_lambda": 4.068,
    "random_state": SEED,
    "n_jobs": -1,
    "verbosity": -1
}

# ============================================================
# 4. GRU ARCHITECTURE
# ============================================================

class Net(nn.Module):

    def __init__(self, vocab_size, num_features):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size + 2,
            64,
            padding_idx=0
        )

        self.dropout = nn.Dropout(0.3)

        self.gru = nn.GRU(
            input_size=64 + num_features,
            hidden_size=128,
            batch_first=True,
            bidirectional=True
        )

        self.head = nn.Sequential(
            nn.Linear(513, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, moves, features):

        emb = self.embedding(moves)
        x = torch.cat([emb, features], dim=-1)
        x = self.dropout(x)

        out, _ = self.gru(x)

        mask = (moves != 0).unsqueeze(-1)
        mask_float = mask.float()

        summed = (out * mask_float).sum(dim=1)
        lengths = mask_float.sum(dim=1).clamp(min=1)

        avg_pool = summed / lengths

        max_pool = out.masked_fill(
            ~mask, float("-inf")
        ).max(dim=1).values

        max_pool = torch.nan_to_num(max_pool)

        normalized_length = lengths / moves.shape[1]

        combined = torch.cat(
            [avg_pool, max_pool, normalized_length],
            dim=1
        )

        return self.head(combined).squeeze(1)


# ============================================================
# 5. GRU TRAINING FUNCTION
# ============================================================

def train_gru_fold(
    train_idx,
    valid_idx,
    fold
):

    train_moves = torch.tensor(
        Mtr_np[train_idx], dtype=torch.long
    )

    valid_moves = torch.tensor(
        Mtr_np[valid_idx], dtype=torch.long
    )

    train_features = torch.tensor(
        Ftr_np[train_idx], dtype=torch.float32
    )

    valid_features = torch.tensor(
        Ftr_np[valid_idx], dtype=torch.float32
    )

    train_targets = torch.tensor(
        ytr[train_idx], dtype=torch.float32
    )

    mu = train_targets.mean()
    sd = train_targets.std().clamp(min=1e-6)

    train_targets = (train_targets - mu) / sd

    train_ds = TensorDataset(
        train_moves,
        train_features,
        train_targets
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=torch.cuda.is_available()
    )

    model = Net(
        len(vocab),
        Ftr_np.shape[2]
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    criterion = nn.L1Loss()

    best_state = None
    best_loss = float("inf")

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0

        for moves, features, targets in train_loader:

            moves = moves.to(device)
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            predictions = model(moves, features)
            loss = criterion(predictions, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            total_loss += loss.item() * len(targets)

        train_loss = total_loss / len(train_idx)

        model.eval()
        predictions = []

        with torch.no_grad():

            for start in range(0, len(valid_idx), BATCH_SIZE):

                end = start + BATCH_SIZE

                batch_moves = valid_moves[start:end].to(device)
                batch_features = valid_features[start:end].to(device)

                pred = model(
                    batch_moves,
                    batch_features
                )

                predictions.append(pred.cpu().numpy())

        val_pred = np.concatenate(predictions) * sd.item() + mu.item()

        val_mae = mean_absolute_error(
            ytr[valid_idx], val_pred
        )

        if val_mae < best_loss:
            best_loss = val_mae
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"Fold {fold+1} | Epoch {epoch+1}/{EPOCHS} "
            f"| Train loss: {train_loss:.4f} "
            f"| Validation MAE: {val_mae:.4f}"
        )

    model.load_state_dict(best_state)
    model.eval()

    # OOF predictions
    valid_predictions = []

    with torch.no_grad():

        for start in range(0, len(valid_idx), BATCH_SIZE):

            end = start + BATCH_SIZE

            pred = model(
                valid_moves[start:end].to(device),
                valid_features[start:end].to(device)
            )

            valid_predictions.append(pred.cpu().numpy())

    oof_pred = np.concatenate(valid_predictions) * sd.item() + mu.item()

    # Full validation predictions
    val_moves = torch.tensor(Mva_np, dtype=torch.long)
    val_features = torch.tensor(Fva_np, dtype=torch.float32)

    val_predictions = []

    with torch.no_grad():

        for start in range(0, len(Mva_np), BATCH_SIZE):

            end = start + BATCH_SIZE

            pred = model(
                val_moves[start:end].to(device),
                val_features[start:end].to(device)
            )

            val_predictions.append(pred.cpu().numpy())

    final_val_pred = np.concatenate(val_predictions) * sd.item() + mu.item()

    torch.save(
        best_state,
        f"time_control_experiment/gru_fold_{fold+1}.pt"
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return oof_pred, final_val_pred


# ============================================================
# 6. FIVE-FOLD TRAINING
# ============================================================

kf = KFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=SEED
)

oof_lgb = np.zeros(len(Xtr))
oof_gru = np.zeros(len(Xtr))

val_lgb_folds = []
val_gru_folds = []

for fold, (train_idx, valid_idx) in enumerate(kf.split(Xtr)):

    print("\n" + "="*60)
    print(f"FOLD {fold+1}/{FOLDS}")
    print("="*60)

    # ---------------- LIGHTGBM ----------------

    lgb_model = lgb.LGBMRegressor(**lgb_params)

    lgb_model.fit(
        Xtr.iloc[train_idx],
        ytr[train_idx]
    )

    oof_lgb[valid_idx] = lgb_model.predict(
        Xtr.iloc[valid_idx]
    )

    val_lgb_folds.append(
        lgb_model.predict(Xva)
    )

    lgb_model.booster_.save_model(
        f"time_control_experiment/lgb_fold_{fold+1}.txt"
    )

    print(
        "LightGBM fold MAE:",
        mean_absolute_error(
            ytr[valid_idx],
            oof_lgb[valid_idx]
        )
    )

    # ---------------- GRU ----------------

    gru_oof, gru_val = train_gru_fold(
        train_idx,
        valid_idx,
        fold
    )

    oof_gru[valid_idx] = gru_oof
    val_gru_folds.append(gru_val)

# ============================================================
# 7. BASE MODEL METRICS
# ============================================================

val_lgb = np.mean(val_lgb_folds, axis=0)
val_gru = np.mean(val_gru_folds, axis=0)

print("\n" + "="*60)
print("BASE MODEL RESULTS")
print("="*60)

lgb_mae = mean_absolute_error(yva, val_lgb)
gru_mae = mean_absolute_error(yva, val_gru)

print("LightGBM MAE:", lgb_mae)
print("GRU MAE:", gru_mae)

# ============================================================
# 8. SIMPLE ENSEMBLE
# ============================================================

ensemble_50 = 0.5 * val_lgb + 0.5 * val_gru

print(
    "50/50 Ensemble MAE:",
    mean_absolute_error(yva, ensemble_50)
)

# ============================================================
# 9. STACKING MODEL
# ============================================================

from lightgbm import LGBMRegressor

stack_train = np.column_stack([
    Xtr.to_numpy(),
    oof_lgb,
    oof_gru
])

stack_val = np.column_stack([
    Xva.to_numpy(),
    val_lgb,
    val_gru
])

stacker = LGBMRegressor(
    objective="regression_l1",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    colsample_bytree=0.8,
    random_state=SEED,
    verbosity=-1,
    n_jobs=-1
)

stacker.fit(stack_train, ytr)

stack_predictions = stacker.predict(stack_val)

stack_mae = mean_absolute_error(
    yva, stack_predictions
)

print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)

print("LightGBM MAE:", lgb_mae)
print("GRU MAE:", gru_mae)
print("50/50 Ensemble MAE:",
      mean_absolute_error(yva, ensemble_50))
print("Stacked MAE:", stack_mae)

print("\nPrevious best MAE: 154.4063")

# ============================================================
# 10. SAVE RESULTS
# ============================================================

np.savez_compressed(
    "time_control_experiment/predictions.npz",
    oof_lgb=oof_lgb,
    oof_gru=oof_gru,
    val_lgb=val_lgb,
    val_gru=val_gru,
    stack_predictions=stack_predictions,
    y_val=yva
)

import joblib

joblib.dump(
    stacker,
    "time_control_experiment/stacker.joblib"
)

with open(
    "time_control_experiment/metrics.json", "w"
) as f:

    json.dump({
        "lightgbm_mae": float(lgb_mae),
        "gru_mae": float(gru_mae),
        "ensemble_50_mae": float(
            mean_absolute_error(yva, ensemble_50)
        ),
        "stack_mae": float(stack_mae)
    }, f, indent=4)

print("\nExperiment results saved.")

# %%
# Restore original 97-feature matrices

time_features = [
    "initial_time",
    "increment",
    "estimated_time_40",
    "log_initial_time"
]

X_train = X_train.drop(columns=time_features, errors="ignore")
X_val = X_val.drop(columns=time_features, errors="ignore")

print("X_train:", X_train.shape)
print("X_val:", X_val.shape)

assert X_train.shape[1] == 97
assert X_val.shape[1] == 97
assert list(X_train.columns) == list(X_val.columns)

print("Successfully restored original feature matrices.")
# %%
print(df["time_control"].value_counts(dropna=False))

# %%
import pandas as pd

def classify_time_control(tc):
    if pd.isna(tc):
        return "Unknown"

    tc = str(tc).strip().lower()

    if tc in ["", "?", "unknown", "nan"]:
        return "Unknown"

    if tc.startswith("rap"):
        return "Rapid"

    if tc.startswith("cla"):
        return "Classic"

    # Exact numerical controls
    if "+" in tc:
        return "Rapid"

    return "Unknown"


df["time_control"] = df["time_control"].apply(classify_time_control)

print(df["time_control"].value_counts(dropna=False))
# %%
comparison = pd.DataFrame({
    "old": df_before_time_features["time_control"],
    "new": df["time_control"]
})

print(
    comparison[
        comparison["old"] != comparison["new"]
    ].value_counts()
)
# %%
import os

for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in [".venv", "__pycache__"]]

    for file in files:
        if file.endswith((".npz", ".joblib", ".pkl", ".pt", ".pth", ".txt", ".json")):
            path = os.path.join(root, file)
            print(f"{path}  |  {os.path.getsize(path)/1024**2:.2f} MB")
# %%
import numpy as np

path = "stack_oof_val_preds.npz"

data = np.load(path, allow_pickle=True)

print("Available arrays:", data.files)

for key in data.files:
    arr = data[key]

    print("\n" + "=" * 50)
    print("Array:", key)
    print("Shape:", arr.shape)
    print("Data type:", arr.dtype)

    if arr.size < 20:
        print("Values:", arr)
    elif np.issubdtype(arr.dtype, np.number):
        print("First 10 values:", arr.flatten()[:10])
        print("Mean:", np.nanmean(arr))
        print("Std:", np.nanstd(arr))
# %%
import joblib

stack_data = joblib.load("stack_data.pkl")

print("Successfully loaded!")
print("Object type:", type(stack_data))
print("Shape:", getattr(stack_data, "shape", None))
# %%
import numpy as np
import pandas as pd

print("Dictionary keys:", list(stack_data.keys()))

for key, value in stack_data.items():
    print("\n" + "=" * 60)
    print("KEY:", key)
    print("TYPE:", type(value))
    print("SHAPE:", getattr(value, "shape", None))

    if isinstance(value, pd.DataFrame):
        print("Columns:", list(value.columns))
        print(value.head(3))

    elif isinstance(value, (np.ndarray, pd.Series)):
        print("First 5 values:")
        print(value[:5])

    elif isinstance(value, dict):
        print("Nested keys:", list(value.keys()))

    else:
        print("Preview:", str(value)[:300])
# %%
import numpy as np
from sklearn.metrics import mean_absolute_error

y_val_mean = stack_data["yva"].mean(axis=1)

predictions = np.load(
    "stack_oof_val_preds.npz",
    allow_pickle=True
)

stack_val = predictions["stack_val"]

print("Validation target shape:", y_val_mean.shape)
print("Stack predictions shape:", stack_val.shape)

print("\nSaved stack MAE:",
      mean_absolute_error(y_val_mean, stack_val))

print("Target mean:", y_val_mean.mean())
print("Prediction mean:", stack_val.mean())
# %%
# Build stacking features
X_stack_train = np.column_stack([
    Xtr_array_full,
    oof_lgb_full,
    oof_gru_full
])

X_stack_val = np.column_stack([
    Xva_array_full,
    val_lgb_full,
    val_gru_full
])

print("Stack training:", X_stack_train.shape)
print("Stack validation:", X_stack_val.shape)

# Train meta-model
stack_model_full = lgb.LGBMRegressor(
    objective="regression_l1",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1,
    n_jobs=-1
)

stack_model_full.fit(
    X_stack_train,
    ytr_full
)

# Predict
stack_val_full = stack_model_full.predict(X_stack_val)

print(
    "STACKED VALIDATION MAE:",
    mean_absolute_error(yva_full, stack_val_full)
)
# %%
import os
import joblib

os.makedirs("final_chess_model", exist_ok=True)

joblib.dump(
    stack_model_full,
    "final_chess_model/stack_model_full.joblib"
)

# Save feature names and order
joblib.dump(
    list(X_train.columns),
    "final_chess_model/feature_names.joblib"
)

print("Stacking model saved successfully!")
# %%

# ============================================================
# 5-FOLD LIGHTGBM + GRU: SEPARATE MODEL EVALUATION
# ============================================================

from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
import numpy as np
import torch
import joblib
import os

os.makedirs("model_comparison", exist_ok=True)

FOLDS = 5
SEED = 42

# ------------------------------------------------------------
# 1. LIGHTGBM: 5-FOLD TRAINING
# ------------------------------------------------------------

fast = dict(
    objective="regression_l1",
    n_estimators=3000,
    learning_rate=0.05,
    num_leaves=98,
    max_depth=13,
    min_child_samples=95,
    colsample_bytree=0.958,
    reg_alpha=0.0976,
    reg_lambda=4.068,
    random_state=SEED,
    n_jobs=-1,
    verbosity=-1
)

oof_lgb = np.zeros((len(tr_i), 2))
val_lgb = np.zeros((len(va_i), 2))

kf = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)

for fold, (a, h) in enumerate(kf.split(tr_i)):
    print(f"\nLightGBM Fold {fold + 1}/{FOLDS}")

    for j, side in enumerate(["white", "black"]):

        model = lgb.LGBMRegressor(**fast)

        model.fit(Xtr.iloc[a], ytr[a, j])

        oof_lgb[h, j] = model.predict(Xtr.iloc[h])

        val_lgb[:, j] += model.predict(Xva) / FOLDS

        joblib.dump(
            model,
            f"model_comparison/lgb_{side}_fold{fold + 1}.joblib"
        )

# ------------------------------------------------------------
# 2. GRU: 5-FOLD TRAINING
# ------------------------------------------------------------

oof_gru = np.zeros((len(tr_i), 2))
val_gru = np.zeros((len(va_i), 2))

for fold, (a, h) in enumerate(kf.split(tr_i)):

    print(f"\nGRU Fold {fold + 1}/{FOLDS}")

    net = train_gru(tr_i[a], SEED + fold)

    oof_gru[h] = predict(net, tr_i[h])

    val_gru += predict(net, va_i) / FOLDS

    torch.save(
        net.state_dict(),
        f"model_comparison/gru_fold{fold + 1}.pt"
    )

# ------------------------------------------------------------
# 3. EVALUATE BOTH MODELS
# ------------------------------------------------------------

def evaluate_model(name, predictions):

    white_mae = mean_absolute_error(
        yva[:, 0], predictions[:, 0]
    )

    black_mae = mean_absolute_error(
        yva[:, 1], predictions[:, 1]
    )

    actual_mean = yva.mean(axis=1)
    predicted_mean = predictions.mean(axis=1)

    mean_mae = mean_absolute_error(
        actual_mean, predicted_mean
    )

    print(f"\n{name}")
    print("-" * 40)
    print(f"White Elo MAE : {white_mae:.4f}")
    print(f"Black Elo MAE : {black_mae:.4f}")
    print(f"Mean Elo MAE  : {mean_mae:.4f}")

    return {
        "White MAE": white_mae,
        "Black MAE": black_mae,
        "Mean MAE": mean_mae
    }


lgb_scores = evaluate_model("LIGHTGBM", val_lgb)
gru_scores = evaluate_model("GRU", val_gru)

# ------------------------------------------------------------
# 4. SAVE COMPARISON
# ------------------------------------------------------------

comparison = pd.DataFrame(
    [lgb_scores, gru_scores],
    index=["LightGBM", "GRU"]
)

print("\nFINAL MODEL COMPARISON")
print(comparison)

comparison.to_csv("model_comparison/scores.csv")

np.savez_compressed(
    "model_comparison/predictions.npz",
    val_lgb=val_lgb,
    val_gru=val_gru,
    yva=yva
)

print("\nModels and predictions saved successfully!")


# %%




import numpy as np
import pandas as pd
import os
import joblib
import lightgbm as lgb

from sklearn.metrics import mean_absolute_error

# --------------------------------------------------
# 1. LOAD ACTUAL WHITE AND BLACK ELO TARGETS
# --------------------------------------------------

y_train_both = stack_data["ytr"]
y_val_both = stack_data["yva"]

print("Training targets:", y_train_both.shape)
print("Validation targets:", y_val_both.shape)

# --------------------------------------------------
# 2. BUILD STACKING FEATURES
# --------------------------------------------------

X_stack_train = np.column_stack([
    Xtr_array_full,
    oof_lgb_full,
    oof_gru_full
])

X_stack_val = np.column_stack([
    Xva_array_full,
    val_lgb_full,
    val_gru_full
])

print("Stack training:", X_stack_train.shape)
print("Stack validation:", X_stack_val.shape)

# --------------------------------------------------
# 3. TRAIN WHITE ELO STACKER
# --------------------------------------------------

params = dict(
    objective="regression_l1",
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1,
    n_jobs=-1
)

white_model = lgb.LGBMRegressor(**params)

white_model.fit(
    X_stack_train,
    y_train_both[:, 0]
)

white_predictions = white_model.predict(X_stack_val)

# --------------------------------------------------
# 4. TRAIN BLACK ELO STACKER
# --------------------------------------------------

black_model = lgb.LGBMRegressor(**params)

black_model.fit(
    X_stack_train,
    y_train_both[:, 1]
)

black_predictions = black_model.predict(X_stack_val)

# --------------------------------------------------
# 5. EVALUATE
# --------------------------------------------------

print("\n========== VALIDATION RESULTS ==========")

print(
    "White Elo MAE:",
    mean_absolute_error(y_val_both[:, 0], white_predictions)
)

print(
    "Black Elo MAE:",
    mean_absolute_error(y_val_both[:, 1], black_predictions)
)

print(
    "Mean Elo MAE:",
    mean_absolute_error(
        y_val_both.mean(axis=1),
        (white_predictions + black_predictions) / 2
    )
)

# --------------------------------------------------
# 6. SAVE MODELS
# --------------------------------------------------

os.makedirs("final_chess_model", exist_ok=True)

joblib.dump(
    white_model,
    "final_chess_model/white_elo_stack_model.joblib"
)

joblib.dump(
    black_model,
    "final_chess_model/black_elo_stack_model.joblib"
)

joblib.dump(
    list(X_train.columns),
    "final_chess_model/feature_names.joblib"
)

# Save predictions
np.savez(
    "final_chess_model/validation_predictions.npz",
    actual_white=y_val_both[:, 0],
    actual_black=y_val_both[:, 1],
    predicted_white=white_predictions,
    predicted_black=black_predictions
)

print("\nBoth models and validation predictions saved!")

# %%
# Check duplicate IDs in test_cleaned
test_cleaned=pd.read_csv("test_cleaned.csv")
print("Total rows:", len(test_cleaned))
print("Unique IDs:", test_cleaned["game_id"].nunique())
print("Duplicate ID rows:", test_cleaned["game_id"].duplicated().sum())

if test_cleaned["game_id"].is_unique:
    print("\n All game IDs are unique!")
else:
    print("\n Duplicate game IDs found!")

    print(
        test_cleaned[
            test_cleaned["game_id"].duplicated(keep=False)
        ]["game_id"].value_counts().head(20)
    )
# %%
import joblib

white_model = joblib.load(
    "final_chess_model/white_elo_stack_model.joblib"
)

black_model = joblib.load(
    "final_chess_model/black_elo_stack_model.joblib"
)

print("White model:", type(white_model))
print("Black model:", type(black_model))

print("Expected input features:", white_model.n_features_in_)
print("Black model features:", black_model.n_features_in_)
# %%
