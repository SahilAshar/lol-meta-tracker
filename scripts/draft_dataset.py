"""Build the draft-decision dataset for the next-pick model.

Explodes each game into 20 ordered draft decisions (10 bans, 10 picks) and, for
each decision, emits one row per *available* candidate champion with point-in-time
features. Availability accounts for champions already picked/banned this game and,
in fearless leagues, champions used by either team earlier in the same series.

v0.5 adds role-constraint features: each champion gets a trailing-window role
distribution (share of games at top/jng/mid/bot/sup), a team's picks-so-far are
probabilistically assigned to roles by enumerating role permutations weighted by
those distributions (so flex picks like Poppy stay ambiguous until another pick
resolves them), and each candidate is scored on how well it fills the roles the
relevant team still has open. For bans the relevant team is the opponent, since
bans target what the opponent could pick next.

v0.7 adds champion-pair synergy/counter features: trailing-window together and
head-to-head records for champion pairs, scored against the picks already
locked on each side. pair_syn is the candidate's mean shrunk win rate alongside
the reference team's locked picks (the team that would play the candidate: own
for picks, the opponent's for bans); pair_ctr is its mean shrunk win rate
versus the other side's locked picks. The pointwise model otherwise cannot see
composition interactions at all.

v0.6 adds per-player pool features: each (player, champion) pair gets a
trailing-180d game/win history, each team's current player in each role is
inferred from its most recent prior game (handles subs by recency), and each
candidate is scored on how much of the relevant players' pools it represents
(player_pool) and how well those players perform on it (player_wr, shrunk
toward 0.5). Role weighting reuses the v0.5 open-role probabilities, so after
four picks the remaining role's player dominates the score. For bans the
relevant roster is the opponent's — bans target what their players are
dangerous on in their open roles.

Draft order follows Oracle's Elixir's firstPick flag. Blue always opened the
draft through 2025; from 2026 the team with First Selection can take side or
pick order, and red opens most major-league games. Slot k of the sequence always
means the same turn (e.g. seq 7 is the opening pick); is_blue is the map side
of the team acting and is_first says whether that team opened the draft.

v0.8 extends the build across seasons (--years 2024 2025 2026). All rolling
windows are date-based and end the day before each game, so multi-year data
composes without leakage; windows that span the off-season simply see the tail
of the previous season, which is exactly what a trailing window should do.
Fearless detection runs per (league, year) because leagues switched formats
between seasons. A compact per-decision sequence table is also written for
sequence models (draft_sequences*.parquet).

Rung 2 (docs/2026-07-25-rung2-transfer-spec.md) adds two soloq-informed
candidate features from the static lift tables (soloq_lift_tables.py, games
before 2026-07-01): soloq_role_wr is the candidate's role-aware soloq strength
prior (expected champ@role WR under P(candidate plays r), where P(r) is the
candidate's trailing role-share distribution masked by the reference team's
open-role probabilities and normalized); soloq_ctr_score sums, over the other
side's locked picks, the expected same-role soloq counter lift, weighting by
P(candidate plays r) x P(locked pick plays r) with the locked side's role
assignment marginalized by the same permutation enumeration as
role_open_probs. After rung 1c's GO, soloq_syn_score does the same over the
REFERENCE team's locked picks with the four priority-vector duo lifts (a
candidate can occupy either slot of a vector). Decisions before soloq
coverage (2026-06-08) get neutral values (0.5 / 0.0 / 0.0) — the tables
cannot causally inform them.

Output: data/processed/draft_decisions.parquet (single year)
        data/processed/draft_decisions_multi.parquet (multi-year)
        plus draft_sequences[_multi].parquet
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from common import CURRENT_YEAR, DATA_PROCESSED, raw_csv_path
from soloq_lift_tables import (DEFAULT_FLOOR_ISO, SYN_VECTORS, load_tables,
                               pro_arrays)

LEAGUES = ["LCK", "LPL", "LEC", "LCS", "MSI", "EWC", "FST"]

# First day of soloq coverage: decisions before it get neutral placeholders.
# Must match the floor the lift tables were built at — build() asserts this
# against the table's own recorded floor rather than trusting the caller, so a
# mismatched pair fails loudly instead of producing a quietly wrong dataset.
SOLOQ_START = pd.Timestamp(DEFAULT_FLOOR_ISO)
SOLOQ_TO_PRO_ROLE = {"TOP": "top", "JUNGLE": "jng", "MIDDLE": "mid",
                     "BOTTOM": "bot", "UTILITY": "sup"}

RATE_WINDOW_DAYS = 28  # global champion pick/ban rates
USAGE_WINDOW_DAYS = 56  # team-specific champion usage
ROLE_WINDOW_DAYS = 120  # per-champion role distributions
POOL_WINDOW_DAYS = 180  # per-player champion pools
PAIR_WINDOW_DAYS = 180  # champion-pair synergy/counter stats
MIN_ROLE_GAMES = 5  # below this, back off to uniform over ever-played roles

ROLES = ["top", "jng", "mid", "bot", "sup"]

# (sequence index, decision type, side, per-team ordinal), standard tournament
# draft with blue opening. Use draft_sequence(first) for the order of a real game.
DRAFT_SEQUENCE = [
    (1, "ban", "Blue", 1), (2, "ban", "Red", 1), (3, "ban", "Blue", 2),
    (4, "ban", "Red", 2), (5, "ban", "Blue", 3), (6, "ban", "Red", 3),
    (7, "pick", "Blue", 1), (8, "pick", "Red", 1), (9, "pick", "Red", 2),
    (10, "pick", "Blue", 2), (11, "pick", "Blue", 3), (12, "pick", "Red", 3),
    (13, "ban", "Red", 4), (14, "ban", "Blue", 4), (15, "ban", "Red", 5),
    (16, "ban", "Blue", 5),
    (17, "pick", "Red", 4), (18, "pick", "Blue", 4), (19, "pick", "Blue", 5),
    (20, "pick", "Red", 5),
]
OTHER_SIDE = {"Blue": "Red", "Red": "Blue"}


def draft_sequence(first: str) -> list[tuple[int, str, str, int]]:
    """The 20 draft turns when `first` ("Blue" or "Red") opens the draft."""
    if first == "Blue":
        return DRAFT_SEQUENCE
    return [(seq, d, OTHER_SIDE[side], n) for seq, d, side, n in DRAFT_SEQUENCE]


def first_pick_sides(teams: pd.DataFrame) -> dict[str, str]:
    """gameid -> side that opened the draft. Fails if the flag is unusable,
    because guessing blue silently corrupts every draft state in the game."""
    flagged = teams[teams.firstPick == 1]
    first = flagged.drop_duplicates("gameid").set_index("gameid").side
    bad = set(teams.gameid) - set(first.index)
    bad |= set(flagged.gameid[flagged.gameid.duplicated()])
    if bad:
        raise ValueError(f"{len(bad)} games without exactly one first-pick team, "
                         f"e.g. {sorted(bad)[:3]}")
    return first.to_dict()


def series_ids(teams: pd.DataFrame) -> dict[str, int]:
    """gameid -> series id. A new series starts when a team pair's `game` number
    stops increasing or more than a day passes. Calendar days are not enough: series
    cross midnight UTC, and two teams can play separate matches on one day."""
    games = teams.groupby("gameid").agg(
        league=("league", "first"), date=("date", "first"), game=("game", "first"),
        pair=("teamname", lambda s: tuple(sorted(s.astype(str)))),
    ).sort_values(["date", "game"])
    out: dict[str, int] = {}
    last: dict[tuple, tuple] = {}  # (league, pair) -> (series id, game, date)
    for gameid, g in games.iterrows():
        key = (g.league, g["pair"])
        prev = last.get(key)
        same = (prev is not None and g.game > prev[1]
                and g.date - prev[2] <= pd.Timedelta(days=1))
        sid = prev[0] if same else len(out)
        out[gameid] = sid
        last[key] = (sid, g.game, g.date)
    return out


def load_games(years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for year in years:
        path = raw_csv_path(year)
        if not path.exists():
            raise FileNotFoundError(f"missing {path} — run download_data.py --year {year}")
        frames.append(pd.read_csv(path, low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    df = df[df.league.isin(LEAGUES)].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["day"] = df["date"].dt.normalize()

    # OE occasionally carries the same game under two gameids (e.g. HLE-JDG at
    # EWC 2026-07-16). Keep the first gameid per (timestamp, teams, champions).
    sig = df[df.position != "team"].groupby("gameid").agg(
        date=("date", "first"),
        champ_sig=("champion", frozenset),
        team_sig=("teamname", frozenset),
    )
    keep = sig.sort_index().drop_duplicates(
        subset=["date", "champ_sig", "team_sig"], keep="first"
    ).index
    dropped = sig.index.difference(keep)
    if len(dropped):
        print(f"dropping {len(dropped)} duplicate game record(s): {list(dropped)}")
        df = df[df.gameid.isin(keep)]

    players = df[df.position != "team"].copy()
    teams = df[df.position == "team"].copy()
    return players, teams


def detect_fearless(
    players: pd.DataFrame, series: dict[str, int],
) -> set[tuple[str, int]]:
    """A (league, year) is fearless if champions never repeat within a series.

    Detected per season: several leagues adopted fearless draft between 2024
    and 2026, so a single all-time flag per league would mislabel early years.
    """
    fearless = set()
    for (lg, yr), lgdf in players.groupby(["league", players.day.dt.year]):
        champs = lgdf.groupby("gameid")["champion"].apply(set)
        overlaps = pairs = 0
        by_series: dict[int, list[str]] = {}
        for gid in champs.index:
            by_series.setdefault(series[gid], []).append(gid)
        for gids in by_series.values():
            for i in range(len(gids)):
                for j in range(i + 1, len(gids)):
                    pairs += 1
                    overlaps += len(champs[gids[i]] & champs[gids[j]])
        if overlaps == 0:
            fearless.add((lg, yr))
        print(f"  fearless[{lg} {yr}]: {overlaps == 0} "
              f"({pairs} same-series game pairs, {overlaps} champion overlaps)")
    return fearless


def window_before(
    cum: np.ndarray, didx: dict, day: pd.Timestamp, days: int
) -> np.ndarray:
    """Sum a cumulative matrix over [day - days, day - 1], strictly before `day`."""
    hi = didx[day] - 1
    lo = hi - days
    zero = np.zeros(cum.shape[1], dtype=np.float32) if cum.ndim == 2 else 0.0
    top = cum[hi] if hi >= 0 else zero
    bot = cum[lo] if lo >= 0 else zero
    return top - bot


class RollingRates:
    """Point-in-time champion rates and team usage, as of the day before a game."""

    def __init__(self, players: pd.DataFrame, teams: pd.DataFrame, champs: list[str]):
        self.champs = champs
        self.cidx = {c: i for i, c in enumerate(champs)}
        start = players.day.min()
        self.days = pd.date_range(start, players.day.max())
        self.didx = {d: i for i, d in enumerate(self.days)}
        n_days, n_champs = len(self.days), len(champs)

        # Daily counts -> cumulative matrices (days x champs).
        def cum_matrix(counts: pd.Series) -> np.ndarray:
            mat = np.zeros((n_days, n_champs), dtype=np.float32)
            for (day, champ), n in counts.items():
                if champ in self.cidx:
                    mat[self.didx[day], self.cidx[champ]] = n
            return mat.cumsum(axis=0)

        self.cum_picked = cum_matrix(
            players.groupby(["day", "champion"]).gameid.nunique()
        )
        bans = teams[["day", "gameid", "ban1", "ban2", "ban3", "ban4", "ban5"]].melt(
            id_vars=["day", "gameid"],
            value_name="champion",
        ).dropna(subset=["champion"])
        self.cum_banned = cum_matrix(bans.groupby(["day", "champion"]).gameid.nunique())

        # Per-role cumulative pick counts (one days x champs matrix per role).
        self.cum_role = [
            cum_matrix(
                players[players.position == r]
                .groupby(["day", "champion"])
                .gameid.nunique()
            )
            for r in ROLES
        ]

        games_per_day = players.groupby("day").gameid.nunique()
        daily_games = np.zeros(n_days, dtype=np.float32)
        for day, n in games_per_day.items():
            daily_games[self.didx[day]] = n
        self.cum_games = daily_games.cumsum()

        # Per-team cumulative usage (days x champs) and games played.
        self.team_cum: dict[str, np.ndarray] = {}
        self.team_games: dict[str, np.ndarray] = {}
        for team, tdf in players.groupby("teamname"):
            mat = np.zeros((n_days, n_champs), dtype=np.float32)
            for (day, champ), n in tdf.groupby(["day", "champion"]).gameid.nunique().items():
                if champ in self.cidx:
                    mat[self.didx[day], self.cidx[champ]] = n
            self.team_cum[team] = mat.cumsum(axis=0)
            g = np.zeros(n_days, dtype=np.float32)
            for day, n in tdf.groupby("day").gameid.nunique().items():
                g[self.didx[day]] = n
            self.team_games[team] = g.cumsum()

    def _window(self, cum: np.ndarray, day: pd.Timestamp, days: int) -> np.ndarray:
        """Sum over [day - days, day - 1], i.e. strictly before the game day."""
        return window_before(cum, self.didx, day, days)

    def global_rates(self, day: pd.Timestamp) -> tuple[np.ndarray, np.ndarray]:
        games = self._window(self.cum_games, day, RATE_WINDOW_DAYS)
        games = max(games, 1.0)
        pick = self._window(self.cum_picked, day, RATE_WINDOW_DAYS) / games
        ban = self._window(self.cum_banned, day, RATE_WINDOW_DAYS) / games
        return pick, ban

    def role_shares(self, day: pd.Timestamp) -> np.ndarray:
        """(n_champs x 5) role distribution over the trailing ROLE_WINDOW_DAYS.

        Champions with fewer than MIN_ROLE_GAMES windowed games back off to a
        uniform distribution over roles they had ever played before `day`, then
        to fully uniform if they had never been seen.
        """
        win = np.stack(
            [self._window(m, day, ROLE_WINDOW_DAYS) for m in self.cum_role]
        )  # (5, n_champs)
        hi = self.didx[day] - 1
        ever = (
            np.stack([m[hi] for m in self.cum_role]) > 0
            if hi >= 0
            else np.zeros_like(win, dtype=bool)
        )
        shares = np.full_like(win, 1 / len(ROLES))
        tot = win.sum(axis=0)
        ok = tot >= MIN_ROLE_GAMES
        shares[:, ok] = win[:, ok] / tot[ok]
        backoff = ~ok & (ever.sum(axis=0) > 0)
        shares[:, backoff] = ever[:, backoff] / ever[:, backoff].sum(axis=0)
        return shares.T

    def team_usage(self, team: str, day: pd.Timestamp) -> np.ndarray:
        if team not in self.team_cum:
            return np.zeros(len(self.champs), dtype=np.float32)
        games = max(self._window(self.team_games[team], day, USAGE_WINDOW_DAYS), 1.0)
        return self._window(self.team_cum[team], day, USAGE_WINDOW_DAYS) / games


class PlayerPools:
    """Point-in-time per-player champion history and per-team role rosters.

    Champion pools use the same as-of-yesterday discipline as RollingRates: a
    trailing POOL_WINDOW_DAYS window ending the day before the game. The
    current five players for a team come from the team's most recent game
    strictly before the game day (so subs resolve by recency), but each member
    is assigned to the role they have played most historically rather than the
    single game's labels — OE occasionally scrambles position labels within a
    game (e.g. Gen.G 2026-07-17: Chovy "bot", Duro "mid"), and one bad game
    must not corrupt the roster used for the next game day.
    """

    def __init__(
        self,
        players: pd.DataFrame,
        champs: list[str],
        cidx: dict[str, int],
        didx: dict,
    ):
        self.cidx = cidx
        self.didx = didx
        n_days, n_champs = len(didx), len(champs)

        # Per-player cumulative (days x champs) games and wins.
        self.games: dict[str, np.ndarray] = {}
        self.wins: dict[str, np.ndarray] = {}
        agg = players.groupby(["playername", "day", "champion"]).agg(
            n=("gameid", "nunique"), w=("result", "sum")
        )
        for player, pdf in agg.groupby(level="playername"):
            g = np.zeros((n_days, n_champs), dtype=np.float32)
            w = np.zeros((n_days, n_champs), dtype=np.float32)
            for (_, day, champ), row in pdf.iterrows():
                if champ in cidx:
                    g[didx[day], cidx[champ]] = row["n"]
                    w[didx[day], cidx[champ]] = row["w"]
            self.games[player] = g.cumsum(axis=0)
            self.wins[player] = w.cumsum(axis=0)

        # Per-player cumulative games by role (days x 5), for role assignment.
        self.pos_cum: dict[str, np.ndarray] = {}
        pos_counts = players[players.position.isin(ROLES)].groupby(
            ["playername", "day", "position"]
        ).gameid.nunique()
        for player, pdf in pos_counts.groupby(level="playername"):
            m = np.zeros((n_days, len(ROLES)), dtype=np.float32)
            for (_, day, pos), n in pdf.items():
                m[didx[day], ROLES.index(pos)] = n
            self.pos_cum[player] = m.cumsum(axis=0)

        # Per-team lineup timeline: (date, day, {role: player}) sorted by date.
        self.lineups: dict[str, list] = {}
        for (team, _), gdf in players.groupby(["teamname", "gameid"]):
            self.lineups.setdefault(team, []).append(
                (gdf.date.iloc[0], gdf.day.iloc[0], dict(zip(gdf.position, gdf.playername)))
            )
        for team in self.lineups:
            self.lineups[team].sort(key=lambda t: t[0])

    def roster(self, team: str, day: pd.Timestamp) -> dict[str, str]:
        """Current roster: membership from the team's most recent game strictly
        before `day`, roles from each member's historical majority position."""
        last: dict[str, str] = {}
        for _, gday, lineup in self.lineups.get(team, []):
            if gday < day:
                last = lineup
            else:
                break
        hi = self.didx[day] - 1
        if not last or hi < 0:
            return last
        members = set(last.values())
        # Greedy highest-count (player, role) assignment as of the day before.
        cands = sorted(
            (
                (cnt, p, r_i)
                for p in members
                if p in self.pos_cum
                for r_i, cnt in enumerate(self.pos_cum[p][hi])
                if cnt > 0
            ),
            key=lambda t: -t[0],
        )
        assigned: dict[str, str] = {}
        used: set[str] = set()
        for _, p, r_i in cands:
            if p not in used and ROLES[r_i] not in assigned:
                assigned[ROLES[r_i]] = p
                used.add(p)
        # Fall back to the game's own labels for anyone left unresolved.
        for r, p in last.items():
            if p not in used and r not in assigned:
                assigned[r] = p
                used.add(p)
        return assigned

    def share_vec(self, player: str, day: pd.Timestamp) -> np.ndarray:
        """Each champion's share of the player's windowed games."""
        g = window_before(self.games[player], self.didx, day, POOL_WINDOW_DAYS)
        tot = g.sum()
        return g / tot if tot > 0 else g

    def wr_vec(self, player: str, day: pd.Timestamp) -> np.ndarray:
        """Shrunk per-champion win rate, (wins+2)/(games+4); 0.5 when unplayed."""
        g = window_before(self.games[player], self.didx, day, POOL_WINDOW_DAYS)
        w = window_before(self.wins[player], self.didx, day, POOL_WINDOW_DAYS)
        return (w + 2.0) / (g + 4.0)


class PairStats:
    """Point-in-time champion-pair together/versus records.

    Four cumulative (days x champs x champs) tensors: games and wins for pairs
    on the same team (together) and on opposing teams (versus, wins from the
    first champion's perspective). Queried with the same as-of-yesterday
    trailing window as the other rolling stats.
    """

    def __init__(
        self,
        players: pd.DataFrame,
        cidx: dict[str, int],
        didx: dict,
    ):
        self.cidx = cidx
        self.didx = didx
        n_days, n_champs = len(didx), len(cidx)
        shape = (n_days, n_champs, n_champs)
        tg = np.zeros(shape, dtype=np.float32)
        tw = np.zeros(shape, dtype=np.float32)
        vg = np.zeros(shape, dtype=np.float32)
        vw = np.zeros(shape, dtype=np.float32)

        game_day = players.groupby("gameid").day.first()
        sides = players.groupby(["gameid", "side"]).agg(
            champs=("champion", list), won=("result", "max")
        )
        for gameid, teams in sides.groupby(level=0):
            if len(teams) != 2:
                continue
            d = didx[game_day[gameid]]
            rec = [
                ([cidx[c] for c in row.champs if isinstance(c, str) and c in cidx],
                 float(row.won))
                for _, row in teams.iterrows()
            ]
            for ix, won in rec:
                for i, a in enumerate(ix):
                    for b in ix[i + 1:]:
                        tg[d, a, b] += 1; tg[d, b, a] += 1
                        tw[d, a, b] += won; tw[d, b, a] += won
            (ix_a, won_a), (ix_b, won_b) = rec
            for a in ix_a:
                for b in ix_b:
                    vg[d, a, b] += 1; vg[d, b, a] += 1
                    vw[d, a, b] += won_a; vw[d, b, a] += won_b
        self.tg, self.tw = tg.cumsum(axis=0), tw.cumsum(axis=0)
        self.vg, self.vw = vg.cumsum(axis=0), vw.cumsum(axis=0)

    def _pair_wr(
        self, games: np.ndarray, wins: np.ndarray, day: pd.Timestamp, cols: list[int]
    ) -> np.ndarray:
        """Mean shrunk win rate of every champion with/against `cols` champs."""
        hi = self.didx[day] - 1
        lo = hi - PAIR_WINDOW_DAYS
        n = games.shape[1]
        if not cols or hi < 0:
            return np.full(n, 0.5, dtype=np.float32)
        g = games[hi][:, cols] - (games[lo][:, cols] if lo >= 0 else 0.0)
        w = wins[hi][:, cols] - (wins[lo][:, cols] if lo >= 0 else 0.0)
        return ((w + 2.0) / (g + 4.0)).mean(axis=1).astype(np.float32)

    def synergy(self, day: pd.Timestamp, with_champs: list[int]) -> np.ndarray:
        return self._pair_wr(self.tg, self.tw, day, with_champs)

    def counter(self, day: pd.Timestamp, vs_champs: list[int]) -> np.ndarray:
        return self._pair_wr(self.vg, self.vw, day, vs_champs)


def role_open_probs(
    picks: list[str], shares: np.ndarray, cidx: dict[str, int]
) -> np.ndarray:
    """P(each role is still open) given a team's picks so far.

    Enumerates all assignments of the picked champions to distinct roles,
    weighting each assignment by the product of the champions' role-shares,
    then marginalizes. A flex pick (Poppy: jng/sup) keeps both roles partially
    open until another pick's assignment resolves it.
    """
    open_p = np.ones(len(ROLES), dtype=np.float32)
    idx = [cidx[c] for c in picks if c in cidx]
    if not idx:
        return open_p
    # Smooth so a set of picks whose shares contradict every permutation
    # (e.g. two pure-mid champions) still yields a distribution.
    s = shares[idx] + 1e-3
    filled = np.zeros(len(ROLES))
    total = 0.0
    for perm in itertools.permutations(range(len(ROLES)), len(idx)):
        w = 1.0
        for i, r in enumerate(perm):
            w *= s[i, r]
        total += w
        for r in perm:
            filled[r] += w
    return (open_p - filled / total).astype(np.float32)


def role_assign_probs(
    picks: list[str], shares: np.ndarray, cidx: dict[str, int]
) -> list[tuple[int, np.ndarray]]:
    """Marginal P(each locked pick plays role r), by the same permutation
    enumeration as role_open_probs (assignments to distinct roles weighted by
    the product of role-shares, then marginalized per pick)."""
    idx = [cidx[c] for c in picks if c in cidx]
    if not idx:
        return []
    s = shares[idx] + 1e-3
    marg = np.zeros((len(idx), len(ROLES)))
    total = 0.0
    for perm in itertools.permutations(range(len(ROLES)), len(idx)):
        w = 1.0
        for i, r in enumerate(perm):
            w *= s[i, r]
        total += w
        for i, r in enumerate(perm):
            marg[i, r] += w
    marg /= total
    return list(zip(idx, marg))


def build(years: list[int], soloq_floor: str = DEFAULT_FLOOR_ISO,
          table_path=None, out_suffix: str | None = None) -> pd.DataFrame:
    soloq_start = pd.Timestamp(soloq_floor)
    # Checked before any loading: a floor/table mismatch is a config error and
    # should cost a second, not the whole build.
    sq_tables = load_tables(table_path)
    table_floor = sq_tables.get("soloq_coverage_start")
    if table_floor != soloq_floor:
        raise SystemExit(
            f"floor mismatch: dataset asked for {soloq_floor}, but "
            f"{table_path or 'the canonical table'} was built at "
            f"{table_floor!r}. Rebuild it with "
            f"`python3 scripts/soloq_lift_tables.py --floor {soloq_floor}`.")
    players, teams = load_games(years)
    champs = sorted(players.champion.dropna().unique())
    cidx = {c: i for i, c in enumerate(champs)}
    series = series_ids(teams)
    first_side = first_pick_sides(teams)
    fearless_leagues = detect_fearless(players, series)
    print(f"champions: {len(champs)}, fearless league-years: {sorted(fearless_leagues)}")

    rates = RollingRates(players, teams, champs)
    pools = PlayerPools(players, champs, cidx, rates.didx)
    pairs = PairStats(players, cidx, rates.didx)

    # Static soloq lift tables (rung 2). W_sq[i, r] = soloq_wr(champ_i@r),
    # C_sq[r, i, j] = soloq_ctr(champ_i, champ_j | r) antisymmetric,
    # S_sq[v, i, j] = duo lift for priority vector v with i in the first slot.
    W_sq, C_sq, S_sq, sq_coverage = pro_arrays(champs, sq_tables)
    print(f"soloq bridge: {sq_coverage['matched']}/{sq_coverage['pro_champs']} "
          f"champs matched (misses: {sq_coverage['misses']})")
    print(f"soloq floor: {soloq_floor} (table earliest game "
          f"{sq_tables.get('soloq_observed_start')}, "
          f"{sq_tables.get('clean_games')} games)")
    # Priority vectors as pro-role indices (slot order preserved).
    syn_vec_idx = [(ROLES.index(SOLOQ_TO_PRO_ROLE[ra]),
                    ROLES.index(SOLOQ_TO_PRO_ROLE[rb]))
                   for ra, rb in SYN_VECTORS]

    # One record per game with both teams' ordered picks/bans.
    game_rows = {}
    for _, row in teams.iterrows():
        rec = game_rows.setdefault(
            row.gameid,
            {"date": row.date, "day": row.day, "league": row.league},
        )
        rec[row.side] = {
            "team": row.teamname,
            "bans": [row[f"ban{i}"] for i in range(1, 6)],
            "picks": [row[f"pick{i}"] for i in range(1, 6)],
        }

    # Champions used so far in each series, for fearless state.
    series_prior: dict[int, list] = {}
    role_share_cache: dict[pd.Timestamp, np.ndarray] = {}
    pool_cache: dict[tuple[str, pd.Timestamp], tuple[np.ndarray, np.ndarray]] = {}
    roster_cache: dict[tuple[str, pd.Timestamp], dict[str, str]] = {}
    bad_rosters: set[str] = set()
    out = []
    seq_rows = []  # compact per-decision table for sequence models
    skipped = 0
    for gameid, rec in sorted(game_rows.items(), key=lambda kv: kv[1]["date"]):
        if "Blue" not in rec or "Red" not in rec:
            skipped += 1
            continue
        picks_ok = all(
            isinstance(c, str)
            for s in ("Blue", "Red")
            for c in rec[s]["picks"]
        )
        if not picks_ok:
            skipped += 1
            continue

        league, day = rec["league"], rec["day"]
        skey = series[gameid]
        first = first_side[gameid]
        fearless = (league, day.year) in fearless_leagues
        unavailable_series = (
            set().union(*series_prior.get(skey, [set()])) if fearless else set()
        )

        pick_rate, ban_rate = rates.global_rates(day)
        presence = pick_rate + ban_rate
        usage = {
            s: rates.team_usage(rec[s]["team"], day) for s in ("Blue", "Red")
        }
        if day not in role_share_cache:
            role_share_cache[day] = rates.role_shares(day)
        shares = role_share_cache[day]

        taken = set(unavailable_series)  # champs unavailable at draft start
        picks_so_far: dict[str, list[str]] = {"Blue": [], "Red": []}
        game_num = len(series_prior.get(skey, []))
        series_prior_str = "|".join(sorted(unavailable_series))
        for seq, dtype, side, ordinal in draft_sequence(first):
            actual = rec[side]["bans" if dtype == "ban" else "picks"][ordinal - 1]
            if not isinstance(actual, str):
                continue  # missed ban: no decision was made, state unchanged
            seq_rows.append({
                "gameid": gameid, "date": rec["date"], "league": league,
                "seq": seq, "is_ban": int(dtype == "ban"),
                "is_blue": int(side == "Blue"), "is_first": int(side == first),
                "ordinal": ordinal,
                "fearless": int(fearless), "game_in_series": game_num + 1,
                "team": rec[side]["team"], "champion": actual,
                "series_prior": series_prior_str,
                # decisions whose champion was never picked in-sample have no
                # candidate rows in the pointwise dataset; sequence models must
                # skip them at loss/eval time to stay comparable
                "in_candidates": int(actual in cidx),
            })
            if actual not in cidx:
                taken.add(actual)
                if dtype == "pick":
                    picks_so_far[side].append(actual)
                continue
            opp = "Red" if side == "Blue" else "Blue"
            avail = [c for c in champs if c not in taken]
            ci = np.array([cidx[c] for c in avail])
            n = len(avail)
            # Role need is scored against the team whose next pick is at stake:
            # own open roles for picks, the opponent's for bans.
            ref = side if dtype == "pick" else opp
            p_open = role_open_probs(picks_so_far[ref], shares, cidx)
            cand_shares = shares[ci]  # (n_avail x 5)

            # Per-player pool features against the reference team's roster.
            ref_team = rec[ref]["team"]
            rkey = (ref_team, day)
            if rkey not in roster_cache:
                roster_cache[rkey] = pools.roster(ref_team, day)
            roster = roster_cache[rkey]
            if roster and len(set(roster.values())) != 5 and ref_team not in bad_rosters:
                bad_rosters.add(ref_team)
                print(f"warning: inferred roster for {ref_team} on {day.date()} "
                      f"has {len(set(roster.values()))} distinct players: {roster}")
            pool_vec = np.zeros(len(champs), dtype=np.float32)
            wr_vec = np.zeros(len(champs), dtype=np.float32)
            for r_i, r in enumerate(ROLES):
                player = roster.get(r)
                if player is None or player not in pools.games:
                    wr_vec += p_open[r_i] * 0.5  # neutral prior, matches shrinkage
                    continue
                pkey = (player, day)
                if pkey not in pool_cache:
                    pool_cache[pkey] = (
                        pools.share_vec(player, day),
                        pools.wr_vec(player, day),
                    )
                sv, wv = pool_cache[pkey]
                pool_vec += p_open[r_i] * sv
                wr_vec += p_open[r_i] * wv

            # Pair features vs the locked picks on each side. The reference
            # team (would play the candidate) is `ref`; the other side is
            # whoever the candidate would be played against.
            other = opp if ref == side else side
            ref_picked = [cidx[c] for c in picks_so_far[ref] if c in cidx]
            other_picked = [cidx[c] for c in picks_so_far[other] if c in cidx]
            pair_syn = pairs.synergy(day, ref_picked)
            pair_ctr = pairs.counter(day, other_picked)

            # Soloq-informed candidate features (neutral before coverage:
            # the static table cannot causally inform earlier decisions).
            if day >= soloq_start:
                P_cand = cand_shares * p_open[None, :]
                rs = P_cand.sum(axis=1, keepdims=True)
                P_cand = np.where(rs > 1e-9,
                                  P_cand / np.clip(rs, 1e-12, None),
                                  cand_shares)
                soloq_role_wr = (P_cand * W_sq[ci]).sum(axis=1)
                soloq_ctr_score = np.zeros(n, dtype=np.float64)
                for oi, q in role_assign_probs(picks_so_far[other], shares, cidx):
                    soloq_ctr_score += (P_cand * (C_sq[:, ci, oi].T * q)).sum(axis=1)
                # Duo lift vs the REFERENCE team's locked picks: for each
                # priority vector (ra, rb) the candidate can sit in either
                # slot, weighted P(cand@slot) x P(teammate@other slot).
                soloq_syn_score = np.zeros(n, dtype=np.float64)
                for oi, q in role_assign_probs(picks_so_far[ref], shares, cidx):
                    for v, (ra_i, rb_i) in enumerate(syn_vec_idx):
                        soloq_syn_score += (
                            P_cand[:, ra_i] * q[rb_i] * S_sq[v, ci, oi]
                            + P_cand[:, rb_i] * q[ra_i] * S_sq[v, oi, ci])
            else:
                soloq_role_wr = np.full(n, 0.5, dtype=np.float64)
                soloq_ctr_score = np.zeros(n, dtype=np.float64)
                soloq_syn_score = np.zeros(n, dtype=np.float64)
            out.append(pd.DataFrame({
                "gameid": gameid,
                "date": rec["date"],
                "league": league,
                "seq": seq,
                "is_ban": int(dtype == "ban"),
                "phase2": int(seq > 12),
                "is_blue": int(side == "Blue"),
                "is_first": int(side == first),
                "ordinal": ordinal,
                "fearless": int(fearless),
                "game_in_series": game_num + 1,
                "team": rec[side]["team"],
                "candidate": avail,
                "pick_rate": pick_rate[ci],
                "ban_rate": ban_rate[ci],
                "presence": presence[ci],
                "team_usage": usage[side][ci],
                "opp_usage": usage[opp][ci],
                "role_need": cand_shares @ p_open,
                "role_overlap_max": (cand_shares * p_open).max(axis=1),
                "player_pool": pool_vec[ci],
                "player_wr": wr_vec[ci],
                "pair_syn": pair_syn[ci],
                "pair_ctr": pair_ctr[ci],
                "soloq_role_wr": soloq_role_wr.astype(np.float32),
                "soloq_ctr_score": soloq_ctr_score.astype(np.float32),
                "soloq_syn_score": soloq_syn_score.astype(np.float32),
                "label": [int(c == actual) for c in avail],
            }))
            taken.add(actual)
            if dtype == "pick":
                picks_so_far[side].append(actual)

        used_this_game = {
            c for s in ("Blue", "Red") for c in rec[s]["picks"] if isinstance(c, str)
        }
        series_prior.setdefault(skey, []).append(used_this_game)

    ds = pd.concat(out, ignore_index=True)
    n_games = ds.gameid.nunique()
    n_decisions = ds.groupby(["gameid", "seq"]).ngroups
    print(f"games: {n_games}, decisions: {n_decisions}, rows: {len(ds)}, skipped games: {skipped}")
    uniq = ds.drop_duplicates(["gameid", "seq"])
    for yr, ydf in uniq.groupby(uniq.date.dt.year):
        print(f"  {yr}: {ydf.gameid.nunique()} games, {len(ydf)} decisions")

    suffix = ("" if years == [CURRENT_YEAR] else "_multi") \
        if out_suffix is None else out_suffix
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(DATA_PROCESSED / f"draft_decisions{suffix}.parquet", index=False)
    seq_ds = pd.DataFrame(seq_rows)
    seq_ds.to_parquet(DATA_PROCESSED / f"draft_sequences{suffix}.parquet", index=False)
    print(f"sequence table: {len(seq_ds)} decisions "
          f"({(seq_ds.in_candidates == 0).sum()} outside the candidate vocab)")
    return ds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--years", type=int, nargs="+", default=[CURRENT_YEAR],
        help="seasons to include (default: current year only)",
    )
    parser.add_argument(
        "--soloq-floor", default=DEFAULT_FLOOR_ISO,
        help="decisions before this date get neutral soloq features; must "
             f"match the lift table's own floor (default {DEFAULT_FLOOR_ISO})",
    )
    parser.add_argument(
        "--soloq-tables", default=None,
        help="lift-table JSON to read (default: the canonical table)",
    )
    parser.add_argument(
        "--out-suffix", default=None,
        help="suffix for the output parquets, e.g. '_floor0501' — use for "
             "sweep arms so the production dataset is not clobbered",
    )
    a = parser.parse_args()
    build(sorted(a.years), soloq_floor=a.soloq_floor,
          table_path=a.soloq_tables, out_suffix=a.out_suffix)
