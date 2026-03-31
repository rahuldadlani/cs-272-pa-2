# 6×6 Checkers (AEC)

A two-player competitive 6×6 checkers environment following the [PettingZoo AEC API](https://pettingzoo.farama.org/api/aec/).

---

## Environment Description

Two players (`player_0` and `player_1`) take turns moving checkers pieces on a 6×6 board.

Standard checkers rules: pieces can only move on dark squares, captures are mandatory, jump moves can be chained, and pieces turn into kings at the opposite end of the board.

**Board symbols:**

| Symbol | Meaning |
|---|---|
| `.` | Empty square |
| `o` | `player_0` piece |
| `x` | `player_1` piece |
| `O` | `player_0` king |
| `X` | `player_1` king |

---

## Observation Space

Each agent receives a `Dict` observation with two keys:

### The actual observation itself `"observation"` — which looks like `Box(low=0, high=4, shape=(37,), dtype=int8)`

| Index | What it represents |
|---|---|
| `[0:36]` | Flattened 6×6 board, row-major. Each cell: `0`=empty, `1`=p0 piece, `2`=p1 piece, `3`=p0 king, `4`=p1 king |
| `[36]` | Turn indicator: `0` if observing agent is `player_0`, `1` if `player_1` |

### The action mask `"action_mask"` — which looks like `Box(low=0, high=1, shape=(82,), dtype=int8)`

Binary mask over the 82 possible actions. The actions are generated as a tuple of two items: the from square, the to square
`1`; `0` = illegal.

---

## Action Space

`Discrete(82)` — integer action index in `[0, 81]`.

Actions are encoded as **(from_dark_idx, to_dark_idx)** pairs over the 18 dark squares:

- **50 step actions** — single-diagonal moves
- **32 jump actions** — captures over an opponent piece
---

## Rewards

| Event | `player_0` | `player_1` |
|---|---|---|
| Win (opponent has no pieces or no legal moves) | `+1` | `-1` |
| Loss | `-1` | `+1` |
| All other steps | `0` | `0` |

Illegal actions are handled by `TerminateIllegalWrapper` (reward `−1` and the episode ends for that agent).

---

## Termination / Truncation

| Condition | Type |
|---|---|
| One player has no pieces remaining | `termination` |
| One player has no legal moves | `termination` |
| `num_moves >= max_cycles` (default 500) | `truncation` |

---