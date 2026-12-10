# AI Negotiation Agents for Business Deals

COMP 3106 project, Fall 2026.

Two businesses negotiate a deal over price, volume, delivery time, contract length and payment terms. Each side cares about these issues differently, and neither knows what the other wants. This project compares classic AI agents, a language model (LLM), and a **hybrid** agent in which classic AI makes every decision and a separate part only handles the talking.

## Setup

Needs Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[llm,anac,dev]"
python -m pytest
```

The trained Q-learning tables are included in `models/`, so no training is needed to run the agents.

## Demo

```bash
python -m demo.server
```

Open http://localhost:8000. You can negotiate against any agent, or watch two agents play one move at a time. For agents with an opponent model, the page shows how their guess about the other side changes after each offer.

## Agents

| Name | How it decides | File |
|---|---|---|
| `random` | Offers any deal better than walking away | `agents/concession.py` |
| `conceder` | Gives in early | `agents/concession.py` |
| `boulware` | Holds out until the deadline is close | `agents/concession.py` |
| `titfortat` | Concedes as much as the opponent does | `agents/concession.py` |
| `bayesian` | Fixed concession schedule; uses Bayes' rule to learn what the opponent wants and offers deals it should like | `agents/bayesian.py`, `opponent_model.py` |
| `qlearning` | Learns how fast to concede with tabular Q-learning | `agents/qlearning.py` |
| `llm` | A language model makes all decisions | `agents/llm_only.py` |
| `hybrid` | Q-learning decides how much to concede, the Bayesian model decides which deal to offer, and a talker writes and reads the messages | `agents/hybrid.py`, `talkers.py` |

There is also a `bluffer`, which plays like `boulware` but sends misleading messages such as "this is our final offer".

The hybrid's talker can be an LLM or a set of fixed phrases. The talker never sees the agent's private preferences. The only thing it passes to the planner is which issue the other side says matters most, and that counts as weak evidence.

## How a negotiation works

- The sides take turns for at most 20 turns. Each turn is either a new offer on all five issues or accepting the last offer.
- Each side scores a deal from 0 to 1 using its own hidden weights.
- Each side has a reservation value, which is what it gets if there is no deal.
- Scenarios are generated from a seed. In easy ones the two sides care about different issues, so good trades exist. In hard ones they care about the same issues.

## Experiments

Each command prints a table and saves it in `results/`.

| Command | What it does |
|---|---|
| `python -m experiments.train` | Trains the Q-learning agents (about 10 minutes) |
| `python -m experiments.tournament` | Every agent against every other agent on 120 scenarios |
| `python -m negotiation.anac` | Downloads four ANAC competition scenarios |
| `python -m experiments.tournament --anac` | The same tournament on those scenarios |
| `python -m experiments.opponent_accuracy` | Compares the Bayesian model's guesses to the truth |
| `python -m experiments.bluff` | Utility lost because of bluffing messages |
| `python -m experiments.ablation` | Removes parts of the hybrid agent |
| `python -m experiments.plots` | Draws the graphs in `results/figures/` |

These also use an LLM through the Claude API, which costs money. They need an `ANTHROPIC_API_KEY`. Use `--model` to choose the model and `--scenarios 3` for a small test first. Replies are saved in `.llm_cache/`, so repeating a run does not pay for the same calls twice.

```bash
python -m experiments.llm_tournament
python -m experiments.bluff --llm
python -m demo.server --llm
```

Training, trying out settings, and testing use separate sets of scenarios. `titfortat` is never used in training, so it shows how the learned agents do against a new strategy.

## Results so far

Mean utility over 120 test scenarios, with 95% confidence intervals:

![Tournament results](results/figures/tournament.png)

- The hybrid agent scores highest (0.659). It is significantly better than every other agent here (paired Wilcoxon tests, Holm-corrected, all p < 0.001).
- Both parts of its planner help. Without the opponent model the score in the ablation test drops from 0.649 to 0.601, and without Q-learning it drops to 0.607. Reading messages makes no significant difference.
- On the four ANAC scenarios the hybrid is only fourth (0.775, compared to 0.835 for `titfortat`). It was trained on generated scenarios, and what it learned does not fully carry over.
- In these runs the hybrid used fixed phrases, not an LLM.

With the LLM (Claude Sonnet 5.5, 15 test scenarios, `results/llm_tournament.txt` and `results/bluff_llm.txt`):

- The LLM-only agent scores 0.558, sixth of eight. The hybrid, using the LLM as its talker, scores 0.099 more (p < 0.001).
- The LLM-only agent is the only agent that loses utility to bluffing messages: 0.039 on average (95% CI 0.016 to 0.062; p = 0.15 after the Holm correction, so more scenarios are needed to confirm it). The hybrid with an LLM talker loses nothing.

## Project layout

```
negotiation/    environment, agents, opponent model, tournament and statistics
experiments/    scripts that train the agents and produce the results
demo/           web page and its local server
models/         trained Q-learning tables
results/        tables, raw data and graphs
tests/          automated tests
```

## References

- P. Faratin, C. Sierra, N. R. Jennings. Negotiation decision functions for autonomous agents. *Robotics and Autonomous Systems*, 1998. (Boulware, Conceder and tit-for-tat)
- K. Hindriks, D. Tykhonov. Opponent modelling in automated multi-issue negotiation using Bayesian learning. *AAMAS*, 2008. (opponent model)
- H. He, D. Chen, A. Balakrishnan, P. Liang. Decoupling strategy and generation in negotiation dialogues. *EMNLP*, 2018. (separating deciding from talking)
- [NegMAS](https://github.com/yasserfarouk/negmas), used to read the ANAC scenarios.
