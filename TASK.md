# Take-home: model serving + drift detection pipeline

## The scenario

We're handing you a small production model. It predicts whether a hotel search will
convert (`converted`, 0/1) from a handful of search-level features. It's been trained
once, on `candidate_data/historical_training.csv`, and it's currently just sitting there
as a pickle file. Nobody's productionized it yet. We'd like you to.

`candidate_data/production_stream/` simulates data arriving one day at a time after the
model was trained, one file per day (true `converted` labels included, so treat them as
ground truth arriving with a delay, not something a real system would have at prediction
time). Somewhere in that window, something about the world changes in a way the original
model doesn't know about. We won't tell you when, or what.

Here's what we're giving you to work with:

- `train.py`. Trains and saves the baseline model. Read its docstring.
- `helper_functions.py`. Has `compute_loss` and `check_drift`. Please use these rather
  than inventing your own, though you're welcome to replace `check_drift` if you think
  it's worth it. Just tell us why.
- `model_v0.pkl`, `candidate_data/historical_training.csv`, `candidate_data/production_stream/`.
- `requirements.txt`. Package names only, no versions pinned.

Not everything here is necessarily best practice. If you notice a gap, fixing it and
telling us why is a good look.

## What we'd like you to build

1. Serving for `model_v0` (or your own retrained version), built like it's actually
   going to production, not a bare function call. We'd also love to hear your take on
   these two, verbally in the walkthrough or as a paragraph in your write-up:
   - What architecture would you use to A/B test a genuinely different underlying
     algorithm, deployment included?
   - If a model you'd already promoted turned out bad after serving real traffic, how
     would you roll it back?
2. A daily simulation that detects drift from the model's actual performance. The drift
   detection piece can be found in `helper_functions.py`.
3. Orchestration for retraining and redeployment. If your environment genuinely can't
   run what you'd choose, tell us why and show us the design instead. We'd also like to
   hear how this would differ if it ran on managed cloud infrastructure instead of
   locally.
4. How will you incorporate an agentic self-improvement/retraining loop for this model?

## AI usage

We expect you to use AI assistants throughout, in planning, coding, and delivery. In
doing so, we expect you to understand the architectural choices and trade-offs you're
making, and to be ready to walk us through them in the interview. We'd also like you to
explore, and share with us, how you actually used AI to build this.

## Submission

- A repo (or a zip, if you'd rather not make it public) with your code, plus
  instructions to run it locally from a clean checkout.
- A write-up explaining what you built, the choices you made along the way, how you
  used AI to build it, and a diagram visualizing the system.
- You'll walk us through what you built in the interview session, so come ready to
  explain any part of it.
