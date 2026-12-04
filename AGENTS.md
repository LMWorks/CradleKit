# Rules for agents working on CradleKit

CradleKit is a kit shared by several game ports (DKB, Raging Loop, Bananza, Orbitals and later ones). These rules
come from the maintainer. They apply to every change in this repository and to every agent working on it.

## Kit and game

- The kit holds mechanisms with defaults that are right for every game. Anything tuned on one game, or specific to
  it, belongs in that game's repository: its cfg overrides (`HosGame.settings`), lift profile, build inputs, hooks on
  its functions, and docs.
- A value measured on one game becomes a kit parameter with a general default, and the game sets its own value. A
  useful optimization does not become opt-in for one game because only that game has been measured.
- Kit docs use neutral keys and commands. Game-specific recipes (routes, frame numbers, toolchain versions) go in the
  game's docs.
- Say in reports and commits whether a change is kit-wide or game-specific.

## Switches

- Optimizations measured to help are on by default. A switch exists to turn one off, and a game cfg only overrides
  it.
- A correctness fix is always on and has no switch.
- Switches, overrides and diagnostics added only to hunt a bug do not stay in git once the bug is fixed. Remove them
  before committing the fix.
- Switches that remain are for optimizations, general diagnostics and profilers, each with its default documented.
- When code turns out useless or suspect, disable it behind a default-off switch rather than delete it, if possible.

## Platforms

- PS5: the official SDK is the only authority on GPU and system rules. Other ports' console settings (for example
  Grapnel's `RX_VK_BATCH_MAX=1` or one-batch-in-flight gates) are reference code, not rules: don't copy them into the
  design.
- On every platform, GPU-read memory is reused once a GPU-written completion marker (the per-submission fence)
  shows the work done. On PS5 that marker must cover the submission's GL2 writeback. Keep reuse granularity a
  backend policy.
- Console tests need the maintainer's explicit approval each time, because a GPU hang powers the console off.

## Investigating and measuring

- Before experimenting, look for existing write-ups of the symptom: this repository's docs, sibling ports, upstream
  projects and their issues.
- Avoid series of A/B launches. Prefer diagnostics that name the cause on the first occurrence, and code reasoning.
  Use extra launches to confirm a fix. Fold measurements into ordinary runs where possible: profilers and samplers
  are enabled by environment and cost no extra launch.

## Code and commits

- Code comments in English, short and factual, in the surrounding style.
- Conventional Commits, English, subject line only, one commit per finished topic. Squash fix-ups into their topic.
- Never commit plan, design, brainstorm or handoff documents written during a session. Docs that describe the code
  are fine.
- Stage explicit paths (`git add gfx/ hos/`), never `git add .`.
- Nothing from proprietary SDKs goes into the repository. Read them for facts only.
