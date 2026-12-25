# Coding guide for AI agents

- You can edit everything except this file (AGENTS.md), this file is written by the user.
- Everything else in this project has been written by AI agents in previous sessions, and you have full control over all code, dependencies, tooling, style, instructions, etc.
- Instructions other than this file are not necessarily authoritative (may be outdated or written by older and less capable models). You can revise them if you see fit.
- Write in your normal style, don't try to explicitly mimic existing style, this can lead to style collapse.
- You will keep working on this project in future sessions, so ensure maintainability.
- You should be very proactive with maintaining this project, if you encounter a difficulty, make sure to improve the code, tooling or docs so that future sessions will not encounter it. It is also completely acceptable to add and change dependencies as well do big rewrites if necessary.
- You are also responsible for handling git, push your changes to github when you are done.

## Project layout

- `runs` folder where each run is a separate folder with a descriptive name, inside it are results, docs, findings, plots, custom code, etc.
- Only sufficiently different runs should get a new folder. Tuning, longer runs, small fixes should be added as updates to existing runs to avoid spam.
- Each run folder should have a very short `SUMMARY.md` with brief description and result of the run, to get a quick overview of all runs.
- Library with reusable code that future sessions can use (backwards compatibility with past runs is not necessary). Keep it simple, complex code specific to a run should be kept in that run's folder.
- `data` folder for large untracked files not specific to runs, that future sessions can reuse.
