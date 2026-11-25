# Working together

The owner invites the second teammate as a collaborator. The invitation must be accepted before private-repository access works. Never share account passwords or tokens.

## Start a task

Begin from an up-to-date main branch. First commit or otherwise safely preserve any unfinished local changes.

```powershell
git switch main
git pull --ff-only
git switch -c baki/evaluation
```

Use a task-specific branch such as `baki/evaluation`, `baki/pca`, `sude/data`, or `sude/splits`.

## Share a change

Review the changed files and add explicit paths, then commit and push your branch.

```powershell
git status
git diff
git add src/example.py
git commit -m "Describe the completed change"
git push -u origin baki/evaluation
```

`src/example.py` is a placeholder path: replace it with the file you actually edited. Open a pull request on GitHub, ask the other teammate to review it, and merge once it is ready. The two verified original Pavia files are versioned. Keep additional large generated data and local environments out of commits. Discuss any replacement of original data files and update their checksum manifest together.

## Shared decisions

Discuss changes to data partitions, withheld classes, budgets, random seeds, score direction, score normalization, result schema and dependencies before merging them. Use the same split and sample indices when comparing methods.

For the first integration session, run one scenario, one training budget and one seed together. Do this before the full experiment grid.
