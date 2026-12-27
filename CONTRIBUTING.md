# Contributing to ClaimGraph-GPU

## 1. One-Time Setup

```powershell
git clone https://github.com/manyaananth/Cross-Paper-Scientific-Claim-Verification-Engine.git
cd Cross-Paper-Scientific-Claim-Verification-Engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
git config user.name "Your Name"
git config user.email "you@example.com"
git config core.autocrlf input
pytest -q
```

If Git prompts for credentials when pushing, use a GitHub Personal Access Token (`repo` scope). Never store tokens inside any repository file.

## 2. Task & PR Loop

1. Start from an updated `main` branch and create one branch per task:
   ```powershell
   git checkout main
   git pull
   git checkout -b <role>/<task-name>
   ```
2. Edit only the files you own (see [src/common/contracts.md](src/common/contracts.md)). Shared files (`configs/default.yaml`, `requirements.txt`, `src/common/schemas.py`) require a tiny separate PR.
3. Run tests before committing:
   ```powershell
   pytest -q
   git status
   git add <your-files>
   git commit -m "<type>(<scope>): <summary>"
   git push -u origin <role>/<task-name>
   ```
4. Open a Pull Request targeting `main` -> request teammate review -> **Squash and merge**, then clean up:
   ```powershell
   git checkout main
   git pull
   git branch -d <role>/<task-name>
   ```

## 3. Useful Git Commands

- **Test a teammate's unmerged branch**: `git fetch origin` then `git checkout <branch>`
- **Stay current while working**: `git fetch origin` then `git rebase origin/main`
- **Resolve merge conflict**: `git pull --rebase origin main`, fix markers, `git add <file>`, `git rebase --continue`, `pytest -q`, `git push --force-with-lease` (your branch only)
- **Undo uncommitted change**: `git restore <file>`

## 4. Rules & Guardrails

- Never run `git push --force` on `main`.
- Never commit `.venv`, `*.npy`, `*.pt`, model weights, `.env`, or large `runs/` files.
- Share large embeddings/adapters (>20 MB) via team Drive or regenerate by command.
- Keep all code CPU-safe (`get_device()`, no unconditional `.cuda()`), and never touch `claims_dev` during training, graph building, or threshold tuning.
