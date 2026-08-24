# GitHub Terminal Commands
```bash
cd ~/Downloads/RailwayCrossingSafetyPredictor_Local
git init
git branch -M main
git add -A
git commit -m "feat: add RailGuard Local railway crossing safety predictor"
gh auth login
gh repo create railway-crossing-safety-predictor --public --description "Privacy-conscious, local-first railway crossing safety screening platform with train, traffic, visibility, weather and incident analytics." --source=. --remote=origin --push
```
