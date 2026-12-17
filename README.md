# Early-Warning System for Student Academic Risk

## Files
- `student_risk_assignment.ipynb` - complete assignment notebook
- `student_academic_risk.csv` - 300-row synthetic dataset
- `requirements.txt` - Python packages

## Run
```bash
python -m pip install -r requirements.txt
jupyter notebook student_risk_assignment.ipynb
```
Run all notebook cells before submission.

## Git setup
```bash
cd "<repository-folder>"
git init
git branch -M main
git config user.name "Your Name"
git config user.email "your.email@example.com"
git add .
git commit -m "Initial project setup"
# Make subsequent meaningful edits, then:
git add student_academic_risk.csv
git commit -m "Add and document synthetic dataset"
git add student_risk_assignment.ipynb
git commit -m "Implement data preparation and ML models"
git add student_risk_assignment.ipynb
git commit -m "Add evaluation, recommendations and results"
git log --oneline
```

Create an empty remote repository (for example on GitHub), then:
```bash
git remote add origin <your-repository-url>
git push -u origin main
```
Do not commit virtual-environment folders or generated caches.
