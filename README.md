# AI Student Attendance Analyzer

An AI-powered student attendance analysis and early-warning risk prediction tool built using Python, Pandas, Scikit-learn, and Matplotlib.

## Features
- **Data Processing (Pandas):** Loads CSV attendance records (no database required) and computes attendance percentages.
- **Predictive Analytics (Scikit-learn):** Uses Logistic Regression to classify students as `SAFE` or `AT RISK` (< 75% attendance) based on attendance patterns, late arrivals, and consecutive absences.
- **Visual Reporting (Matplotlib):** Generates a color-coded bar chart highlighting students below the 75% threshold (`attendance_report.png`).

## Tech Stack
- **Language:** Python
- **Data Processing:** Pandas
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib

## How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/ai-student-attendance-analyzer.git
   cd ai-student-attendance-analyzer
   
