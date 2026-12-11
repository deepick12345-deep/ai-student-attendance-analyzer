import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

CSV_FILE = "attendance_data.csv"


def generate_sample_data():
    """Creates a sample CSV attendance dataset if none exists."""
    data = [
        {"student_id": "S01", "name": "Aarav Sharma", "total_classes": 40, "attended": 38, "late_days": 1, "consecutive_absences": 0},
        {"student_id": "S02", "name": "Diya Nair", "total_classes": 40, "attended": 26, "late_days": 5, "consecutive_absences": 4},
        {"student_id": "S03", "name": "Rohan Verma", "total_classes": 40, "attended": 34, "late_days": 2, "consecutive_absences": 1},
        {"student_id": "S04", "name": "Ananya Rao", "total_classes": 40, "attended": 22, "late_days": 6, "consecutive_absences": 5},
        {"student_id": "S05", "name": "Karthik Menon", "total_classes": 40, "attended": 39, "late_days": 0, "consecutive_absences": 0},
        {"student_id": "S06", "name": "Sneha Patel", "total_classes": 40, "attended": 28, "late_days": 4, "consecutive_absences": 3},
        {"student_id": "S07", "name": "Vikram Singh", "total_classes": 40, "attended": 31, "late_days": 3, "consecutive_absences": 2},
        {"student_id": "S08", "name": "Meera Iyer", "total_classes": 40, "attended": 19, "late_days": 7, "consecutive_absences": 6},
        {"student_id": "S09", "name": "Aditya Joshi", "total_classes": 40, "attended": 36, "late_days": 1, "consecutive_absences": 0},
        {"student_id": "S10", "name": "Pooja Hegde", "total_classes": 40, "attended": 24, "late_days": 5, "consecutive_absences": 4},
    ]
    df = pd.DataFrame(data)
    df.to_csv(CSV_FILE, index=False)
    print(f"Created sample dataset: {CSV_FILE}")


def analyze_attendance():
    if not os.path.exists(CSV_FILE):
        generate_sample_data()

    # 1. Data Processing with Pandas
    df = pd.read_csv(CSV_FILE)
    df["attendance_pct"] = (df["attended"] / df["total_classes"]) * 100
    # Label: 1 = At Risk (< 75% attendance), 0 = Good Standing
    df["at_risk"] = (df["attendance_pct"] < 75.0).astype(int)

    print("\n--- Student Attendance Summary ---")
    print(df[["student_id", "name", "attendance_pct", "at_risk"]].to_string(index=False))

    # 2. Machine Learning Prediction with Scikit-learn
    features = ["attended", "late_days", "consecutive_absences"]
    X = df[features]
    y = df["at_risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = LogisticRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    df["predicted_risk"] = model.predict(X)
    df["risk_status"] = df["predicted_risk"].map({1: "AT RISK", 0: "SAFE"})

    print(f"\nModel Test Accuracy: {accuracy_score(y_test, predictions) * 100:.1f}%")
    print("\n--- AI Risk Predictions ---")
    print(df[["name", "attendance_pct", "risk_status"]].to_string(index=False))

    # 3. Visualization with Matplotlib
    colors = ["#e74c3c" if pct < 75 else "#2ecc71" for pct in df["attendance_pct"]]

    plt.figure(figsize=(10, 5))
    bars = plt.bar(df["name"], df["attendance_pct"], color=colors)
    plt.axhline(y=75, color="black", linestyle="--", linewidth=1.2, label="75% Minimum Threshold")
    plt.title("Student Attendance Percentage & Risk Analysis", fontsize=14, fontweight="bold")
    plt.xlabel("Student Name")
    plt.ylabel("Attendance (%)")
    plt.xticks(rotation=30, ha="right")
    plt.ylim(0, 110)
    plt.legend()

    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1.5,
            f"{height:.1f}%",
            ha="center",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig("attendance_report.png")
    print("\nSaved visualization to 'attendance_report.png'")
    plt.show()


if __name__ == "__main__":
    analyze_attendance()
  
