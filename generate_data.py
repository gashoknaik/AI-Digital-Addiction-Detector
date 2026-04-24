import pandas as pd
import random

data = []

for i in range(100):
    hours_used = random.randint(0, 8)
    app_switches = random.randint(0, 30)
    late_night = random.randint(0, 1)
    continuous_usage = random.randint(5, 120)

    score = 0

    if hours_used > 4:
        score += 1
    if continuous_usage > 60:
        score += 1
    if late_night == 1:
        score += 1
    if app_switches > 20:
        score += 1

    if score >= 2:
        addiction = 1
    else:
        addiction = 0

    data.append([hours_used, app_switches, late_night, continuous_usage, addiction])

df = pd.DataFrame(data, columns=[
    "hours_used", "app_switches", "late_night", "continuous_usage", "addiction"
])

df.to_csv("data.csv", index=False)

print("Done! Dataset created")