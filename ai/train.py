import csv
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from model import Driver

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)
SENSORS = ["s0", "s1", "s2", "s3", "s4"]
NAMES = ["left", "straight", "right"]
VAL_RUN, TEST_RUN = 1797970539761, 1797970378290
EPOCHS = 100
torch.manual_seed(42)

df = pd.read_csv(ROOT / "data" / "drives.csv").dropna()
df = df[df["action"].isin([-1, 0, 1])]
# tapped keys become a smooth steering value between -1 and 1
df["steer"] = df.groupby("run")["action"].transform(
    lambda a: a.rolling(7, center=True, min_periods=1).mean())

val = df[df["run"] == VAL_RUN]
test = df[df["run"] == TEST_RUN]
train = df[~df["run"].isin([VAL_RUN, TEST_RUN])]


def tensors(part):
    x = torch.tensor(part[SENSORS].values, dtype=torch.float32) / 150
    y = torch.tensor(part["steer"].values, dtype=torch.float32)
    return x, y


x_train, y_train = tensors(train)
x_val, y_val = tensors(val)
x_test, y_test = tensors(test)
# mirror training data only
x_train = torch.cat([x_train, x_train.flip(1)])
y_train = torch.cat([y_train, -y_train])

model = Driver()
optimizer = torch.optim.Adam(model.parameters(), lr=0.002)


def loss_fn(pred, y):
    return ((1 + 2 * y.abs()) * (pred - y) ** 2).mean()  # turns count more


def evaluate(x, y):
    model.eval()
    with torch.no_grad():
        pred = model(x)
    return loss_fn(pred, y).item(), (pred - y).abs().mean().item()


history, best = [], float("inf")


def record(epoch):
    global best
    row = [epoch, *evaluate(x_train, y_train), *evaluate(x_val, y_val)]
    history.append(row)
    if epoch in (0, 5, 15, 30, EPOCHS):
        torch.save(model.state_dict(), OUT / f"epoch_{epoch}.pt")
    if row[3] < best:
        best = row[3]
        torch.save(model.state_dict(), OUT / "best.pt")
    if epoch % 5 == 0:
        print("epoch {} | train loss {:.3f} error {:.3f} | "
              "val loss {:.3f} error {:.3f}".format(*row))


record(0)
for epoch in range(1, EPOCHS + 1):
    model.train()
    for batch in torch.randperm(len(y_train)).split(64):
        optimizer.zero_grad()
        loss_fn(model(x_train[batch]), y_train[batch]).backward()
        optimizer.step()
    record(epoch)

with open(OUT / "metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_loss", "train_mae", "val_loss", "val_mae"])
    writer.writerows(history)

h = list(zip(*history))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, title, i in zip(axes, ["Loss", "Steering error"], [1, 2]):
    ax.plot(h[0], h[i], label="train")
    ax.plot(h[0], h[i + 2], label="validation")
    ax.set_title(title)
    ax.legend()
fig.savefig(OUT / "curves.png")

model.load_state_dict(torch.load(OUT / "best.pt"))
model.eval()
with torch.no_grad():
    pred = model(x_test)


def direction(v):
    return (v > 0.2).long() - (v < -0.2).long() + 1


linear = LinearRegression().fit(x_train.numpy(), y_train.numpy())
linear_pred = torch.tensor(linear.predict(x_test.numpy()))
print("Error, always straight:", y_test.abs().mean().item())
print("Error, linear regression:", (linear_pred - y_test).abs().mean().item())
print("Error, neural network:", (pred - y_test).abs().mean().item())
print(classification_report(direction(y_test), direction(pred), labels=[0, 1, 2],
                            target_names=NAMES, zero_division=0))
ConfusionMatrixDisplay.from_predictions(
    direction(y_test), direction(pred), labels=[0, 1, 2], display_labels=NAMES)
plt.savefig(OUT / "confusion.png")