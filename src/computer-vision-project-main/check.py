import pickle
file_path = r"data\calibrationMatrix\calibration.pkl"

with open(file_path, "rb") as file:
    data = pickle.load(file)

print(f"File: {file_path}")
print(f"Top-level type: {type(data)}")