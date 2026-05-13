from src.data.preprocess import preprocess_data

X_train, X_test, y_train, y_test = preprocess_data()

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)