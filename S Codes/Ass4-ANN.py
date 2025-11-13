import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow as tf

df = pd.read_csv('/home/mb/college/sem7/SCOA/SCOA_A5.csv')
df = df.head(2000)

df.columns = [c.strip().capitalize() for c in df.columns]

df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

df['OC_diff'] = df['Close'] - df['Open']
df['HL_diff'] = df['High'] - df['Low']
df['Return'] = df['Close'].pct_change()
df['Log_Volume'] = np.log1p(df['Volume'])
df['momentum_5'] = df['Close'] - df['Close'].shift(5)

for w in [3, 7, 14]:
    df[f'ma_close_{w}'] = df['Close'].rolling(window=w).mean()
    df[f'std_close_{w}'] = df['Close'].rolling(window=w).std()

df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

df = df.dropna().reset_index(drop=True)

feature_cols = [
    'Open', 'High', 'Low', 'Close', 'Volume',
    'OC_diff', 'HL_diff', 'Return', 'Log_Volume',
    'momentum_5', 'ma_close_3', 'std_close_3',
    'ma_close_7', 'std_close_7', 'ma_close_14', 'std_close_14'
]

X = df[feature_cols].values
y = df['Target'].values

split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_train_scaled, y_train,
    epochs=400,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

y_pred_prob = model.predict(X_test_scaled).flatten()
y_pred = (y_pred_prob >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc*100:.2f}%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Model Loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Model Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
test_df['Predicted_Target'] = y_pred

plt.figure(figsize=(10,5))
plt.plot(test_df['Date'], test_df['Target'], label='Actual', color='blue')
plt.plot(test_df['Date'], test_df['Predicted_Target'], label='Predicted', color='orange')
plt.title('Actual vs Predicted Next-Day Movement (Test Set)')
plt.xlabel('Date')
plt.ylabel('Direction (1 = Up, 0 = Down)')
plt.legend()
plt.tight_layout()
plt.show()