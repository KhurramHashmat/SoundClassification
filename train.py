import pandas as pd
import numpy as np
import pickle
import os
import keras
from keras import layers, models, utils
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# 1. Loading the extracted features
data = pd.read_pickle('model/extracted_features.pkl')

# 2. Splitting into features (X) and labels (y)
X = np.array(data['features'].tolist()) 
y = np.array(data['class'].tolist()) 

# 3. Label Encoding
le = LabelEncoder()
y_integers = le.fit_transform(y)

# Saving the encoder object for the Web App
os.makedirs('model', exist_ok=True)
with open('model/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

# 4. One-hot encoding using Keras 3 utility
y_categorical = utils.to_categorical(y_integers)

# 5. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

# 6. Reshaping for 1D CNN (Samples, Features, Channels)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# 7. Building the 1D CNN Model (Keras 3 Syntax)
model = models.Sequential([
    # Input layer
    layers.Input(shape=(40, 1)), 
    
    layers.Conv1D(64, kernel_size=3, activation='relu'),
    layers.MaxPooling1D(pool_size=2),
    
    layers.Conv1D(128, kernel_size=3, activation='relu'),
    layers.MaxPooling1D(pool_size=2),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(y_categorical.shape[1], activation='softmax')
])

# 8. Compiling
model.compile(
    optimizer='adam', 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

# 9. Training
model.fit(
    X_train, y_train, 
    epochs=50, 
    batch_size=32, 
    validation_data=(X_test, y_test)
)

# 10. Saving the model (Keras 3 uses .keras format by default, but .h5 still works)
model.save('model/urban_ear_model.keras')
print("Training complete. Model saved as 'model/urban_ear_model.keras'")

# Convert the history to a dataframe
history_df = pd.DataFrame(model.history.history)

# Save to a folder
os.makedirs('logs', exist_ok=True)
history_df.to_csv('logs/training_history.csv', index=False)




