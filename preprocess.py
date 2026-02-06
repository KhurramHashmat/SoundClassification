import os 
import pandas as pd 
import librosa 
import pickle 

# Loading meta data. 
meta_data = pd.read_csv('data/UrbanSound8K.csv') 

# Defining feature exractor. 
def extract_features(file_path):

    # Using 'kaiser_fast' to speed up the process significantly
    y, sr = librosa.load(file_path, res_type='kaiser_fast')

    # Extracting MFCCs (Mel Frequency Cepstral Coefficients) 
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

    # Taking the mean of the MFCCs across time frames. 
    return mfccs.mean(axis=1)


extracted_features = []

for index, row in meta_data.iterrows():
    # Joining the file path. 
    file_path = os.path.join('data', f'fold{row.fold}', row.slice_file_name)
    try: 
        # Extracting features and appending to the list with class names.
        features = extract_features(file_path)
        extracted_features.append((features, row['class']))
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

# Saving the extracted features using pickle.
df = pd.DataFrame(extracted_features, columns=['features', 'class'])
df.to_pickle('model/extracted_features.pkl')

