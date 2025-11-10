# File: preprocess.py
import pandas as pd
import numpy as np
import os

# --- Configuration ---
DATA_PATH = './data'
SAMPLE_SIZE = 100000  # Adjust or keep as needed for your new data

# --- FIX: Update to your new filenames ---
TRAIN_TRANS_PATH = f'{DATA_PATH}/new_train.csv'
TEST_TRANS_PATH = f'{DATA_PATH}/new_test.csv'

# Parquet file paths remain unchanged
TRAIN_SAMPLE_PATH = f'{DATA_PATH}/train_sample.parquet'
TEST_SAMPLE_PATH = f'{DATA_PATH}/test_sample.parquet'

# --- FIX: Update to categorical features for new data ---
CATEGORICAL_FEATURES = [
    'age', 'gender', 'zipcodeOri', 'merchant', 'zipMerchant', 'category',
]


def load_and_merge(trans_path, id_path, is_train=True): # id_path is kept but not used
    """加载数据（不再合并）。"""
    print(f"Loading {trans_path}...")

    # Load data
    try:
        # --- FIX: Simplified to only read trans_path ---
        df_trans = pd.read_csv(trans_path)
        # Your new data uses a 0-based row index, not TransactionID
    except FileNotFoundError as e:
        print(f"Error: {e}. Make sure CSV files are in the '{DATA_PATH}' directory.")
        return None
    except ValueError as e:
        print(f"Error loading CSV: {e}.")
        return None

    # --- FIX: Ensure categorical features are handled correctly ---
    for col in df_trans.columns:
        if col in CATEGORICAL_FEATURES:
            df_trans[col] = df_trans[col].astype('object')

    # --- FIX: Remove merge logic ---
    return df_trans # Return df_trans instead of df_merged


def reduce_mem_usage(df):
    """Iterate through all columns and modify the data type to reduce memory usage."""
    print("Reducing memory usage...")
    start_mem = df.memory_usage().sum() / 1024 ** 2

    for col in df.columns:
        col_type = df[col].dtype

        if col_type != object and col_type.name != 'category':
            c_min = df[col].min()
            c_max = df[col].max()

            # --- FIX: Changed from pd.Int8Dtype.min (which is invalid) to np.iinfo ---
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                # --- FIX: Changed from pd.Float16Dtype.min (which is invalid) to np.finfo ---
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        elif col_type.name != 'category':
            # Convert object types to category if they have low cardinality
            if df[col].nunique() / len(df[col]) < 0.5:
                df[col] = df[col].astype('category')

    end_mem = df.memory_usage().sum() / 1024 ** 2
    print(
        f'Memory usage reduced from {start_mem:.2f} MB to {end_mem:.2f} MB ({(start_mem - end_mem) / start_mem:.1%} reduction)')
    return df


def main():
    print("Starting pre-processing...")

    # --- Process Training Data ---
    # --- FIX: Remove ID path pass-through ---
    df_train = load_and_merge(TRAIN_TRANS_PATH, None, is_train=True)
    if df_train is not None:
        print(f"Original train shape: {df_train.shape}")
        df_train = reduce_mem_usage(df_train)

        # Take a sample
        if len(df_train) > SAMPLE_SIZE:
            print(f"Sampling {SAMPLE_SIZE} rows from training data...")
            df_train_sample = df_train.sample(n=SAMPLE_SIZE, random_state=42)
        else:
            df_train_sample = df_train

        # --- FIX: Explicitly save index (index=True) for later row-based reference ---
        print(f"Saving {TRAIN_SAMPLE_PATH}...")
        df_train_sample.to_parquet(TRAIN_SAMPLE_PATH, index=True)
        print("Training sample saved.")
        del df_train, df_train_sample

    # --- Process Test Data ---
    # --- FIX: Remove ID path pass-through ---
    df_test = load_and_merge(TEST_TRANS_PATH, None, is_train=False)
    if df_test is not None:
        print(f"Original test shape: {df_test.shape}")
        df_test = reduce_mem_usage(df_test)

        # Take a sample
        if len(df_test) > SAMPLE_SIZE:
            print(f"Sampling {SAMPLE_SIZE} rows from test data...")
            df_test_sample = df_test.sample(n=SAMPLE_SIZE, random_state=42)
        else:
            df_test_sample = df_test

        # --- FIX: Explicitly save index (index=True) ---
        print(f"Saving {TEST_SAMPLE_PATH}...")
        df_test_sample.to_parquet(TEST_SAMPLE_PATH, index=True)
        print("Test sample saved.")
        del df_test, df_test_sample

    print("Pre-processing complete.")


if __name__ == "__main__":
    main()