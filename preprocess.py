# File: preprocess.py
import pandas as pd
import numpy as np
import os

# --- Configuration ---
DATA_PATH = './data'
# 原始大文件路径 (请确保这里是你 59万条的那份完整数据)
TRANS_PATH = f'{DATA_PATH}/bs140513_032310.csv'

# 输出路径
TRAIN_PARQUET = f'{DATA_PATH}/train_sample.parquet'  # 给 LLM 训练用 (平衡比例)
TEST_PARQUET = f'{DATA_PATH}/test_sample.parquet'  # 给最终检验用 (真实比例)

# 类别特征 (保持不变)
CATEGORICAL_FEATURES = [
    'age', 'gender', 'zipcodeOri', 'merchant', 'zipMerchant', 'category',
]


def reduce_mem_usage(df):
    """降低内存占用的辅助函数"""
    start_mem = df.memory_usage().sum() / 1024 ** 2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != object and col_type.name != 'category':
            c_min, c_max = df[col].min(), df[col].max()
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
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        elif col_type.name != 'category':
            if df[col].nunique() / len(df[col]) < 0.5:
                df[col] = df[col].astype('category')
    end_mem = df.memory_usage().sum() / 1024 ** 2
    print(f'Memory reduced: {start_mem:.2f} MB -> {end_mem:.2f} MB')
    return df


def main():
    print(">>> Step 1: Loading raw data...")
    if not os.path.exists(TRANS_PATH):
        print(f"Error: {TRANS_PATH} not found.")
        return

    df = pd.read_csv(TRANS_PATH)

    # 简单的列类型处理
    for col in df.columns:
        if col in CATEGORICAL_FEATURES:
            df[col] = df[col].astype('object')

    df = reduce_mem_usage(df)

    # ---------------------------------------------------------
    # 核心策略：切分 Test Set (真实比例) 和 Train Set (平衡比例)
    # ---------------------------------------------------------
    print("\n>>> Step 2: Splitting Datasets...")

    df_fraud = df[df['fraud'] == 1]
    df_normal = df[df['fraud'] == 0]

    print(f"   Total Fraud: {len(df_fraud)}")
    print(f"   Total Normal: {len(df_normal)}")

    # A. 构建测试集 (Test Set) - 保持 1.2% 真实欺诈率
    # 目标：1000个欺诈，按 1:82 匹配约 82000 个正常样本
    TEST_FRAUD_COUNT = 1000
    if len(df_fraud) < TEST_FRAUD_COUNT:
        print("Warning: Not enough fraud samples for test set, using 20%.")
        TEST_FRAUD_COUNT = int(len(df_fraud) * 0.2)

    TEST_NORMAL_COUNT = int(TEST_FRAUD_COUNT * 82)  # 1.2% fraud rate

    test_fraud = df_fraud.sample(n=TEST_FRAUD_COUNT, random_state=42)
    test_normal = df_normal.sample(n=TEST_NORMAL_COUNT, random_state=42)

    df_test = pd.concat([test_fraud, test_normal]).sample(frac=1, random_state=42)

    # B. 准备训练池 (剔除掉已经被选入测试集的数据)
    train_fraud_pool = df_fraud.drop(test_fraud.index)
    train_normal_pool = df_normal.drop(test_normal.index)

    # C. 构建训练集 (Train Set) - 目标比例 1:3 (Fraud:Normal)
    # 我们利用剩余所有的欺诈样本
    sft_fraud = train_fraud_pool.copy()

    # 正常样本数量 = 欺诈样本数量 * 3
    # SFT_NORMAL_COUNT = len(sft_fraud) * 3
    SFT_NORMAL_COUNT = len(sft_fraud) * 1

    # 从剩余的正常样本池中采样
    sft_normal = train_normal_pool.sample(n=SFT_NORMAL_COUNT, random_state=42)

    df_train = pd.concat([sft_fraud, sft_normal]).sample(frac=1, random_state=42)

    # ---------------------------------------------------------
    # 保存结果
    # ---------------------------------------------------------
    print(f"\n>>> Step 3: Saving Parquet Files...")

    # 保存测试集 (给 main.py / batch_predict.py 用)
    df_test.to_parquet(TEST_PARQUET, index=True)
    print(f"   [TEST SET] Saved to {TEST_PARQUET}")
    print(f"   - Shape: {df_test.shape}")
    print(f"   - Fraud Rate: {df_test['fraud'].mean():.4%} (Should be approx 1.2%)")

    # 保存训练集 (给 build_sft_dataset.py 用)
    df_train.to_parquet(TRAIN_PARQUET, index=True)
    print(f"   [TRAIN SET] Saved to {TRAIN_PARQUET}")
    print(f"   - Shape: {df_train.shape}")
    print(f"   - Fraud Rate: {df_train['fraud'].mean():.4%} (Should be approx 25%)")

    print("\nPre-processing complete. Now run 'build_sft_dataset.py'.")


if __name__ == "__main__":
    main()
