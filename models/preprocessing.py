# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import LabelEncoder
# from utils.logger import get_logger

# logger = get_logger("preprocessing")


# class LendingClubPreprocessor:

#     def __init__(self):

#         self.label_encoders = {}

#         self.target_col = "default_flag"

#     # =====================================================
#     # LOAD DATA
#     # =====================================================

#     def load_data(self, path):

#         logger.info("Loading raw dataset")

#         # df = pd.read_csv(
#         #     path,
#         #     low_memory=False
#         # )

#         # logger.info(f"Dataset Shape: {df.shape}")
#         df = pd.read_parquet("processed/final_dataset.parquet")

#         if len(df) > 50000:
#             df = df.sample(
#                 n=50000,
#                 random_state=42
#             ).reset_index(drop=True)

#         logger.info(f"Using {len(df)} rows")
#         return df

#     # =====================================================
#     # REMOVE DUPLICATES
#     # =====================================================

#     def remove_duplicates(self, df):

#         before = len(df)

#         df = df.drop_duplicates()

#         after = len(df)

#         logger.info(
#             f"Removed {before - after} duplicate rows"
#         )

#         return df

#     # =====================================================
#     # REMOVE LEAKAGE FEATURES
#     # =====================================================

#     def remove_leakage_columns(self, df):

#         leakage_cols = [

#             "recoveries",
#             "collection_recovery_fee",
#             "last_pymnt_amnt",
#             "last_pymnt_d",
#             "total_rec_prncp",
#             "total_rec_int",
#             "total_rec_late_fee",
#             "out_prncp",
#             "out_prncp_inv",
#             "hardship_flag",
#             "debt_settlement_flag",
#             "settlement_status",
#             "settlement_amount",
#             "settlement_percentage",
#             "settlement_term"

#         ]

#         existing_cols = [
#             c for c in leakage_cols
#             if c in df.columns
#         ]

#         df = df.drop(columns=existing_cols)

#         logger.info(
#             f"Removed {len(existing_cols)} leakage columns"
#         )

#         return df

#     # =====================================================
#     # CREATE TARGET
#     # =====================================================

#     def create_target(self, df):

#         logger.info("Creating default target")

#         bad_status = [

#             "Charged Off",
#             "Default",
#             "Late (31-120 days)",
#             "Late (16-30 days)"

#         ]

#         df[self.target_col] = df["loan_status"].apply(
#             lambda x: 1 if x in bad_status else 0
#         )

#         return df

#     # =====================================================
#     # PROCESS DATE COLUMNS
#     # =====================================================

#     def process_dates(self, df):

#         logger.info(
#             "Processing date columns"
#         )

#         date_cols = [

#             "issue_d",
#             "earliest_cr_line",
#             "last_credit_pull_d",
#             "last_pymnt_d"

#         ]

#         for col in date_cols:

#             if col not in df.columns:
#                 continue

#             # ---------------------------------------------
#             # Convert to string
#             # ---------------------------------------------

#             df[col] = (
#                 df[col]
#                 .astype(str)
#                 .str.strip()
#             )

#             # ---------------------------------------------
#             # Convert to datetime
#             # LendingClub format:
#             # Jan-2015
#             # Feb-2018
#             # ---------------------------------------------

#             df[col] = pd.to_datetime(

#                 df[col],

#                 format="%b-%Y",

#                 errors="coerce"

#             )

#             # ---------------------------------------------
#             # Create age feature
#             # ---------------------------------------------

#             df[f"{col}_months"] = (

#                 (
#                     pd.Timestamp.today() -
#                     df[col]
#                 ).dt.days / 30

#             )

#             # ---------------------------------------------
#             # Fill missing
#             # ---------------------------------------------

#             df[f"{col}_months"] = (

#                 df[f"{col}_months"]

#                 .fillna(

#                     df[f"{col}_months"]
#                     .median()

#                 )

#             )

#         return df

#     # =====================================================
#     # EMPLOYMENT LENGTH
#     # =====================================================

#     def process_emp_length(self, df):

#         if "emp_length" not in df.columns:
#             return df

#         logger.info("Processing employment length")

#         df["emp_length"] = (

#             df["emp_length"]
#             .astype(str)
#             .str.extract(r"(\\d+)")

#         )

#         df["emp_length"] = pd.to_numeric(
#             df["emp_length"],
#             errors="coerce"
#         )

#         return df

#     # =====================================================
#     # PERCENTAGE COLUMNS
#     # =====================================================

#     def process_percentage_columns(self, df):

#         logger.info("Processing percentage columns")

#         pct_cols = [

#             "int_rate",
#             "revol_util"

#         ]

#         for col in pct_cols:

#             if col not in df.columns:
#                 continue

#             df[col] = (

#                 df[col]
#                 .astype(str)
#                 .str.replace("%", "")

#             )

#             df[col] = pd.to_numeric(
#                 df[col],
#                 errors="coerce"
#             )

#         return df

#     # =====================================================
#     # NUMERIC CLEANING
#     # =====================================================

#     def clean_numeric_columns(self, df):

#         numeric_cols = [

#             "annual_inc",
#             "loan_amnt",
#             "installment",
#             "revol_bal",
#             "dti"

#         ]

#         for col in numeric_cols:

#             if col not in df.columns:
#                 continue

#             df[col] = pd.to_numeric(
#                 df[col],
#                 errors="coerce"
#             )

#         return df

#     # =====================================================
#     # FEATURE ENGINEERING
#     # =====================================================

#     def create_risk_features(self, df):

#         logger.info("Creating risk features")

#         # -----------------------------------------
#         # LOAN TO INCOME
#         # -----------------------------------------

#         df["loan_income_ratio"] = (

#             df["loan_amnt"] /
#             (df["annual_inc"] + 1)

#         )

#         # -----------------------------------------
#         # INSTALLMENT BURDEN
#         # -----------------------------------------

#         df["installment_income_ratio"] = (

#             df["installment"] /
#             ((df["annual_inc"] / 12) + 1)

#         )

#         # -----------------------------------------
#         # REVOLVING UTILIZATION
#         # -----------------------------------------

#         df["revol_balance_ratio"] = (

#             df["revol_bal"] /
#             (df["annual_inc"] + 1)

#         )

#         # -----------------------------------------
#         # CREDIT LINE STABILITY
#         # -----------------------------------------

#         if (
#             "open_acc" in df.columns and
#             "total_acc" in df.columns
#         ):

#             df["credit_line_ratio"] = (

#                 df["open_acc"] /
#                 (df["total_acc"] + 1)

#             )

#         # -----------------------------------------
#         # HIGH UTILIZATION FLAG
#         # -----------------------------------------

#         if "revol_util" in df.columns:

#             df["high_utilization_flag"] = (
#                 df["revol_util"] > 80
#             ).astype(int)

#         # -----------------------------------------
#         # HIGH DTI FLAG
#         # -----------------------------------------

#         if "dti" in df.columns:

#             df["high_dti_flag"] = (
#                 df["dti"] > 35
#             ).astype(int)

#         return df

#     # =====================================================
#     # DROP HIGH NULL COLUMNS
#     # =====================================================

#     def drop_high_null_columns(
#         self,
#         df,
#         threshold=0.7
#     ):

#         logger.info("Dropping high null columns")

#         null_ratio = df.isnull().mean()

#         cols_to_drop = (
#             null_ratio[null_ratio > threshold]
#             .index
#             .tolist()
#         )

#         df = df.drop(columns=cols_to_drop)

#         logger.info(
#             f"Dropped {len(cols_to_drop)} high-null columns"
#         )

#         return df

#     # =====================================================
#     # HANDLE MISSING VALUES
#     # =====================================================

#     def handle_missing_values(self, df):

#         logger.info("Handling missing values")

#         numeric_cols = df.select_dtypes(
#             include=["int64", "float64"]
#         ).columns

#         categorical_cols = df.select_dtypes(
#             include=["object"]
#         ).columns

#         for col in numeric_cols:

#             median_value = df[col].median()

#             df[col] = df[col].fillna(
#                 median_value
#             )

#         for col in categorical_cols:

#             df[col] = df[col].fillna(
#                 "UNKNOWN"
#             )

#         return df

#     # =====================================================
#     # ENCODE CATEGORICALS
#     # =====================================================

#     def encode_categorical_columns(self, df):

#         logger.info("Encoding categorical columns")

#         cat_cols = df.select_dtypes(
#             include=["object"]
#         ).columns

#         for col in cat_cols:

#             encoder = LabelEncoder()

#             df[col] = encoder.fit_transform(
#                 df[col].astype(str)
#             )

#             self.label_encoders[col] = encoder

#         return df

#     # =====================================================
#     # FEATURE SELECTION
#     # =====================================================

#     def select_features(self, df):

#         logger.info("Selecting final features")

#         important_features = [

#             "loan_amnt",
#             "term",
#             "int_rate",
#             "installment",
#             "annual_inc",
#             "dti",
#             "fico_range_low",
#             "fico_range_high",
#             "open_acc",
#             "pub_rec",
#             "revol_bal",
#             "revol_util",
#             "mort_acc",
#             "pub_rec_bankruptcies",
#             "credit_history_years",
#             "loan_age_months",
#             "loan_income_ratio",
#             "installment_income_ratio",
#             "revol_balance_ratio",
#             "credit_line_ratio",
#             "high_utilization_flag",
#             "high_dti_flag",
#             self.target_col

#         ]

#         existing_cols = [

#             c for c in important_features
#             if c in df.columns

#         ]

#         df = df[existing_cols]

#         return df

#     # =====================================================
#     # MEMORY OPTIMIZATION
#     # =====================================================

#     def optimize_memory(self, df):

#         logger.info("Optimizing memory")

#         for col in df.select_dtypes(
#             include=["float64"]
#         ).columns:

#             df[col] = pd.to_numeric(
#                 df[col],
#                 downcast="float"
#             )

#         for col in df.select_dtypes(
#             include=["int64"]
#         ).columns:

#             df[col] = pd.to_numeric(
#                 df[col],
#                 downcast="integer"
#             )

#         return df

#     # =====================================================
#     # FULL PIPELINE
#     # =====================================================

#     def run_pipeline(self, dataset_path):

#         logger.info("Starting preprocessing pipeline")

#         df = self.load_data(dataset_path)

#         df = self.remove_duplicates(df)

#         df = self.remove_leakage_columns(df)

#         df = self.create_target(df)

#         df = self.process_dates(df)

#         df = self.process_emp_length(df)

#         df = self.process_percentage_columns(df)

#         df = self.clean_numeric_columns(df)

#         df = self.create_risk_features(df)

#         df = self.drop_high_null_columns(df)

#         df = self.handle_missing_values(df)

#         df = self.encode_categorical_columns(df)

#         df = self.select_features(df)

#         df = self.optimize_memory(df)

#         logger.info("Preprocessing completed")

#         logger.info(f"Final Shape: {df.shape}")

#         return df


import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
from utils.logger import get_logger

logger = get_logger("preprocessing")


class LendingClubPreprocessor:

    def __init__(self):
        self.label_encoders = {}
        self.target_col = "default_flag"

        self.raw_data_path = Path("data/raw")
        self.processed_path = Path("data/processed")
        self.processed_path.mkdir(parents=True, exist_ok=True)

    # =====================================================
    # LOAD + REDUCE TO 1 LAKH ROWS (STRATIFIED)
    # =====================================================
    def load_and_reduce_data(self, file_path="data/raw/accepted_2007_to_2018Q4.csv", target_size=100000):
        logger.info("Loading raw Lending Club dataset...")

        # file_path = self.raw_data_path / file_name
        file_path = "data/raw/accepted_2007_to_2018Q4.csv"
        df = pd.read_csv(file_path, low_memory=False)

        logger.info(f"Original shape: {df.shape}")

        # Keep only useful columns early
        keep_cols = [
            'loan_amnt', 'term', 'int_rate', 'installment', 'grade', 'sub_grade',
            'emp_length', 'home_ownership', 'annual_inc', 'verification_status',
            'issue_d', 'loan_status', 'purpose', 'addr_state', 'dti',
            'fico_range_low', 'fico_range_high', 'inq_last_6mths', 'open_acc',
            'pub_rec', 'revol_bal', 'revol_util', 'total_acc', 'mort_acc',
            'pub_rec_bankruptcies', 'earliest_cr_line', 'last_pymnt_d', 'last_credit_pull_d'
        ]

        df = df[[c for c in keep_cols if c in df.columns]].copy()

        # Create target for stratified sampling
        bad_status = ["Charged Off", "Default",
                      "Late (31-120 days)", "Late (16-30 days)"]
        df[self.target_col] = df["loan_status"].apply(
            lambda x: 1 if str(x) in bad_status else 0)

        # Stratified reduction to 100k rows
        if len(df) > target_size:
            logger.info(
                f"Reducing from {len(df):,} to {target_size:,} rows...")

            df = df.groupby(self.target_col, group_keys=False).apply(
                lambda x: x.sample(
                    n=int(target_size * len(x) / len(df)),
                    random_state=42
                )
            ).reset_index(drop=True)

            # Final adjustment
            if len(df) > target_size:
                df = df.sample(
                    n=target_size, random_state=42).reset_index(drop=True)

        logger.info(
            f"Final sample: {len(df):,} rows | Default Rate: {df[self.target_col].mean():.4f}")
        return df

    def remove_duplicates(self, df):
        before = len(df)
        df = df.drop_duplicates()
        logger.info(f"Removed {before - len(df)} duplicate rows")
        return df

    def remove_leakage_columns(self, df):
        leakage_cols = [
            "recoveries", "collection_recovery_fee", "last_pymnt_amnt", "last_pymnt_d",
            "total_rec_prncp", "total_rec_int", "out_prncp", "hardship_flag",
            "debt_settlement_flag", "settlement_status"
        ]
        existing = [c for c in leakage_cols if c in df.columns]
        df = df.drop(columns=existing)
        logger.info(f"Removed {len(existing)} leakage columns")
        return df

    def process_dates(self, df):
        logger.info("Processing date columns")
        date_cols = ["issue_d", "earliest_cr_line", "last_credit_pull_d"]

        for col in date_cols:
            if col not in df.columns:
                continue
            df[col] = pd.to_datetime(df[col].astype(
                str).str.strip(), format="%b-%Y", errors="coerce")
            df[f"{col}_months"] = (
                (pd.Timestamp.today() - df[col]).dt.days / 30.0)
            df[f"{col}_months"] = df[f"{col}_months"].fillna(
                df[f"{col}_months"].median())
        return df

    def process_emp_length(self, df):
        if "emp_length" not in df.columns:
            return df
        logger.info("Processing emp_length")
        df["emp_length"] = df["emp_length"].astype(
            str).str.extract(r"(\d+)")   # Fixed: raw string
        df["emp_length"] = pd.to_numeric(
            df["emp_length"], errors="coerce").fillna(0)
        return df

    def process_percentage_columns(self, df):
        logger.info("Processing percentage columns")
        for col in ["int_rate", "revol_util"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.replace("%", "").str.strip()
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def clean_numeric_columns(self, df):
        numeric_cols = ["annual_inc", "loan_amnt",
                        "installment", "revol_bal", "dti"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def create_risk_features(self, df):
        logger.info("Creating risk features")
        df["loan_income_ratio"] = df["loan_amnt"] / (df["annual_inc"] + 1)
        df["installment_income_ratio"] = df["installment"] / \
            ((df["annual_inc"] / 12) + 1)
        df["revol_balance_ratio"] = df["revol_bal"] / (df["annual_inc"] + 1)

        if "open_acc" in df.columns and "total_acc" in df.columns:
            df["credit_line_ratio"] = df["open_acc"] / (df["total_acc"] + 1)

        if "revol_util" in df.columns:
            df["high_utilization_flag"] = (df["revol_util"] > 80).astype(int)
        if "dti" in df.columns:
            df["high_dti_flag"] = (df["dti"] > 35).astype(int)
        return df

    def drop_high_null_columns(self, df, threshold=0.7):
        logger.info("Dropping high null columns")
        null_ratio = df.isnull().mean()
        cols_to_drop = null_ratio[null_ratio > threshold].index.tolist()
        df = df.drop(columns=cols_to_drop)
        logger.info(f"Dropped {len(cols_to_drop)} high-null columns")
        return df

    def handle_missing_values(self, df):
        logger.info("Handling missing values")
        num_cols = df.select_dtypes(include=["number"]).columns
        cat_cols = df.select_dtypes(include=["object"]).columns

        for col in num_cols:
            df[col] = df[col].fillna(df[col].median())
        for col in cat_cols:
            df[col] = df[col].fillna("UNKNOWN")
        return df

    def encode_categorical_columns(self, df):
        logger.info("Encoding categorical columns")
        cat_cols = df.select_dtypes(include=["object"]).columns
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
        return df

    def select_features(self, df):
        logger.info("Selecting final features")
        features = [
            "loan_amnt", "term", "int_rate", "installment", "annual_inc", "dti",
            "fico_range_low", "fico_range_high", "open_acc", "pub_rec", "revol_bal",
            "revol_util", "mort_acc", "pub_rec_bankruptcies", "emp_length",
            "loan_income_ratio", "installment_income_ratio", "revol_balance_ratio",
            "high_utilization_flag", "high_dti_flag", self.target_col
        ]
        # Add date features if available
        for c in ["issue_d_months", "earliest_cr_line_months"]:
            if c in df.columns:
                features.append(c)

        existing = [c for c in features if c in df.columns]
        return df[existing]

    def optimize_memory(self, df):
        logger.info("Optimizing memory usage")
        for col in df.select_dtypes(include=["float64"]).columns:
            df[col] = pd.to_numeric(df[col], downcast="float")
        for col in df.select_dtypes(include=["int64"]).columns:
            df[col] = pd.to_numeric(df[col], downcast="integer")
        return df

    # =====================================================
    # MAIN PIPELINE
    # =====================================================
    def run_pipeline(self, target_size=100000):
        logger.info("Starting preprocessing pipeline...")

        df = self.load_and_reduce_data(target_size=target_size)
        df = self.remove_duplicates(df)
        df = self.remove_leakage_columns(df)
        df = self.process_dates(df)
        df = self.process_emp_length(df)
        df = self.process_percentage_columns(df)
        df = self.clean_numeric_columns(df)
        df = self.create_risk_features(df)
        df = self.drop_high_null_columns(df)
        df = self.handle_missing_values(df)
        df = self.encode_categorical_columns(df)
        df = self.select_features(df)
        df = self.optimize_memory(df)

        output_file = self.processed_path / \
            f"lending_club_final_{target_size//1000}k.parquet"
        df.to_parquet(output_file, index=False)

        logger.info(f"Preprocessing completed → Final shape: {df.shape}")
        logger.info(f"Saved at: {output_file}")
        return df


# ============================
if __name__ == "__main__":
    preprocessor = LendingClubPreprocessor()
    df = preprocessor.run_pipeline(target_size=100000)
