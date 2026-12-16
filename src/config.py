"""
Global Configuration & Path Definitions for TabDPT-reco Pipeline.

Centralizes:
1. Dynamic directory resolutions (ensuring paths work uniformly regardless of cwd).
2. Raw, processed, metadata, and tensor file locations.
3. Santander column schema definitions and 16-class product targets.
"""

import os
from pathlib import Path

# ==============================================================================
# Path Definitions
# ==============================================================================

# Project Root directory (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Base Data Directory
DATA_DIR = PROJECT_ROOT / "data"

# 1. Raw Datasets (Raw CSVs and compressed archive)
RAW_DATA_DIR = DATA_DIR / "raw" / "santander-product-recommendation"
RAW_ZIP_PATH = RAW_DATA_DIR / "santander-product-recommendation.zip"
RAW_TRAIN_CSV = RAW_DATA_DIR / "train_ver2.csv"
RAW_TEST_CSV = RAW_DATA_DIR / "test_ver2.csv"

# 2. Processed Parquet Datasets across pipeline stages
PROCESSED_DATA_DIR = DATA_DIR / "processed"
WRITE_CLEAN_TRAIN_PARQUET = PROCESSED_DATA_DIR / "train_clean"
CLEAN_TRAIN_PARQUET = PROCESSED_DATA_DIR / "train_clean" / "*.parquet"
WRITE_CLEAN_TEST_PARQUET = PROCESSED_DATA_DIR / "test_may2016_clean"
CLEAN_TEST_PARQUET = PROCESSED_DATA_DIR / "test_may2016_clean" / "*.parquet"
WRITE_TEST_TARGETS_PARQUET = PROCESSED_DATA_DIR / "test_targets"
TEST_TARGETS_PARQUET = PROCESSED_DATA_DIR / "test_targets" / "*.parquet"
WRITE_FEATURES_PARQUET = PROCESSED_DATA_DIR / "features"
FEATURES_PARQUET = PROCESSED_DATA_DIR / "features" / "*.parquet"
NORMALIZED_DATASET_PARQUET = PROCESSED_DATA_DIR / "normalized_dataset.parquet"

# 3. Metadata & Serialization Artifacts (Mappings, Normalization Stats)
METADATA_DIR = DATA_DIR / "metadata"
CATEGORICAL_MAPPINGS_JSON = METADATA_DIR / "categorical_mappings.json"
NORMALIZATION_STATS_JSON = METADATA_DIR / "normalization_stats.json"
PROVINCE_MEDIANS_JSON = METADATA_DIR / "province_median_incomes.json"
LGBM_GATEKEEPER_PATH = METADATA_DIR / "lgbm_gatekeeper.pkl"
LGBM_GATEKEEPER_TXT = METADATA_DIR / "lgbm_gatekeeper.txt"

# 4. Final Tensors for TabDPT Model Training & Evaluation
TENSORS_DIR = DATA_DIR / "tensors"
CONTEXT_TENSOR_PATH = TENSORS_DIR / "context.pt"
Y_TENSOR_PATH = TENSORS_DIR / "y.pt"
CONTEXT_MANIFEST_PATH = TENSORS_DIR / "MANIFEST.json"
KV_CACHE = TENSORS_DIR / "context_kv_cache.pt"
# Stage 3 ablation artifacts (never overwrite the production context above)
CONTEXT_STRATIFIED_TENSOR_PATH = TENSORS_DIR / "context_stratified.pt"
Y_STRATIFIED_TENSOR_PATH = TENSORS_DIR / "y_stratified.pt"
MODEL_ARTIFACT = PROJECT_ROOT / "model_repo" / "tabdpt" / "3" / "model.pt"


def ensure_directories_exist():
    """Ensure all standard data subdirectories exist."""
    for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, METADATA_DIR, TENSORS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Schema Definitions & Column Mappings
# ==============================================================================

# Santander raw Spanish column names mapped to standardized English names
COLUMN_MAPPING = {
    # Customer Demographics & Account Metadata
    "fecha_dato": "snapshot_date",
    "ncodpers": "customer_id",
    "ind_empleado": "employee_index",
    "pais_residencia": "residence_country",
    "sexo": "gender",
    "age": "age",
    "fecha_alta": "join_date",
    "ind_nuevo": "is_new_customer",
    "antiguedad": "seniority_months",
    "indrel": "customer_relation_primary",
    "ult_fec_cli_1t": "last_date_primary_customer",
    "indrel_1mes": "customer_type_month_start",
    "tiprel_1mes": "relation_type_month_start",
    "indresi": "residence_status",
    "indext": "is_foreigner",
    "conyuemp": "spouse_employee_index",
    "canal_entrada": "entry_channel",
    "indfall": "is_deceased",
    "tipodom": "address_type",
    "cod_prov": "province_code",
    "nomprov": "province_name",
    "ind_actividad_cliente": "is_active",
    "renta": "gross_household_income",
    "segmento": "customer_segment",
    # Financial Target Products
    "ind_ahor_fin_ult1": "saving_account",
    "ind_aval_fin_ult1": "guarantees",
    "ind_cco_fin_ult1": "current_account",
    "ind_cder_fin_ult1": "derivative_account",
    "ind_cno_fin_ult1": "payroll_account",
    "ind_ctju_fin_ult1": "junior_account",
    "ind_ctma_fin_ult1": "more_particular_account",
    "ind_ctop_fin_ult1": "particular_account",
    "ind_ctpp_fin_ult1": "particular_plus_account",
    "ind_deco_fin_ult1": "short_term_deposits",
    "ind_deme_fin_ult1": "medium_term_deposits",
    "ind_dela_fin_ult1": "long_term_deposits",
    "ind_ecue_fin_ult1": "e_account",
    "ind_fond_fin_ult1": "funds",
    "ind_hip_fin_ult1": "mortgage",
    "ind_plan_fin_ult1": "pensions_plan",
    "ind_pres_fin_ult1": "loans",
    "ind_reca_fin_ult1": "taxes",
    "ind_tjcr_fin_ult1": "credit_card",
    "ind_valo_fin_ult1": "securities",
    "ind_viv_fin_ult1": "home_account",
    "ind_nomina_ult1": "payroll",
    "ind_nom_pens_ult1": "pensions",
    "ind_recibo_ult1": "direct_debit",
}

# The 15 active products selected for TabDPT modeling (Classes 1..15, Class 0 is 'do_nothing')
SELECTED_15_TARGETS = [
    "current_account",  # Class 1
    "payroll_account",  # Class 2
    "credit_card",  # Class 3
    "pensions",  # Class 4
    "mortgage",  # Class 5
    "securities",  # Class 6
    "particular_plus_account",  # Class 7
    "particular_account",  # Class 8
    "funds",  # Class 9
    "direct_debit",  # Class 10
    "payroll",  # Class 11
    "more_particular_account",  # Class 12
    "e_account",  # Class 13
    "long_term_deposits",  # Class 14
    "taxes",  # Class 15
]

# Mapping from product name to target integer class (1..15)
TARGET_TO_INDEX = {
    col_name: idx + 1 for idx, col_name in enumerate(SELECTED_15_TARGETS)
}

# Mapping from target integer class (0..15) to product name
INDEX_TO_TARGET = {
    idx + 1: col_name for idx, col_name in enumerate(SELECTED_15_TARGETS)
}
INDEX_TO_TARGET[0] = "do_nothing"

# The other 9 products in Santander ecosystem (tracked for lag1 ecosystem holdings)
OTHER_9_PRODUCTS = [
    "saving_account",
    "guarantees",
    "derivative_account",
    "junior_account",
    "short_term_deposits",
    "medium_term_deposits",
    "pensions_plan",
    "loans",
    "home_account",
]

# All 24 Santander financial products
ALL_24_PRODUCTS = SELECTED_15_TARGETS + OTHER_9_PRODUCTS

# Core 10 products for lag2 tracking and portfolio size
CORE_10_PRODUCTS = [
    "current_account",
    "payroll_account",
    "credit_card",
    "direct_debit",
    "payroll",
    "pensions",
    "particular_account",
    "e_account",
    "long_term_deposits",
    "taxes",
]

# Core 7 products for delta (lag1 - lag2) acquisition/churn velocity
CORE_7_PRODUCTS = [
    "current_account",
    "payroll_account",
    "credit_card",
    "direct_debit",
    "payroll",
    "particular_account",
    "e_account",
]

# Columns that are categorical even if stored as numbers in raw data
EXPLICIT_CATEGORICAL_COLS = {"province_code", "customer_relation_primary"}

# Non-predictive identification & label columns to exclude from feature matrices
NON_FEATURE_COLS = ["customer_id", "snapshot_date", "target_class"]

MODEL_CONFIG = {
    "version": "0.0.2",
    "description": "TabDPT",
    "seed": 42,
    "exp_name": "large-cont",
    "folder": "large-cont",
    "exp_path": "runs/large-cont/large-cont",
    "env": {"device": "cuda:0", "gpus": [0, 1, 2, 3], "num_workers": 32},
    "model": {
        "emsize": 512,
        "max_num_classes": 16,
        "regression_bin_count": 2048,
        "regression_bin_min": -10,
        "regression_bin_max": 10,
        "max_num_features": 128,
        "max_eval_context": 1048576,
        "min_eval_context": 64,
        "nhead": 8,
        "ff_dim": 512,
        "nlayers": 32,
        "y_encoder_dim": 128,
        "enc_cell_dim": -1,
        "num_col_attn_layers": 2,
        "n_thinking_rows": 64,
        "clip_n_sigma": 8,
    },
    "training": {
        "num_model_updates": 128,
        "per_update_rows": 1048576,
        "per_gpu_rows": 65536,
        "weight_decay": 0.05,
        "dropout": 0.0,
        "min_context_samples": 128,
        "min_queries": 128,
        "seq_lens": [512, 1024, 2048, 4096, 8192, 16384, 32768],
        "eval_seq_len": 262144,
        "reset_policy": "cnt",
        "resume_from": "runs/large/large/latest.ckpt",
        "clip_grad_norm": 4.0,
        "lawa_enabled": True,
        "lawa_k": 5,
        "lawa_freq": 1,
        "warmup_steps": 0,
        "num_epochs": 2304,
        "peak_lr": 2e-05,
        "final_lr": 2e-05,
        "encoder_weight_decay": 0.01,
        "equi_encoder_clip_grad_norm_multiplier": 3.0,
        "equi_isotropy_weight": 0.05,
        "z_loss_weight": 0.0001,
        "context_pred_loss_weight": 0.01,
    },
    "data": {
        "y_reg_augment": True,
        "cls_shuffle_label_prob": 1.0,
        "discrete_class_merge_prob": 0.0,
        "synthetic_cls_prob": 0.5,
        "max_sample_attempts": 100,
        "drift_prob": 0.0,
        "datasets_file": "tabdpt_datasets/training/extended_openml_filtered_deduped.csv",
        "mmap": False,
        "kaggle_data_path": None,
    },
    "logging": {
        "eval_every": 1,
        "eval_n_ensembles": 1,
        "eval_ensemble_seed": None,
        "save_metrics": {"cls-cc18-ce": "min", "reg-ctr-r2": "max"},
        "top_saved_count": 5,
    },
    "settings": {
        "num_features": 128,
        "enc_cell_dim": -1,
        "ninp": 512,
        "nhid": 512,
        "nhead": 8,
        "nlayers": 32,
        "dropout": 0.0,
        "n_out": 16,
        "regression_bin_count": 2048,
        "regression_bin_min": -10,
        "regression_bin_max": 10,
        "base_len": 64,
        "max_len": 1048576,
        "y_encoder_dim": 128,
        "num_col_attn_layers": 2,
        "n_thinking_rows": 64,
        "clip_sigma": 8.0,
    },
}

# ==============================================================================
# Triton Serving Settings
# ==============================================================================
TRITON_GRPC_URL = os.getenv("TRITON_GRPC_URL", "localhost:8001")
TRITON_MODEL_NAME = os.getenv("TRITON_MODEL_NAME", "tabdpt")
TRITON_MODEL_VERSION = os.getenv("TRITON_MODEL_VERSION", "3")

# ==============================================================================
# Redis & Streaming Configuration
# ==============================================================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", None)
REDIS_DB = int(os.getenv("REDIS_DB", "0"))
USE_FAKE_REDIS = os.getenv("USE_FAKE_REDIS", "true").lower() in ("true", "1", "yes")

# Redis Streams & Consumer Group Names
STREAM_CUSTOMER_EVENTS = "stream:customer_events"
STREAM_RECOMMENDATIONS = "stream:recommendations"
CONSUMER_GROUP = "reco_workers"

# Key Prefixes & TTLs
KEY_CUSTOMER_STATE = "customer:{customer_id}:state"
KEY_CUSTOMER_RECS = "recs:{customer_id}"
KEY_CUSTOMER_FEATURES = "feature_store:customer:{customer_id}"
KEY_CUSTOMER_ACQUIRED = "acquired:{customer_id}"
RECS_TTL_SECONDS = 3600  # 1 hour cache
ACQUIRED_TTL_SECONDS = 3600  # 1 hour runtime portfolio memory
FEATURE_STORE_TTL_SECONDS = int(
    os.getenv("FEATURE_STORE_TTL_SECONDS", str(30 * 86400))
)  # 30 days

# ==============================================================================
# Action-to-Product Relevance Mapping (Next Best Action Matrix)
# ==============================================================================
ACTION_RELEVANCE_MATRIX = {
    "salary_deposit": [
        "direct_debit",
        "credit_card",
        "pensions",
        "payroll_account",
        "payroll",
    ],
    "large_deposit": [
        "long_term_deposits",
        "funds",
        "securities",
        "mortgage",
        "particular_plus_account",
    ],
    "branch_inquiry": [
        "mortgage",
        "loans",
        "credit_card",
        "particular_account",
    ],
    "tax_season_login": [
        "taxes",
        "pensions_plan",
        "funds",
    ],
    "dormant_reactivation": [
        "current_account",
        "e_account",
        "particular_account",
    ],
    "card_payment": [],  # Passive action: silently updates profile, suppresses active popup
}

# In-memory shared server singleton for fakeredis
_fake_server = None


def get_redis_client():
    """
    Returns a configured Redis client instance.
    Uses in-memory fakeredis if USE_FAKE_REDIS is True, otherwise connects to real Redis.
    """
    global _fake_server
    if USE_FAKE_REDIS:
        import fakeredis

        if _fake_server is None:
            _fake_server = fakeredis.FakeServer()
        return fakeredis.FakeRedis(server=_fake_server, decode_responses=True)
    else:
        import redis

        return redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            password=REDIS_PASSWORD,
            db=REDIS_DB,
            decode_responses=True,
        )
