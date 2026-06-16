import argparse
import json
import numpy as np
from pathlib import Path
from datetime import datetime


def main(data_dir, output_dir):
    import sys
    sys.path.insert(0, '/Users/roshinievangelin/Downloads/mediscript')

    from src.data.preprocessor import MediScriptPreprocessor, load_splits
    from src.models.classical import LogisticRegressionModel, RandomForestModel, XGBoostModel

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  MediScript AI — Classical Model Training")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")

    train_df, val_df, test_df = load_splits(data_dir)

    print("\nFitting preprocessor...")
    proc = MediScriptPreprocessor()
    X_train = proc.fit_transform(train_df)
    X_val   = proc.transform(val_df)
    X_test  = proc.transform(test_df)
    y_train, _ = proc.get_labels(train_df)
    y_val,   _ = proc.get_labels(val_df)
    y_test,  _ = proc.get_labels(test_df)

    proc.save(f"{data_dir}/preprocessor.pkl")
    print(f"  Features: {X_train.shape[1]}  |  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    models = [
        ("logistic_regression", LogisticRegressionModel(C=1.0)),
        ("random_forest",       RandomForestModel(n_estimators=200, max_depth=12)),
        ("xgboost",             XGBoostModel(n_estimators=300, learning_rate=0.05)),
    ]

    for model_name, model in models:
        print(f"\n[{model.name}] Training...")

        if isinstance(model, XGBoostModel):
            model.fit(X_train, y_train, proc.feature_names, X_val, y_val)
        else:
            model.fit(X_train, y_train, proc.feature_names)

        metrics = model.evaluate(X_test, y_test)
        metrics.display()

        model_path = f"{output_dir}/{model_name}.pkl"
        model.save(model_path)

        np.save(f"{output_dir}/{model_name}_test_proba.npy", model.predict_proba(X_test))
        np.save(f"{output_dir}/{model_name}_val_proba.npy",  model.predict_proba(X_val))

        with open(f"{output_dir}/{model_name}_metrics.json", "w") as f:
            json.dump(metrics.to_dict(), f, indent=2)

    np.save(f"{output_dir}/y_val.npy",  y_val)
    np.save(f"{output_dir}/y_test.npy", y_test)

    print(f"\n{'='*60}")
    print(f"  Training complete. Results saved to {output_dir}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   default="data/processed")
    parser.add_argument("--output_dir", default="experiments/results")
    args = parser.parse_args()
    main(args.data_dir, args.output_dir)
