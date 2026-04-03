import os
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sqlalchemy.orm import Session
import database

MODEL_DIR = "intelligence/models"

def train_model():
    """
    Trains a Random Forest classifier to predict Trade Success (1) or Failure (0)
    using the snapshot of indicators taken at the time of entry (features_json).
    """
    print("[ML] Starting Trainer...")
    
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    db = database.SessionLocal()
    try:
        # Fetch all closed trades that actually have features logged
        trades = db.query(database.Trade).filter(
            database.Trade.status == "CLOSED",
            database.Trade.features_json.isnot(None)
        ).all()
        
        if len(trades) < 50:
            print(f"[ML/WARN] Only {len(trades)} trades with features found. Skipping training (need 50+).")
            return
            
        print(f"[ML] Training on {len(trades)} historical records.")
        
        X_data = []
        y_data = []
        
        for t in trades:
            try:
                # Target: Win (1) or Loss (0)
                is_win = 1 if (t.pnl and t.pnl > 0) else 0
                
                features = json.loads(t.features_json)
                
                # Order matters here and must match ml_classifier prediction
                row = {
                    'rsi': features.get('rsi', 50.0),
                    'atr': features.get('atr', 0.0),
                    'vol_ratio': features.get('vol_ratio', 1.0),
                    'is_trending': 1 if features.get('regime') == 'TRENDING' else 0
                }
                
                X_data.append(row)
                y_data.append(is_win)
                
            except Exception as e:
                continue
                
        if not X_data:
            return
            
        X = pd.DataFrame(X_data)
        y = pd.Series(y_data)
        
        print("[ML] Fitting Random Forest model...")
        clf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
        clf.fit(X, y)
        
        accuracy = clf.score(X, y)
        print(f"[ML] Training Set Accuracy: {accuracy:.2%} (In-Sample)")
        
        model_path = os.path.join(MODEL_DIR, "rf_model.pkl")
        joblib.dump(clf, model_path)
        print(f"[ML] Model Saved to {model_path}.")
        
    except Exception as e:
        print(f"[ML/ERROR] Training failed: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    train_model()
