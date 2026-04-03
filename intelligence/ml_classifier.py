import os
import joblib
import pandas as pd

class MLClassifier:
    def __init__(self, model_path: str = "intelligence/models/rf_model.pkl"):
        self.model_path = model_path
        self.model = None
        self._load_model()

    def _load_model(self):
        try:
            if os.path.exists(self.model_path):
                self.model = joblib.load(self.model_path)
                print(f"[ML] Loaded Classifier Model from {self.model_path}")
            else:
                self.model = None
        except Exception as e:
            print(f"[ML/ERROR] Failed to load model: {e}")
            self.model = None

    def get_win_probability(self, features: dict) -> float:
        """
        Features dict should contain:
        - rsi_value (float)
        - atr_value (float)
        - volume_ratio (float) - current Vol / 20SMA Vol
        - regime (int) - e.g. TRENDING=1, RANGING=0
        
        Returns win probability from 0.0 to 1.0.
        Returns 1.0 (bypass) if model isn't trained yet.
        """
        if not self.model:
            return 1.0  # Bypass if no model trained

        try:
            # Order must match training
            X = pd.DataFrame([{
                'rsi': features.get('rsi', 50.0),
                'atr': features.get('atr', 0.0),
                'vol_ratio': features.get('vol_ratio', 1.0),
                'is_trending': 1 if features.get('regime') == 'TRENDING' else 0
            }])
            
            # predict_proba returns array of [prob_loss, prob_win] for class 0 and 1
            proba = self.model.predict_proba(X)
            
            # Just grabbing probability of class 1 (win)
            if proba.shape[1] > 1:
                return float(proba[0][1])
            return 0.5
            
        except Exception as e:
            print(f"[ML/ERROR] Prediction failed: {e}")
            return 1.0

ml_scorer = MLClassifier()
