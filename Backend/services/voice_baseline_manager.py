import numpy as np
import datetime
import uuid

class VoiceBaselineManager:
    """
    Manages user voice baselines: initialization, updates (EMA), and deviation calculation.
    """

    def __init__(self, db_interface=None):
        """
        Args:
            db_interface: Mock or real database interface.
                          Expected to have get_profile(user_id) and save_profile(profile).
        """
        self.db = db_interface
        # In-memory 'database' for demonstration if no DB provided
        self._local_db = {}

    def _get_profile(self, user_id):
        if self.db:
            return self.db.get_profile(str(user_id))
        return self._local_db.get(str(user_id))

    def _save_profile(self, profile):
        if self.db:
            self.db.save_profile(profile)
        else:
            self._local_db[str(profile["user_id"])] = profile

    @staticmethod
    def flatten_features_for_baseline(nested_features):
        """Translates nested feature dicts into the flat format expected by the baseline math."""
        return {
            "f0_mean": float(nested_features.get("prosodic", {}).get("f0_mean", 0.0)),
            "speech_rate": float(nested_features.get("prosodic", {}).get("speech_rate", 0.0)),
            "intensity": float(nested_features.get("prosodic", {}).get("intensity", 0.0)),
            "f0_std": float(nested_features.get("prosodic", {}).get("f0_std", 0.0)),
            "f0_range": nested_features.get("prosodic", {}).get("f0_range", [0.0, 0.0]),
            
            "jitter": float(nested_features.get("voice_quality", {}).get("jitter", 0.0)),
            "shimmer": float(nested_features.get("voice_quality", {}).get("shimmer", 0.0)),
            "hnr": float(nested_features.get("voice_quality", {}).get("hnr", 0.0)),
        }

    def process_sample(self, user_id, features):
        """
        Main entry point. Updates baseline or initializes it based on sample count.

        Args:
            user_id (UUID/str): User ID
            features (dict): Current nested audio features

        Returns:
            dict: Baseline comparison (deviations) or status if initializing.
        """
        user_id = str(user_id)
        flat_features = self.flatten_features_for_baseline(features)
        
        profile = self._get_profile(user_id)
        if profile:
            if "voice_quality_baseline" not in profile or profile["voice_quality_baseline"] is None:
                profile["voice_quality_baseline"] = {"jitter": 0.0, "shimmer": 0.0, "hnr": 0.0}

        if not profile:
            # Create new profile buffer (voice_profiles)
            now = datetime.datetime.utcnow().isoformat()
            profile = {
                "id": str(uuid.uuid4()),
                "user_id": user_id,
                "sample_count": 0,

                "f0_baseline": 0.0,
                "speech_rate_baseline": 0.0,
                "intensity_baseline": 0.0,
                "f0_std": 0.0,   # <- consistent naming
                "voice_quality_baseline": {}, # NEW: Jitter, Shimmer, HNR

                "baseline_confidence": 0.0,
                "created_at": now,
                "last_updated": now,
            }

        # 1) Initialization Phase (< 5 samples)
        if profile["sample_count"] < 5:
            # Fetch up to 5 most recent payloads from DB (speech_patterns) history to use for initialization
            if self.db and hasattr(self.db, "get_recent_speech_patterns"):
                recent_patterns = self.db.get_recent_speech_patterns(user_id, limit=5)
                history = [self.flatten_features_for_baseline(p) for p in recent_patterns]
            else:
                # In-memory tracking for tests
                if "history_buffer" not in profile:
                    profile["history_buffer"] = []
                profile["history_buffer"].append(flat_features)
                history = profile["history_buffer"]
            
            if len(history) >= 5:
                self._initialize_baseline(profile, history[:5])
                self._save_profile(profile)
                return {"status": "baseline_established", "confidence": profile["baseline_confidence"]}
            else:
                profile["sample_count"] = len(history)
                profile["last_updated"] = datetime.datetime.utcnow().isoformat()
                self._save_profile(profile)
                return {"status": "initializing", "samples_needed": 5 - len(history)}

        # 2) Comparison phase
        comparison = self.get_baseline_comparison(user_id, flat_features, profile)

        # 3) Update baseline only if not an outlier (deviation within 50%)
        is_outlier = (
            abs(comparison.get("f0_deviation", 0.0)) > 0.5 or
            abs(comparison.get("rate_deviation", 0.0)) > 0.5 or
            abs(comparison.get("intensity_deviation", 0.0)) > 0.5
        )

        if not is_outlier:
            self.update_baseline(profile, flat_features)

        self._save_profile(profile) #  inside voice_profile
        return comparison

    def _initialize_baseline(self, profile, history):
        """
        Calculates initial baseline from history.
        """
        # Extract values from the collected history samples
        f0s = [f["f0_mean"] for f in history]
        rates = [f["speech_rate"] for f in history]
        intensities = [f["intensity"] for f in history]
        f0_stds = [f.get("f0_std", 0.0) for f in history]
        
        # Voice quality metrics
        jitters = [f.get("jitter", 0.0) for f in history]
        shimmers = [f.get("shimmer", 0.0) for f in history]
        hnrs = [f.get("hnr", 0.0) for f in history]

        # Calculate average F0
        profile["f0_baseline"] = float(np.mean(f0s))

        # Calculate average speech rate
        profile["speech_rate_baseline"] = float(np.mean(rates))

        # Calculate average energy
        profile["intensity_baseline"] = float(np.mean(intensities))

        # Calculate normal variability (std dev)
        profile["f0_std"] = float(np.mean(f0_stds))
        
        # Average voice quality metrics
        profile["voice_quality_baseline"] = {
            "jitter": float(np.mean(jitters)),
            "shimmer": float(np.mean(shimmers)),
            "hnr": float(np.mean(hnrs))
        }
        
        # Set baseline metadata
        profile["baseline_confidence"] = 0.6
        profile["sample_count"] = len(history)
        profile["last_updated"] = datetime.datetime.utcnow().isoformat()

    def update_baseline(self, profile, current_features):
        """
        Updates baseline using EMA.
        Alpha depends on sample count (faster adaptation early on).
        """
        count = profile["sample_count"]

        # Interactions 6-20: faster adaptation; 20+: slow (0.05)
        # Interactions 6–20
        # Baseline is still forming → adapt faster
        # After 20 interactions
        # Baseline is stable → adapt slowly
        if count <= 20:
            alpha = 0.2
            profile["baseline_confidence"] = min(0.6 + (count - 5) * 0.03, 1.0)
        else:
            alpha = 0.05
            profile["baseline_confidence"] = 1.0
            
        # Updating the main voice metrics ()
        profile["f0_baseline"] = (1 - alpha) * profile["f0_baseline"] + alpha * current_features["f0_mean"]
        profile["speech_rate_baseline"] = (1 - alpha) * profile["speech_rate_baseline"] + alpha * current_features["speech_rate"]
        profile["intensity_baseline"] = (1 - alpha) * profile["intensity_baseline"] + alpha * current_features["intensity"]
        profile["f0_std"] = (1 - alpha) * profile.get("f0_std", 0.0) + alpha * current_features.get("f0_std", 0.0)
        
        # Update Voice Quality
        vq_base = profile.get("voice_quality_baseline", {})
        if not vq_base: vq_base = {"jitter": 0.0, "shimmer": 0.0, "hnr": 0.0}
        
        vq_base["jitter"] = (1 - alpha) * vq_base.get("jitter", 0.0) + alpha * current_features.get("jitter", 0.0)
        vq_base["shimmer"] = (1 - alpha) * vq_base.get("shimmer", 0.0) + alpha * current_features.get("shimmer", 0.0)
        vq_base["hnr"] = (1 - alpha) * vq_base.get("hnr", 0.0) + alpha * current_features.get("hnr", 0.0)
        
        profile["voice_quality_baseline"] = vq_base

        profile["sample_count"] += 1
        profile["last_updated"] = datetime.datetime.utcnow().isoformat()

    def get_baseline_comparison(self, user_id, current_features, profile=None):
        """
        Calculates deviation from baseline.
        """
        if profile is None:
            profile = self._get_profile(str(user_id))
            if not profile or profile["sample_count"] < 5:
                return None
        # comes from voice_profiles
        b_f0 = profile["f0_baseline"]
        b_rate = profile["speech_rate_baseline"]
        b_int = profile["intensity_baseline"]
        b_std = profile.get("f0_std", 1.0)
        
        vq_base = profile.get("voice_quality_baseline", {})
        b_jitter = vq_base.get("jitter", 0.0)
        b_shimmer = vq_base.get("shimmer", 0.0)
        b_hnr = vq_base.get("hnr", 0.0)

        # Calculate deviations
        # Use epsilon or check > 0 to avoid div/0 if baseline is 0.0 (e.g. initialization edge case)
        f0_dev = (current_features["f0_mean"] - b_f0) / b_f0 if b_f0 > 1e-6 else 0.0
        rate_dev = (current_features["speech_rate"] - b_rate) / b_rate if b_rate > 1e-6 else 0.0
        int_dev = (current_features["intensity"] - b_int) / abs(b_int) if abs(b_int) > 1e-6 else 0.0
        std_dev = (current_features.get("f0_std", 0.0) - b_std) / b_std if b_std > 1e-6 else 0.0
        
        # VQ deviations
        jitter_dev = (current_features.get("jitter", 0.0) - b_jitter) / b_jitter if b_jitter > 1e-6 else 0.0
        shimmer_dev = (current_features.get("shimmer", 0.0) - b_shimmer) / b_shimmer if b_shimmer > 1e-6 else 0.0
        hnr_dev = (current_features.get("hnr", 0.0) - b_hnr) / abs(b_hnr) if abs(b_hnr) > 1e-6 else 0.0

        return {
            "f0_baseline": b_f0,
            "f0_mean": current_features["f0_mean"],
            "f0_deviation": f0_dev,

            "speech_rate_baseline": b_rate,
            "speech_rate": current_features["speech_rate"],
            "rate_deviation": rate_dev,

            "intensity_baseline": b_int,
            "intensity": current_features["intensity"],
            "intensity_deviation": int_dev,

            "f0_std_baseline": b_std,
            "f0_std": current_features.get("f0_std", 0.0),
            
            "voice_quality_baseline": vq_base,

            "jitter": current_features.get("jitter", 0.0),
            "jitter_deviation": jitter_dev,

            "shimmer": current_features.get("shimmer", 0.0),
            "shimmer_deviation": shimmer_dev,

            "hnr": current_features.get("hnr", 0.0),
            "hnr_deviation": hnr_dev
        }
