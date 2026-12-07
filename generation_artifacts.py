"""Artifact limits shared by the Flask app and the GPU worker."""

# Allow headroom above the observed 16,991,645-byte Shap-E OBJ.
MAX_OBJ_BYTES = 32 * 1024 * 1024
