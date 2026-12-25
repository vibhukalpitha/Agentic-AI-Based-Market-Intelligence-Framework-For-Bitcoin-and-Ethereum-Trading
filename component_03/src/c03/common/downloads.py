"""One rule for every big download: Colab yes, laptop only when asked for explicitly."""
import os


def allowed(what, gigabytes, allow_flag):
    print(f"expected download: up to {what}, about {gigabytes:.2f} GB (finished work is skipped)")
    if allow_flag or os.environ.get("C03_RUNTIME", "").lower() == "colab":
        return True
    print("BLOCKED: big downloads run on Colab. Add --allow-download only if you really want this on the laptop.")
    return False
