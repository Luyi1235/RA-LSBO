"""Run the physical qualification separately after the ongoing pilot is finished."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.x57_case_c_payload.run import main
    sys.argv.append("--physical")
    main()
