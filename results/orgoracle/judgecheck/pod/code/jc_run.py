# vLLM may start its workers with "spawn", which re-imports the main module; this guard keeps jc_judge.py from running twice.
if __name__ == "__main__":
    import runpy, sys
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
