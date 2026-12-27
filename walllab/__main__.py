from walllab.evaluation.runner import replay as replay
from walllab.evaluation.runner import replay_cli, run_cli


def main():
    from walllab.cli import execute, parse

    try:
        execute(parse(), run_cli, replay_cli)
    except (ValueError, FileNotFoundError, FileExistsError, BlockingIOError, KeyError, TypeError) as exc:
        raise SystemExit(f"walllab: {exc}") from exc


if __name__ == "__main__":
    main()
