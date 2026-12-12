"""
Command line of the package.

Usage:
  python -m mlquacq run-slice [options]      run a share of the campaign (see python -m mlquacq run-slice -h)
  python -m mlquacq progress [results_dir]   runs done, per block
  python -m mlquacq export [results_dir]     results/all_results.csv and .json.gz, completeness and CPU checks
  python -m mlquacq summary [results_dir | all_results.csv]   means of Tables 1-3
"""
import sys


def _results_dir(argv):
    return argv[0] if argv else "results"


def run_command(command, argv):
    """
    Run one subcommand.

    :param command: run-slice, progress, export or summary.
    :param argv: the arguments that follow the subcommand.
    """
    if command == "run-slice":
        from .experiments.run_slice import main
        main(argv)
    elif command == "progress":
        from .analysis.progress import main
        main(_results_dir(argv))
    elif command == "export":
        from .analysis.export import main
        main(_results_dir(argv))
    elif command == "summary":
        from .analysis.summary import main
        main(_results_dir(argv))
    else:
        sys.exit(f"unknown command {command!r}\n{__doc__}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    run_command(argv[0], argv[1:])


if __name__ == "__main__":
    main()
