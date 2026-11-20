"""Package CLI for the same three-method interfaces exposed by scripts/."""
import argparse
import json
import sys
from .backbones.registry import SPECS, get_spec
from .config import load_config


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = ('train', 'predict', 'evaluate', 'backbones', 'audit')
    if not argv or argv[0] in ('-h', '--help'):
        parser = argparse.ArgumentParser(prog='soccergmr', description=__doc__)
        parser.add_argument('command', choices=commands)
        parser.print_help()
        return
    command, rest = argv[0], argv[1:]
    if command in ('train', 'predict', 'evaluate'):
        from .release_cli import main as release_main
        return release_main(command, rest)
    if command == 'backbones':
        print(json.dumps({name: vars(spec) for name, spec in SPECS.items()}, indent=2))
        return
    if command == 'audit':
        parser = argparse.ArgumentParser(prog='soccergmr audit')
        parser.add_argument('--config', required=True)
        parser.add_argument('--output', required=True)
        parser.add_argument('--paths-only', action='store_true')
        args = parser.parse_args(rest)
        config = load_config(args.config)
        from .data import audit_data
        result = audit_data(config, get_spec(config['backbone']), args.output, arrays=not args.paths_only)
        print(json.dumps({k:v for k,v in result.items() if k!='feature_sha256'}, indent=2))
        return
    raise SystemExit('Unknown command: '+command)


if __name__=='__main__':
    main()
