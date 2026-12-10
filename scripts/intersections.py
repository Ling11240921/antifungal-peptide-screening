"""Inclusive intersections from a normalized, locally supplied prediction table."""
import argparse
import csv
import itertools
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--models', nargs=5, required=True,
                        help='Exactly five tool names; select one FungiGuard classifier')
    args = parser.parse_args()
    with open(args.input, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len({r['sequence'] for r in rows}) != len(rows):
        raise ValueError('Duplicate sequences')
    def boolean(value):
        if value.lower() not in {'true', 'false', '1', '0'}:
            raise ValueError('Invalid boolean: ' + value)
        return value.lower() in {'true', '1'}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        summary = csv.writer(f)
        summary.writerow(['models', 'available', 'common_positive'])
        for size in range(2, 6):
            with (output / f'intersections_{size}.csv').open('w', newline='', encoding='utf-8') as g:
                details = csv.writer(g)
                details.writerow(['models', 'sequence'])
                for combo in itertools.combinations(args.models, size):
                    available = [r for r in rows if all(boolean(r[n + '_available']) for n in combo)]
                    positive = [r for r in available if all(boolean(r[n + '_positive']) for n in combo)]
                    label = ' & '.join(combo)
                    summary.writerow([label, len(available), len(positive)])
                    details.writerows((label, r['sequence']) for r in positive)


if __name__ == '__main__':
    main()
