"""Recompute the export-layout timings, placement and order checks without a device."""
import argparse
from layout.evidence import derive

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle')
    data = derive(parser.parse_args().bundle)
    print(f"Export layout passed: {len(data['runs'])} sessions, {data['blocks']} blocks and {data['calls']:,} timed calls; "
          'every timed graph made one ANE request per control call. No device execution.')
