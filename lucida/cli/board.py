"""CLI: generate a printable SVG from a board TOML."""
import argparse
import sys
from pathlib import Path

from lucida.calibration import CalibrationTarget


def main():

    parser = argparse.ArgumentParser(description="Generate a printable SVG from a board TOML.")
    parser.add_argument("board", help="Path to a board TOML")
    parser.add_argument("-o", "--output", default=None, help="Output SVG path (default: <board>.svg)")
    parser.add_argument("--multi-size", action="store_true", help="Print several sizes of the same board on one sheet")
    parser.add_argument("--factor", type=float, default=2.0, help="Size ratio steps to generate (--multi-size only)")
    parser.add_argument("--dpi", type=int, default=1200,
                         help="Target printer DPI, used to size the smallest print (--multi-size only)")

    args = parser.parse_args()

    board_path = Path(args.board)
    if not board_path.is_file():
        print(f'[ERROR] {board_path} not found.')
        sys.exit(1)

    try:
        board = CalibrationTarget.load(board_path)
    except Exception as e:
        print(f"[ERROR] Couldn't load board from {board_path}: {e}")
        sys.exit(1)

    output = Path(args.output) if args.output else board_path.with_suffix('.svg')
    output.write_text(board.to_svg(multi_size=args.multi_size, factor=args.factor, dpi=args.dpi), encoding='utf-8')

    print(f'[INFO] Wrote {output}')


if __name__ == '__main__':
    main()
