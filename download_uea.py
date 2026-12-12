import argparse
import logging
from pathlib import Path

from Dataset.uea_archive import UEA_RECORDS, ensure_dataset

logger = logging.getLogger(__name__)


def download_archive(data_root):
    total = len(UEA_RECORDS)
    failed = []
    for index, name in enumerate(sorted(UEA_RECORDS), start=1):
        logger.info('[%d/%d] Checking %s', index, total, name)
        try:
            ensure_dataset(data_root / name, require_ts=True)
        except (OSError, RuntimeError) as error:
            failed.append(name)
            logger.error('%s download failed (%s)', name, error)

    logger.info('%d/%d UEA datasets are ready under %s', total - len(failed), total, data_root)
    if failed:
        logger.error('Run the script again to finish downloading %s', ', '.join(failed))
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description='Download the 30 UEA datasets into Dataset/UEA.')
    parser.parse_args()
    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)
    data_root = Path(__file__).resolve().parent / 'Dataset' / 'UEA'
    try:
        return download_archive(data_root)
    except KeyboardInterrupt:
        logger.warning('Download interrupted. Run the script again to download the missing files.')
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
